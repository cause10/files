"""
MinerU Production Server
========================
Spawns N mineru-api workers, load-balances with semaphore concurrency control.
Auto-detects VRAM to pick worker count.

Worker lifecycle:
  - Watchdog thread monitors workers every 30s
  - Workers with in-flight requests but no completions for --stuck-timeout are
    killed and restarted (default: 1800s — well above the normal 20min max)
  - Workers are recycled every --recycle-hours (default: 4h) when idle
  - Dead workers are auto-restarted
  - Routing skips workers that are restarting

Usage:
    python mineru_server.py                    # auto VRAM, port 8000
    python mineru_server.py --workers 5        # explicit
    python mineru_server.py --port 8000 --api-key secret
    python mineru_server.py --recycle-hours 4  # recycle workers every 4h
"""

import subprocess, time, os, sys, signal, argparse, itertools, asyncio, logging, contextlib
import threading
import requests as sync_requests
import uvicorn, httpx
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.requests import Request
from starlette.responses import JSONResponse as StarletteJSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from typing import List, Optional
from utils import html_tables_to_md
import re

logger = logging.getLogger("mineru_server")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ── VRAM detection ──────────────────────────────────────────

def get_vram_gb():
    """Returns (total_gb, free_gb)."""
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    total, free = 0, 0
    for line in r.stdout.strip().split("\n"):
        if line.strip():
            parts = line.strip().split(",")
            total += int(parts[0].strip())
            free += int(parts[1].strip())
    return total / 1024, free / 1024

def calc_workers(free_gb, per_worker=3, cap=100):
    return min(max(int((free_gb - 1) / per_worker), 1), cap)

# ── Worker management ──────────────────────────────────────

CPU_THREADS_PER_WORKER = 10

# Default lifecycle settings
DEFAULT_STUCK_TIMEOUT = 1800     # 30 min — worker has requests but zero completions
DEFAULT_RECYCLE_HOURS = 4        # restart each worker every 4 hours when idle
WATCHDOG_INTERVAL = 30           # check worker health every 30s
WORKER_RESTART_GRACE = 10        # seconds to wait after kill before restarting


class WorkerState:
    """
    Per-worker state tracking, safe for concurrent requests.

    Multiple requests can be in-flight to the same worker simultaneously
    (workers queue them internally via uvicorn). We track:
      - active_requests: how many requests are currently in-flight
      - oldest_active_since: when the first currently-active request started
      - last_completion: when the worker last finished ANY request

    A worker is "stuck" when:
      active_requests > 0 AND (now - last_completion) > stuck_timeout
    This means it has work but hasn't finished anything in a long time.
    """
    def __init__(self, port: int, index: int):
        self.port = port
        self.index = index
        self.proc: Optional[subprocess.Popen] = None
        self.started_at: float = 0
        self.request_count: int = 0
        self.active_requests: int = 0
        self.oldest_active_since: Optional[float] = None
        self.last_completion: float = 0
        self.restarting: bool = False
        self.consecutive_failures: int = 0
        self.lock = threading.Lock()

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def ready(self) -> bool:
        return self.alive and not self.restarting

    def mark_request_start(self):
        with self.lock:
            self.active_requests += 1
            if self.active_requests == 1:
                self.oldest_active_since = time.time()

    def mark_request_end(self, success: bool = True):
        with self.lock:
            self.active_requests = max(0, self.active_requests - 1)
            self.request_count += 1
            self.last_completion = time.time()
            if self.active_requests == 0:
                self.oldest_active_since = None
            if success:
                self.consecutive_failures = 0
            else:
                self.consecutive_failures += 1


class WorkerPool:
    def __init__(self, num_workers: int, base_port: int,
                 cpu_threads: int = CPU_THREADS_PER_WORKER,
                 max_concurrent: int = 0,
                 stuck_timeout: int = DEFAULT_STUCK_TIMEOUT,
                 recycle_hours: float = DEFAULT_RECYCLE_HOURS):
        self.num_workers = num_workers
        self.base_port = base_port
        self.cpu_threads = cpu_threads
        self.max_concurrent = max_concurrent
        self.stuck_timeout = stuck_timeout
        self.recycle_seconds = recycle_hours * 3600
        self.ports = list(range(base_port, base_port + num_workers))
        self.semaphore: Optional[asyncio.Semaphore] = None

        # Per-worker state
        self.workers: list[WorkerState] = [
            WorkerState(port, i) for i, port in enumerate(self.ports)
        ]
        self._next_idx = 0
        self._idx_lock = threading.Lock()

        # For building worker start commands
        self._env: Optional[dict] = None
        self._has_systemd: bool = False
        self._total_cores: int = 1

        # Watchdog
        self._watchdog_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    def _build_cmd(self, index: int, port: int) -> list[str]:
        core_start = (index * self.cpu_threads) % self._total_cores
        cores = ",".join(
            str(c % self._total_cores)
            for c in range(core_start, core_start + self.cpu_threads)
        )
        if self._has_systemd:
            return [
                "systemd-run", "--scope",
                f"--property=AllowedCPUs={cores}",
                "mineru-api", "--host", "127.0.0.1", "--port", str(port),
            ]
        else:
            return ["mineru-api", "--host", "127.0.0.1", "--port", str(port)]

    def start(self):
        import multiprocessing as _mp
        self._total_cores = _mp.cpu_count()

        self._env = os.environ.copy()
        self._env["MINERU_FORMULA_ENABLE"] = os.environ.get("MINERU_FORMULA_ENABLE", "false")
        self._env["MINERU_MODEL_BACKEND"] = "pipeline"

        threads = str(self.cpu_threads)
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                     "ORT_NUM_THREADS", "ORT_INTRA_OP_NUM_THREADS"):
            self._env[var] = threads
        self._env["ORT_INTER_OP_NUM_THREADS"] = "1"

        # Actually test if systemd bus is reachable, not just if binary exists
        try:
            _test = subprocess.run(
                ["systemd-run", "--scope", "--quiet", "true"],
                capture_output=True, timeout=3,
            )
            self._has_systemd = _test.returncode == 0
        except Exception:
            self._has_systemd = False

        if not self._has_systemd:
            print("  ⚠ systemd-run not found — CPU pinning disabled")

        for ws in self.workers:
            self._start_worker(ws)

    def _start_worker(self, ws: WorkerState, warmup: bool = False):
        cmd = self._build_cmd(ws.index, ws.port)
        proc = subprocess.Popen(cmd, env=self._env)
        ws.proc = proc
        ws.started_at = time.time()
        ws.request_count = 0
        ws.active_requests = 0
        ws.oldest_active_since = None
        ws.last_completion = time.time()
        ws.consecutive_failures = 0
        ws.restarting = False

        pin_info = "cores allocated" if self._has_systemd else "unpinned"
        logger.info(f"Started worker :{ws.port} (pid={proc.pid}, {pin_info})")

        if warmup:
            threading.Thread(
                target=self._wait_and_warmup_worker, args=(ws,), daemon=True
            ).start()

    def _wait_and_warmup_worker(self, ws: WorkerState):
        port = ws.port
        for _ in range(120):
            try:
                sync_requests.get(f"http://127.0.0.1:{port}/docs", timeout=1)
                break
            except Exception:
                time.sleep(1)
        else:
            logger.error(f"Worker :{port} failed to become ready after restart")
            return

        dummy = (b"%PDF-1.0\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
                 b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
                 b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
                 b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
                 b"0000000058 00000 n \n0000000115 00000 n \n"
                 b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n190\n%%EOF")
        try:
            r = sync_requests.post(
                f"http://127.0.0.1:{port}/file_parse",
                files={"files": ("warmup.pdf", dummy, "application/pdf")},
                data={"parse_method": "auto", "backend": "pipeline"},
                timeout=120,
            )
            if r.status_code == 200:
                ws.last_completion = time.time()
                logger.info(f"✓ Worker :{port} restarted and warmed up")
            else:
                logger.warning(f"Worker :{port} warmup returned {r.status_code}")
        except Exception as e:
            logger.warning(f"Worker :{port} warmup failed: {e}")

    def _kill_worker(self, ws: WorkerState):
        if ws.proc:
            try:
                ws.proc.terminate()
                ws.proc.wait(timeout=5)
            except Exception:
                try:
                    ws.proc.kill()
                    ws.proc.wait(timeout=2)
                except Exception:
                    pass

    def _restart_worker(self, ws: WorkerState, reason: str):
        ws.restarting = True
        logger.warning(f"Restarting worker :{ws.port} — {reason}")
        self._kill_worker(ws)
        time.sleep(WORKER_RESTART_GRACE)
        self._start_worker(ws, warmup=True)

    def wait_ready(self, timeout=120):
        print("  Waiting for workers...")
        for ws in self.workers:
            for attempt in range(timeout):
                try:
                    sync_requests.get(f"http://127.0.0.1:{ws.port}/docs", timeout=1)
                    print(f"  ✓ Worker :{ws.port} ready")
                    break
                except Exception:
                    time.sleep(1)
            else:
                print(f"  ✗ Worker :{ws.port} TIMEOUT after {timeout}s", file=sys.stderr)

    def warmup(self):
        dummy = (b"%PDF-1.0\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
                 b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
                 b"3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R>>endobj\n"
                 b"xref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n"
                 b"0000000058 00000 n \n0000000115 00000 n \n"
                 b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n190\n%%EOF")
        print("  Warming up workers (loading models)...")
        ok = 0
        for ws in self.workers:
            try:
                r = sync_requests.post(
                    f"http://127.0.0.1:{ws.port}/file_parse",
                    files={"files": ("warmup.pdf", dummy, "application/pdf")},
                    data={"parse_method": "auto", "backend": "pipeline"},
                    timeout=120,
                )
                if r.status_code == 200:
                    ok += 1
                    ws.last_completion = time.time()
                    print(f"  ✓ Worker :{ws.port} warmed up")
                else:
                    print(f"  ✗ Worker :{ws.port} warmup returned {r.status_code}")
            except Exception as e:
                print(f"  ✗ Worker :{ws.port} warmup failed: {e}")
        print(f"  {ok}/{self.num_workers} workers warmed up")

    def next_port(self) -> int:
        """Round-robin, but skip workers that are restarting or dead."""
        with self._idx_lock:
            for _ in range(self.num_workers):
                idx = self._next_idx % self.num_workers
                self._next_idx = idx + 1
                ws = self.workers[idx]
                if ws.ready:
                    return ws.port
            # All workers down — return next anyway (will get 502)
            idx = self._next_idx % self.num_workers
            self._next_idx = idx + 1
            return self.workers[idx].port

    def get_worker_by_port(self, port: int) -> Optional[WorkerState]:
        for ws in self.workers:
            if ws.port == port:
                return ws
        return None

    # ── Watchdog ───────────────────────────────────────────

    def start_watchdog(self):
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop, daemon=True, name="worker-watchdog"
        )
        self._watchdog_thread.start()
        logger.info(
            f"Watchdog started: check every {WATCHDOG_INTERVAL}s, "
            f"stuck timeout {self.stuck_timeout}s, "
            f"recycle every {self.recycle_seconds / 3600:.1f}h"
        )

    def _watchdog_loop(self):
        while not self._stop_event.is_set():
            self._stop_event.wait(WATCHDOG_INTERVAL)
            if self._stop_event.is_set():
                break
            try:
                self._check_workers()
            except Exception as e:
                logger.error(f"Watchdog error: {e}")

    def _check_workers(self):
        now = time.time()

        for ws in self.workers:
            if ws.restarting:
                continue

            # 1. Dead process — restart immediately
            if not ws.alive:
                self._restart_worker(ws, reason="process died")
                continue

            # 2. Stuck: has in-flight requests but hasn't completed anything
            #    in stuck_timeout seconds. This catches workers that are
            #    truly hung (infinite loop, CUDA deadlock, etc.) while
            #    allowing normal long-running PDFs that do eventually finish.
            if ws.active_requests > 0:
                time_since_completion = now - ws.last_completion
                if time_since_completion > self.stuck_timeout:
                    self._restart_worker(
                        ws,
                        reason=f"stuck: {ws.active_requests} in-flight, "
                               f"no completion for {time_since_completion:.0f}s "
                               f"(timeout={self.stuck_timeout}s)"
                    )
                    continue

            # 3. Periodic recycle — only when worker is idle
            if self.recycle_seconds > 0:
                age = now - ws.started_at
                if age > self.recycle_seconds and ws.active_requests == 0:
                    self._restart_worker(
                        ws,
                        reason=f"periodic recycle after {age / 3600:.1f}h "
                               f"({ws.request_count} requests served)"
                    )
                    continue

            # 4. Too many consecutive failures
            if ws.consecutive_failures >= 5 and ws.active_requests == 0:
                self._restart_worker(
                    ws,
                    reason=f"{ws.consecutive_failures} consecutive failures"
                )

    def kill_all(self):
        self._stop_event.set()
        for ws in self.workers:
            self._kill_worker(ws)

# ── FastAPI app ────────────────────────────────────────────

app = FastAPI(title="MinerU Server")
pool: WorkerPool = None
http_client: httpx.AsyncClient = None
API_KEY: str = ""
security = HTTPBearer(auto_error=False)

async def verify_key(creds: HTTPAuthorizationCredentials = Depends(security)):
    if API_KEY and (not creds or creds.credentials != API_KEY):
        raise HTTPException(401, "Invalid API key")


# ── Exception handlers ────────────────────────────────────

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    client = request.client.host if request.client else "unknown"
    logger.error(
        f"HTTP {exc.status_code} | client={client} | "
        f"path={request.url.path} | "
        f"detail={exc.detail} | "
        f"content-type={request.headers.get('content-type', 'missing')!r} | "
        f"content-length={request.headers.get('content-length', 'missing')}"
    )
    return StarletteJSONResponse(
        status_code=exc.status_code,
        content={"detail": str(exc.detail)},
    )

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    client = request.client.host if request.client else "unknown"
    logger.error(
        f"Unhandled {type(exc).__name__} | client={client} | "
        f"path={request.url.path} | "
        f"error={exc} | "
        f"content-type={request.headers.get('content-type', 'missing')!r} | "
        f"content-length={request.headers.get('content-length', 'missing')}",
        exc_info=True,
    )
    return StarletteJSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {str(exc)[:200]}"},
    )


# ── Lifecycle ──────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    global http_client
    # httpx timeout: stuck_timeout + buffer, so the watchdog kills the worker
    # before httpx gives up. This ensures the caller gets a 502 "worker down"
    # rather than a generic timeout.
    req_timeout = pool.stuck_timeout + 120
    http_client = httpx.AsyncClient(timeout=req_timeout)
    if pool.max_concurrent > 0:
        pool.semaphore = asyncio.Semaphore(pool.max_concurrent)
        logger.info(f"Semaphore: {pool.max_concurrent} max concurrent requests")
    else:
        pool.semaphore = None
        logger.info("Semaphore: disabled (unlimited concurrent requests)")

@app.on_event("shutdown")
async def shutdown():
    if http_client:
        await http_client.aclose()


# ── Endpoints ──────────────────────────────────────────────

@app.post("/file_parse")
async def file_parse(
    files: List[UploadFile] = File(...),
    parse_method: str = Form("auto"),
    formula_enable: str = Form("false"),
    table_enable: str = Form("true"),
    return_md: str = Form("true"),
    backend: str = Form("pipeline"),
    _key=Depends(verify_key),
):
    """Parse PDF(s). Queues behind semaphore if all workers busy."""
    # Read uploads BEFORE acquiring semaphore
    file_tuples = []
    for f in files:
        try:
            content = await f.read()
        except Exception as e:
            logger.error(f"Failed to read upload {f.filename!r}: {e}")
            raise HTTPException(400, f"Failed to read uploaded file: {e}")
        if not content:
            logger.error(f"Empty upload: {f.filename!r}")
            raise HTTPException(400, f"Empty file: {f.filename}")
        file_tuples.append(("files", (f.filename or "doc.pdf", content, "application/pdf")))

    async with pool.semaphore if pool.semaphore else contextlib.nullcontext():
        port = pool.next_port()
        ws = pool.get_worker_by_port(port)

        if ws:
            ws.mark_request_start()

        try:
            resp = await http_client.post(
                f"http://127.0.0.1:{port}/file_parse",
                files=file_tuples,
                data={
                    "parse_method": parse_method,
                    "formula_enable": formula_enable,
                    "table_enable": table_enable,
                    "return_md": return_md,
                    "backend": backend,
                },
            )
        except httpx.TimeoutException:
            logger.error(f"Worker :{port} timeout")
            if ws:
                ws.mark_request_end(success=False)
            raise HTTPException(504, f"Worker :{port} timeout")
        except httpx.ConnectError as e:
            logger.error(f"Worker :{port} connection refused: {e}")
            if ws:
                ws.mark_request_end(success=False)
            raise HTTPException(502, f"Worker :{port} down: {e}")
        except Exception as e:
            logger.error(f"Worker :{port} error: {type(e).__name__}: {e}")
            if ws:
                ws.mark_request_end(success=False)
            raise HTTPException(502, f"Worker error: {e}")

        if resp.status_code != 200:
            body = resp.text[:500]
            logger.error(f"Worker :{port} returned {resp.status_code}: {body}")
            if ws:
                ws.mark_request_end(success=False)
            return JSONResponse(status_code=resp.status_code, content={"detail": body})

        if ws:
            ws.mark_request_end(success=True)

        try:
            result = resp.json()
        except Exception as e:
            logger.error(f"Worker :{port} invalid JSON: {e}")
            raise HTTPException(502, f"Worker returned invalid JSON: {e}")

        result = _postprocess(result)
        return JSONResponse(status_code=resp.status_code, content=result)


def _postprocess(result):
    try:
        return _walk(result)
    except Exception:
        return result

def _walk(obj):
    if isinstance(obj, str):
        if "<table" in obj.lower():
            obj = html_tables_to_md(obj)
        obj = re.sub(r'!\[.*?\]\(.*?\)', '', obj)
        obj = re.sub(r'<img[^>]*/?>', '', obj, flags=re.IGNORECASE)
        return obj
    elif isinstance(obj, dict):
        return {k: _walk(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_walk(item) for item in obj]
    return obj


@app.get("/health")
async def health():
    ready = sum(1 for ws in pool.workers if ws.ready)
    alive = sum(1 for ws in pool.workers if ws.alive)
    return {
        "status": "ok" if ready > 0 else "degraded",
        "workers": pool.num_workers,
        "alive": alive,
        "ready": ready,
        "ports": f"{pool.base_port}-{pool.base_port + pool.num_workers - 1}",
    }

@app.get("/queue")
async def queue_status():
    if not pool.semaphore:
        return {
            "workers": pool.num_workers,
            "semaphore": "disabled",
            "max_concurrent": "unlimited",
        }
    total = pool.max_concurrent
    available = pool.semaphore._value
    return {
        "workers": pool.num_workers,
        "max_concurrent": total,
        "available": available,
        "busy": total - available,
    }

@app.get("/workers")
async def workers_status():
    now = time.time()
    status = {}
    for ws in pool.workers:
        since_completion = round(now - ws.last_completion, 1) if ws.last_completion else None

        status[str(ws.port)] = {
            "pid": ws.proc.pid if ws.proc else None,
            "alive": ws.alive,
            "ready": ws.ready,
            "restarting": ws.restarting,
            "age_hours": round((now - ws.started_at) / 3600, 2) if ws.started_at else 0,
            "requests_served": ws.request_count,
            "active_requests": ws.active_requests,
            "seconds_since_last_completion": since_completion,
            "consecutive_failures": ws.consecutive_failures,
        }
    return {
        "workers": status,
        "max_concurrent": pool.max_concurrent or "unlimited",
        "semaphore_available": pool.semaphore._value if pool.semaphore else "disabled",
        "stuck_timeout": pool.stuck_timeout,
        "recycle_hours": pool.recycle_seconds / 3600,
    }

@app.get("/")
async def root():
    ready = sum(1 for ws in pool.workers if ws.ready)
    return {
        "service": "mineru",
        "workers": pool.num_workers,
        "ready": ready,
        "max_concurrent": pool.max_concurrent or "unlimited",
    }

# ── Main ───────────────────────────────────────────────────

def main():
    global pool, API_KEY

    p = argparse.ArgumentParser(description="MinerU Production Server")
    p.add_argument("--workers", type=int, default=0, help="Worker count (0=auto from VRAM)")
    p.add_argument("--port", type=int, default=8000, help="LB listen port")
    p.add_argument("--base-port", type=int, default=8001, help="First worker port")
    p.add_argument("--api-key", type=str, default="", help="API key for auth")
    p.add_argument("--formula", action="store_true", help="Enable formula recognition")
    p.add_argument("--no-warmup", action="store_true", help="Skip warmup phase")
    p.add_argument("--cpu-threads", type=int, default=CPU_THREADS_PER_WORKER,
                    help="CPU threads per worker (default: 10)")
    p.add_argument("--max-concurrent", type=int, default=0,
                    help="Max concurrent requests forwarded to workers. "
                         "0 = no limit (workers handle their own queueing).")
    p.add_argument("--stuck-timeout", type=int, default=DEFAULT_STUCK_TIMEOUT,
                    help=f"Kill worker if it has in-flight requests but no "
                         f"completions for this many seconds (default: {DEFAULT_STUCK_TIMEOUT}). "
                         f"Set well above your longest expected PDF processing time.")
    p.add_argument("--recycle-hours", type=float, default=DEFAULT_RECYCLE_HOURS,
                    help=f"Restart each worker after this many hours when idle "
                         f"(default: {DEFAULT_RECYCLE_HOURS}, 0 to disable)")
    args = p.parse_args()

    cpu_threads = args.cpu_threads
    API_KEY = args.api_key or os.environ.get("MINERU_API_KEY") or API_KEY
    if args.formula:
        os.environ["MINERU_FORMULA_ENABLE"] = "true"

    vram_total, vram_free = get_vram_gb()
    num_workers = args.workers or calc_workers(vram_total)

    max_conc_str = str(args.max_concurrent) if args.max_concurrent > 0 else "unlimited"
    recycle_str = f"{args.recycle_hours}h" if args.recycle_hours > 0 else "disabled"

    print(f"\nMinerU Server")
    print(f"{'=' * 60}")
    print(f"  VRAM:          {vram_total:.0f} GB total, {vram_free:.0f} GB free")
    print(f"  Workers:       {num_workers}")
    print(f"  CPU/worker:    {cpu_threads} threads")
    print(f"  Max conc:      {max_conc_str}")
    print(f"  Stuck timeout: {args.stuck_timeout}s")
    print(f"  Recycle:       {recycle_str}")
    print(f"  LB port:       {args.port}")
    print(f"  Workers:       :{args.base_port}-:{args.base_port + num_workers - 1}")
    print(f"  Formula:       {args.formula}")
    print(f"  Auth:          {'enabled' if API_KEY else 'disabled'}")
    print(f"{'=' * 60}")

    pool = WorkerPool(
        num_workers, args.base_port,
        cpu_threads=cpu_threads,
        max_concurrent=args.max_concurrent,
        stuck_timeout=args.stuck_timeout,
        recycle_hours=args.recycle_hours,
    )

    def sig_handler(sig, frame):
        print("\nShutting down...")
        pool.kill_all()
        sys.exit(0)
    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    pool.start()
    pool.wait_ready()
    if not args.no_warmup:
        pool.warmup()

    pool.start_watchdog()

    print(f"\n{'=' * 60}")
    print(f"  MinerU Server READY")
    print(f"  http://0.0.0.0:{args.port}")
    print(f"  {num_workers} workers, max concurrent: {max_conc_str}")
    print(f"  {cpu_threads} CPU threads per worker")
    print(f"  Stuck timeout: {args.stuck_timeout}s, recycle: {recycle_str}")
    print(f"{'=' * 60}\n")

    try:
        uvicorn.run(app, host="0.0.0.0", port=args.port)
    finally:
        pool.kill_all()

if __name__ == "__main__":
    main()