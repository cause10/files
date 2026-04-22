from bs4 import BeautifulSoup, Tag
import re

# =============================================================================
# TABLE UTILS
# =============================================================================

def html_tables_to_md(text: str) -> str:
    """Replace all HTML tables in text with markdown tables.
    Uses regex to find <table> blocks, only parses those with BS4 (fast)."""
    if "<table" not in text.lower():
        return text

    def _replace_match(match):
        html = match.group(0)
        try:
            soup = BeautifulSoup(html, "html.parser")
            table = soup.find("table")
            if table:
                md = _table_to_md(table)
                if md:
                    return md
        except Exception:
            pass
        return html  # fallback: keep original

    return re.sub(r"<table[\s>].*?</table>", _replace_match, text, flags=re.DOTALL | re.IGNORECASE)


def _table_to_md(table: Tag) -> str | None:
    """Convert a single <table> to markdown, expanding rowspan/colspan."""
    rows = table.find_all("tr")
    if not rows:
        return None

    # Build grid with rowspan/colspan expansion
    grid = _expand_spans(rows)
    if not grid or not grid[0]:
        return None

    num_cols = max(len(r) for r in grid)

    # Normalize: pad short rows
    for row in grid:
        while len(row) < num_cols:
            row.append("")

    # Clean cell text
    for i, row in enumerate(grid):
        for j, cell in enumerate(row):
            grid[i][j] = _clean_cell(cell)

    # Build markdown
    lines = []
    for i, row in enumerate(grid):
        line = "| " + " | ".join(row) + " |"
        lines.append(line)
        if i == 0:
            lines.append("| " + " | ".join("---" for _ in row) + " |")

    return "\n" + "\n".join(lines) + "\n"


def _expand_spans(rows) -> list[list[str]]:
    """Expand rowspan/colspan into a flat grid of cell contents."""
    grid = []

    for row_idx, row in enumerate(rows):
        while len(grid) <= row_idx:
            grid.append([])
        col_idx = 0

        for cell in row.find_all(["td", "th"], recursive=False):
            # Skip past cells already filled by rowspan from above
            while col_idx < len(grid[row_idx]) and grid[row_idx][col_idx] is not None:
                col_idx += 1

            rowspan = _safe_int(cell.get("rowspan", 1))
            colspan = _safe_int(cell.get("colspan", 1))
            content = cell.get_text(separator=" ", strip=True)

            # Fill grid: only first cell gets content, rest get empty
            for r in range(row_idx, row_idx + rowspan):
                while len(grid) <= r:
                    grid.append([])
                while len(grid[r]) < col_idx + colspan:
                    grid[r].append(None)
                for c in range(col_idx, col_idx + colspan):
                    if r == row_idx and c == col_idx:
                        grid[r][c] = content
                    else:
                        grid[r][c] = ""

            col_idx += colspan

    # Replace any remaining None with empty string
    for i, row in enumerate(grid):
        grid[i] = [cell if cell is not None else "" for cell in row]

    return grid


def _safe_int(val, default=1) -> int:
    try:
        return max(1, int(val))
    except (ValueError, TypeError):
        return default


def _clean_cell(text: str) -> str:
    """Clean cell text for markdown: collapse whitespace, escape pipes."""
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("|", "\\|")
    text = text.replace("\n", " ")
    return text