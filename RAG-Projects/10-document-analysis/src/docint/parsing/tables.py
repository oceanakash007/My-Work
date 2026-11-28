"""Table extraction, with a rectangle for every cell.

Why per-cell boxes rather than one box for the table: a financial extraction
says "operating expenses for 2025 is (21,340)", and a reviewer asked to check
that should be shown *that cell*. A table-sized highlight on a twenty-row income
statement asks them to do the finding themselves, which is the work the
extraction was supposed to have done.

pdfplumber gives cell geometry from `Table.rows[].cells`, and this module's job
is to turn that into something with the same shape as the extracted text so the
two can never drift: `rows[r][c]` is the text and `cell_boxes[r][c]` is where it
is.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from docint.logging_setup import get_logger
from docint.models import BBox, TableBlock
from docint.settings import Settings

log = get_logger(__name__)

NUMERIC = re.compile(r"^\(?-?[\d,]+(?:\.\d+)?\)?%?$")
# A column of dates is as much a data column as a column of figures. Counting
# only numbers rejected the milestone table in `sow-harbourgate.pdf`, whose
# three data columns are a code, a description and a date -- a perfectly
# ordinary contract schedule.
DATEISH = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")


def _clean(cell: Any) -> str:
    if cell is None:
        return ""
    return " ".join(str(cell).split())


def looks_like_a_table(rows: list[list[str]]) -> bool:
    """Reject pdfplumber's enthusiasm.

    Run over a page of prose, the whitespace strategy will happily return the
    whole page as one tall "table" — and because the caller then masks that
    region out of the text stream, the result is a document with no prose in it
    at all. Every condition here exists to prevent that specific outcome:
    several rows, a consistent width, short cells, and — the decisive one for a
    financial statement — a column that is mostly numbers.
    """
    if len(rows) < 3:
        return False
    widths = {len(row) for row in rows}
    if len(widths) > 2 or max(widths) < 2:
        return False
    cells = [cell for row in rows for cell in row if cell]
    if not cells:
        return False
    short = sum(1 for cell in cells if len(cell) <= 40) / len(cells)
    if short < 0.85:
        return False
    structured = sum(1 for cell in cells if NUMERIC.match(cell) or DATEISH.match(cell)) / len(cells)
    return structured >= 0.2


def extract_tables(doc_id: str, page: Any, page_number: int, settings: Settings) -> list[TableBlock]:
    if not settings.parsing.extract_tables:
        return []
    found: list[TableBlock] = []
    strategies = [
        {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
        {"vertical_strategy": "text", "horizontal_strategy": "text", "text_tolerance": 3},
    ]
    consumed: list[BBox] = []
    for index, strategy in enumerate(strategies):
        try:
            candidates = page.find_tables(table_settings=strategy)
        except Exception as exc:  # pragma: no cover - pdfplumber on odd geometry
            log.debug("table_strategy_failed", page=page_number, strategy=index, error=str(exc)[:120])
            continue
        for candidate in candidates:
            box = BBox(
                x0=float(candidate.bbox[0]),
                top=float(candidate.bbox[1]),
                x1=float(candidate.bbox[2]),
                bottom=float(candidate.bbox[3]),
            ).rounded()
            # A ruled table found first wins; the whitespace pass must not
            # return the same region again under a different name.
            if any(_overlaps(box, done) for done in consumed):
                continue
            grid = [[_clean(cell) for cell in row] for row in candidate.extract()]
            if not looks_like_a_table(grid):
                continue
            consumed.append(box)
            found.append(_to_block(doc_id, page_number, candidate, grid, box))
    return found


def _to_block(doc_id: str, page_number: int, candidate: Any, grid: list[list[str]], box: BBox) -> TableBlock:
    boxes: list[tuple[BBox | None, ...]] = []
    for row in candidate.rows:
        row_boxes: list[BBox | None] = []
        for cell in row.cells:
            if cell is None:
                row_boxes.append(None)
            else:
                row_boxes.append(
                    BBox(x0=float(cell[0]), top=float(cell[1]), x1=float(cell[2]), bottom=float(cell[3])).rounded()
                )
        boxes.append(tuple(row_boxes))

    header = tuple(grid[0]) if grid else ()
    body = tuple(tuple(row) for row in grid[1:])
    # The header's own boxes are dropped along with its row so that
    # `rows[r][c]` and `cell_boxes[r][c]` address the same cell. Off-by-one
    # between text and geometry is the bug that puts a highlight one row above
    # the number it claims to show.
    cell_boxes = tuple(boxes[1:]) if len(boxes) > 1 else ()
    payload = f"{doc_id}|{page_number}|{box.top}|{len(body)}"
    return TableBlock(
        table_id=f"t_{hashlib.blake2b(payload.encode('utf-8'), digest_size=6).hexdigest()}",
        doc_id=doc_id,
        page=page_number,
        bbox=box,
        header=header,
        rows=body,
        cell_boxes=cell_boxes,
    )


def _overlaps(one: BBox, two: BBox) -> bool:
    horizontal = min(one.x1, two.x1) - max(one.x0, two.x0)
    vertical = min(one.bottom, two.bottom) - max(one.top, two.top)
    if horizontal <= 0 or vertical <= 0:
        return False
    smaller = min(one.width * one.height, two.width * two.height) or 1.0
    return (horizontal * vertical) / smaller > 0.4


def to_number(cell: str) -> float | None:
    """Read an accounting figure, brackets and all.

    "(21,340)" is negative twenty-one thousand three hundred and forty. A parser
    that reads it as positive makes every subtotal check fail, and a parser that
    silently returns None makes them all pass vacuously.
    """
    text = cell.strip().replace(",", "").replace("%", "")
    if not text:
        return None
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1]
    try:
        value = float(text)
    except ValueError:
        return None
    return -value if negative else value
