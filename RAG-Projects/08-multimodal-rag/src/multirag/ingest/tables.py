"""Tables as data, and tables as sentences.

Two representations of every table, and the pair is the design:

* **Structured rows** — what a reader, a spreadsheet or a calculation needs. A
  number in a table means "utilisation, Eastern region"; flattened to text it
  means "96%", which is not an answer to anything.
* **A linearisation** — one sentence per row, naming the column header beside
  every value, so the table is retrievable by a text embedder at all. A
  tab-separated dump is not: the header sits thirty tokens away from the number
  it labels, and the embedder never connects them.

Keeping only the first makes the table unfindable. Keeping only the second
throws away the structure. `docs/ARCHITECTURE.md` section 4 argues the trade-off
at length; the short version is that they are retrieved by different mechanisms
and cost almost nothing to keep together.

Two extraction strategies, because documents come both ways. Ruling lines are
the strong signal and are tried first; when a table is laid out with whitespace
alone — which `data/corpus/outage-review.pdf` is, deliberately — the fallback
aligns words into columns by x-position. The strategy used is recorded on the
table, because "extracted from rulings" and "guessed from alignment" deserve
different confidence when something looks wrong.
"""

from __future__ import annotations

import re
from typing import Any

from multirag.logging_setup import get_logger
from multirag.models import BBox, Cell, Table, stable_id

NUMERIC = re.compile(r"^[\s$€£]*-?[\d,]+(?:\.\d+)?\s*[%a-zA-Z/]*$")

RULED = {"vertical_strategy": "lines", "horizontal_strategy": "lines"}
UNRULED = {"vertical_strategy": "text", "horizontal_strategy": "text", "text_tolerance": 2}


log = get_logger(__name__)


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _looks_like_a_table(rows: list[list[str]], *, ruled: bool) -> bool:
    """Reject the false positives the alignment strategy produces.

    This guard is not defensive padding — without it the whitespace strategy
    returned a "table" covering the body text of a two-column page, the
    parser masked that region, and the page lost every paragraph it had. The
    conditions below are the ones that separated real tables from prose on this
    corpus:

    * at least three rows and two columns, and a rectangular-ish shape — real
      tables have the same number of cells in nearly every row, prose does not;
    * short cells — a table cell is a label or a value, not a sentence;
    * and, for an UNRULED candidate only, a meaningful share of numeric cells.
      Ruling lines are the author saying "this is a table" and are trusted on
      their own; alignment is a guess, and a guess about prose should lose.
    """
    if len(rows) < 3 or max(len(row) for row in rows) < 2:
        return False
    cells = [cell for row in rows for cell in row if cell]
    if len(cells) < 6:
        return False
    if sum(1 for cell in cells if len(cell.split()) <= 6) / len(cells) < 0.85:
        return False
    widths = [sum(1 for cell in row if cell) for row in rows]
    if max(widths) - min(widths) > 1:
        return False
    if ruled:
        return True
    numeric = sum(1 for cell in cells if NUMERIC.match(cell))
    return numeric / len(cells) >= 0.3


def detect_merged(rows: list[list[str]]) -> tuple[Cell, ...]:
    """Find horizontally merged header cells.

    A merged cell arrives from the extractor as a value followed by blanks on
    the same row. Recording the span matters because the alternative — dropping
    the blanks — silently shifts every subsequent column left, and the resulting
    table looks perfectly well formed while being wrong in every row.
    """
    merged: list[Cell] = []
    for row_index, row in enumerate(rows):
        column = 0
        while column < len(row):
            if not row[column]:
                column += 1
                continue
            span = 1
            while column + span < len(row) and not row[column + span]:
                span += 1
            if span > 1:
                merged.append(Cell(row=row_index, column=column, text=row[column], column_span=span))
            column += span
    return tuple(merged)


def normalise(rows: list[list[str]]) -> list[list[str]]:
    """Pad every row to the widest, so the shape is rectangular.

    An extractor that returns ragged rows makes `rows[i][j]` unsafe everywhere
    downstream, and the bug shows up as an IndexError in the renderer rather
    than as "this table was extracted badly", which is what it is.
    """
    width = max((len(row) for row in rows), default=0)
    return [[*row, *([""] * (width - len(row)))] for row in rows]


def from_extraction(
    doc_id: str,
    page: int,
    bbox: BBox,
    raw: list[list[Any]],
    *,
    strategy: str,
    caption: str = "",
    section: str = "",
) -> Table | None:
    rows = normalise([[_clean(cell) for cell in row] for row in raw])
    rows = [row for row in rows if any(row)]
    if not _looks_like_a_table(rows, ruled=strategy == "ruled"):
        return None
    header, body = rows[0], rows[1:]
    # A header row of numbers is not a header — the table simply has no header
    # row, and treating its first data row as one loses a row and mislabels
    # every value in the linearisation.
    if sum(1 for cell in header if NUMERIC.match(cell)) > len(header) / 2:
        header, body = [], rows
    return Table(
        table_id=stable_id("t", doc_id, str(page), "|".join(header) or str(len(rows))),
        doc_id=doc_id,
        page=page,
        bbox=bbox,
        header=tuple(header),
        rows=tuple(tuple(row) for row in body),
        caption=caption,
        section=section,
        extraction=strategy,
        merged_cells=detect_merged(rows),
    )


def _aligned_regions(page: Any, min_rows: int = 3, min_columns: int = 3, tolerance: float = 4.0) -> list[BBox]:
    """Find unruled table regions by column alignment.

    Necessary because pdfplumber's whitespace strategy, run over a whole page,
    returns the whole page: on `outage-review.pdf` it produced a single
    29-row "table" whose rows were the body paragraphs chopped at arbitrary
    x-positions. The strategy is fine — it was simply given no region to work
    in.

    A table row is a set of words whose left edges line up with the row above
    and the row below. So: bucket words into lines, take each line's tuple of
    left edges, and look for runs of consecutive lines sharing at least
    `min_columns` edges. Prose has no such runs — a paragraph's second line
    starts at the margin and nowhere else.
    """
    words = [w for w in page.extract_words() if str(w.get("text", "")).strip()]
    if not words:
        return []

    lines: dict[int, list[dict[str, Any]]] = {}
    for word in sorted(words, key=lambda w: (round(float(w["top"]), 1), float(w["x0"]))):
        key = int(round(float(word["top"]) / 3.0))
        lines.setdefault(key, []).append(word)

    ordered = [lines[key] for key in sorted(lines)]
    starts = [{round(float(w["x0"]) / tolerance) for w in line} for line in ordered]

    regions: list[BBox] = []
    index = 0
    while index < len(ordered):
        shared = starts[index]
        end = index
        while end + 1 < len(ordered) and len(shared & starts[end + 1]) >= min_columns:
            shared = shared & starts[end + 1]
            end += 1
        if end - index + 1 >= min_rows:
            block = [word for line in ordered[index : end + 1] for word in line]
            regions.append(
                BBox(
                    x0=min(float(w["x0"]) for w in block) - 2.0,
                    top=min(float(w["top"]) for w in block) - 2.0,
                    x1=max(float(w["x1"]) for w in block) + 2.0,
                    bottom=max(float(w["bottom"]) for w in block) + 2.0,
                )
            )
            index = end + 1
        else:
            index += 1
    return regions


def extract_tables(page: Any, doc_id: str, page_number: int) -> list[tuple[Table, BBox]]:
    """Every table on a page, rulings first and alignment as the fallback."""
    found: list[tuple[Table, BBox]] = []
    seen: list[BBox] = []

    for strategy, settings in (("ruled", RULED), ("unruled", UNRULED)):
        # The ruled strategy is given the whole page: rulings ARE the region.
        # The unruled strategy is given only regions whose words line up into
        # columns, because handed a whole page it returns the whole page.
        surfaces: list[tuple[Any, BBox | None]] = [(page, None)]
        if strategy == "unruled":
            surfaces = []
            for region in _aligned_regions(page):
                try:
                    surfaces.append((page.crop((region.x0, region.top, region.x1, region.bottom)), region))
                except Exception as exc:  # pragma: no cover - a region outside the mediabox
                    log.debug("table_region_skipped", page=page.page_number, error=str(exc)[:120])
                    continue
        for surface, region_box in surfaces:
            try:
                candidates = surface.find_tables(table_settings=settings)
            except Exception as exc:  # pragma: no cover - pdfplumber raises on odd geometry
                log.debug("table_surface_skipped", page=page.page_number, error=str(exc)[:120])
                continue
            for candidate in candidates:
                box = BBox(
                    x0=float(candidate.bbox[0]),
                    top=float(candidate.bbox[1]),
                    x1=float(candidate.bbox[2]),
                    bottom=float(candidate.bbox[3]),
                )
                # The unruled pass re-finds every ruled table it has already
                # seen, usually with worse boundaries. First find wins.
                if any(box.horizontal_overlap(other) > 0.6 and box.vertical_gap(other) == 0.0 for other in seen):
                    continue
                table = from_extraction(doc_id, page_number, box, candidate.extract(), strategy=strategy)
                if table is None:
                    continue
                seen.append(box)
                # The mask is the *region*, not the table's own box: pdfplumber
                # reports the box of the cells it resolved, which on an unruled
                # table clips a wrapped header cell. Leaving that word unmasked
                # put a stray "lost" into the page's prose as a heading.
                found.append((table, region_box or box))
    return found
