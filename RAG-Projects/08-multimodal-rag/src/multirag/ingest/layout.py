"""Layout-aware parsing: turning a page into typed blocks in reading order.

This module exists because of one concrete, reproducible failure. Run a naive
text extractor over page 1 of `data/corpus/annual-load-report.pdf` and the first
paragraph comes out as:

    "Peak system demand is the single figure around Data quality remains the
     principal caveat. Two which the whole capital plan is built. It is measured
     at substations reported estimated rather than metered ..."

Two columns, interleaved line by line, producing sentences nobody wrote. Every
stage downstream inherits it: the chunker splits mid-clause across two unrelated
paragraphs, the embedder indexes prose with no meaning, and the generator quotes
it back with a citation. `docs/ARCHITECTURE.md` section 2 shows the full
before/after.

The passes here, in order, and why that order:

1. **Regions first.** Tables and figures are located before anything else and
   their areas are masked. A table's rows are body-sized text spanning the full
   width, so leaving them in bridges the column gutter and column detection
   finds one column where there are two.
2. **Columns by gap, not by assumption.** The x-positions of body words are
   projected onto a coverage histogram; a vertical strip that no word touches,
   wide enough and tall enough, is a gutter. Nothing assumes two columns, or
   equal widths, or a page-centre split.
3. **Lines, then blocks.** Words group into lines by baseline, lines into blocks
   by vertical gap *within a column*.
4. **Kinds.** Headings by font size against the page's modal body size; captions
   by the "Figure N"/"Table N" prefix or by italic adjacency; footers by
   position.
5. **Reading order by bands.** A full-width element (heading, figure, table)
   closes the current band: everything above it is emitted column by column,
   then the element, then a new band starts. This is what makes the extracted
   text read the way the page reads.

The alternative backends — `unstructured` with a layout model, and the naive
linear extractor — are both selectable, the first because a real deployment may
already have it and the second because the comparison is the argument.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from multirag.models import BBox, Block, BlockKind, stable_id

# A caption declares itself. Every other signal — italics, position, size — is
# corroborating evidence; this prefix is the primary one, and it is the reason
# a caption printed ABOVE its figure (see `field-survey.pdf`) still associates
# correctly.
CAPTION_PREFIX = re.compile(r"^\s*(figure|fig\.|table|tab\.|chart|exhibit|plate)\s*(\d+|[ivxlc]+)\s*[.:)—-]", re.I)
LABEL = re.compile(r"^\s*(figure|fig\.|table|tab\.|chart|exhibit|plate)\s*(\d+|[ivxlc]+)", re.I)
BOLD_OR_ITALIC = re.compile(r"bold|oblique|italic", re.I)


@dataclass
class Word:
    """One extracted word with the geometry and styling the passes need."""

    text: str
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    font: str

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2.0


@dataclass
class Line:
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)

    @property
    def bbox(self) -> BBox:
        return BBox(
            x0=min(w.x0 for w in self.words),
            top=min(w.top for w in self.words),
            x1=max(w.x1 for w in self.words),
            bottom=max(w.bottom for w in self.words),
        )

    @property
    def size(self) -> float:
        return max(word.size for word in self.words)

    @property
    def font(self) -> str:
        return self.words[0].font if self.words else ""


@dataclass(frozen=True)
class Region:
    """A masked area — a table or a figure — that text passes must ignore."""

    bbox: BBox
    kind: str


def to_words(raw: list[dict[str, Any]]) -> list[Word]:
    out: list[Word] = []
    for item in raw:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        out.append(
            Word(
                text=text,
                x0=float(item["x0"]),
                x1=float(item["x1"]),
                top=float(item["top"]),
                bottom=float(item["bottom"]),
                size=float(item.get("size", 0.0) or 0.0),
                font=str(item.get("fontname", "")),
            )
        )
    return out


def inside(word: Word, regions: list[Region], tolerance: float = 1.0) -> bool:
    for region in regions:
        box = region.bbox
        if (
            word.x0 >= box.x0 - tolerance
            and word.x1 <= box.x1 + tolerance
            and word.top >= box.top - tolerance
            and word.bottom <= box.bottom + tolerance
        ):
            return True
    return False


# --------------------------------------------------------------------------- #
# columns
# --------------------------------------------------------------------------- #


def body_size(words: list[Word]) -> float:
    """The page's modal font size — the baseline everything else is judged
    against. A fixed threshold fails on the first document with a different
    house style."""
    sizes = [round(word.size, 1) for word in words if word.size > 0]
    if not sizes:
        return 0.0
    try:
        return float(statistics.mode(sizes))
    except statistics.StatisticsError:  # pragma: no cover - mode is defined for non-empty data in 3.8+
        return float(statistics.median(sizes))


def find_columns(
    words: list[Word],
    page_width: float,
    *,
    min_gap: float,
    max_columns: int,
    bin_size: float = 2.0,
    max_band_occupancy: float = 0.12,
) -> list[tuple[float, float]]:
    """Column x-ranges, found by looking for vertical strips no word touches.

    Only body-sized words vote, and a strip counts as a gutter only if it is
    empty in all but a small fraction of the page's occupied lines. Both
    conditions are load-bearing: headings span the gutter by design, and so
    does any single wide line.
    """
    if not words:
        return [(0.0, page_width)]
    modal = body_size(words)
    voters = [w for w in words if modal == 0.0 or w.size <= modal * 1.15] or words

    bins = max(1, int(page_width / bin_size) + 1)
    # Coverage is measured per (x-bin, y-band), not per x-bin. A gutter is a
    # strip that is empty down MOST of the page, and a one-dimensional
    # histogram cannot express that: a single wide line — a figure caption, a
    # long heading, one full-width table row — covers the gutter in one band
    # and closes it for the whole page. That is not hypothetical. Lengthening
    # one caption from "Figure 1: System peak demand by year" to "...by year
    # (2019-2024)" merged the two columns of `annual-load-report.pdf` and
    # reproduced, inside this parser, the exact interleaving it exists to
    # prevent.
    band_height = max(6.0, (modal or 9.0) * 1.3)
    bands: dict[int, list[bool]] = {}
    for word in voters:
        band = int(word.top / band_height)
        row = bands.setdefault(band, [False] * bins)
        start = max(0, int(word.x0 / bin_size))
        end = min(bins - 1, int(word.x1 / bin_size))
        for index in range(start, end + 1):
            row[index] = True
    if not bands:
        return [(0.0, page_width)]

    occupied = len(bands)
    occupancy = [sum(1 for row in bands.values() if row[index]) / occupied for index in range(bins)]
    covered = [value > max_band_occupancy for value in occupancy]

    # Maximal runs of uncovered bins, ignoring the margins.
    gaps: list[tuple[float, float]] = []
    index = 0
    while index < bins:
        if covered[index]:
            index += 1
            continue
        start = index
        while index < bins and not covered[index]:
            index += 1
        left, right = start * bin_size, index * bin_size
        if left > 0.0 and right < page_width and (right - left) >= min_gap:
            gaps.append((left, right))

    if not gaps:
        left = min(w.x0 for w in voters)
        right = max(w.x1 for w in voters)
        return [(left, right)]

    # Widest gaps first: on a page with one real gutter and several accidental
    # ones (a short line, a centred figure caption), the gutter is the widest.
    gaps.sort(key=lambda gap: gap[1] - gap[0], reverse=True)
    chosen = sorted(gaps[: max_columns - 1])
    bounds: list[tuple[float, float]] = []
    left = min(w.x0 for w in voters)
    for gap_start, gap_end in chosen:
        bounds.append((left, gap_start))
        left = gap_end
    bounds.append((left, max(w.x1 for w in voters)))
    return [(a, b) for a, b in bounds if b - a > min_gap]


def column_of(bbox: BBox, columns: list[tuple[float, float]]) -> int:
    """Which column a box belongs to — the one it overlaps most.

    A box overlapping more than one column by a wide margin is full-width and
    handled as a band break by the reading-order pass, not squeezed into a
    column here.
    """
    best, best_overlap = 0, -1.0
    for index, (left, right) in enumerate(columns):
        overlap = max(0.0, min(bbox.x1, right) - max(bbox.x0, left))
        if overlap > best_overlap:
            best, best_overlap = index, overlap
    return best


def spans_columns(bbox: BBox, columns: list[tuple[float, float]], threshold: float = 0.35) -> bool:
    if len(columns) < 2:
        return False
    touched = 0
    for left, right in columns:
        overlap = max(0.0, min(bbox.x1, right) - max(bbox.x0, left))
        if overlap > (right - left) * threshold:
            touched += 1
    return touched >= 2


# --------------------------------------------------------------------------- #
# lines and blocks
# --------------------------------------------------------------------------- #


def group_lines(words: list[Word], tolerance: float = 2.5) -> list[Line]:
    """Words into lines by shared baseline."""
    lines: list[Line] = []
    for word in sorted(words, key=lambda w: (round(w.top, 1), w.x0)):
        placed = False
        for line in reversed(lines[-3:]):
            if abs(line.words[-1].middle - word.middle) <= tolerance:
                line.words.append(word)
                placed = True
                break
        if not placed:
            lines.append(Line([word]))
    for line in lines:
        line.words.sort(key=lambda w: w.x0)
    return lines


def group_blocks(lines: list[Line], paragraph_gap: float) -> list[list[Line]]:
    """Lines into blocks by vertical gap.

    The gap is measured against the *previous line's height* rather than a
    constant, so a document set in 14pt does not become one block per paragraph
    and one set in 8pt does not become one block per page.
    """
    blocks: list[list[Line]] = []
    current: list[Line] = []
    previous: Line | None = None
    for line in lines:
        if previous is None:
            current = [line]
        else:
            gap = line.bbox.top - previous.bbox.bottom
            height = max(previous.bbox.height, 1.0)
            if gap > max(paragraph_gap, height * 0.6):
                blocks.append(current)
                current = [line]
            else:
                current.append(line)
        previous = line
    if current:
        blocks.append(current)
    return blocks


def classify(lines: list[Line], modal_size: float, page_height: float, heading_ratio: float) -> BlockKind:
    text = " ".join(line.text for line in lines).strip()
    top = min(line.bbox.top for line in lines)
    size = max(line.size for line in lines)
    font = lines[0].font

    if CAPTION_PREFIX.match(text):
        return BlockKind.CAPTION
    if top > page_height * 0.93:
        return BlockKind.FOOTER
    if modal_size and size >= modal_size * heading_ratio and len(text.split()) <= 14:
        return BlockKind.HEADING
    # A short bold line that is not a caption is a run-in heading. Length is
    # the guard: bold is also used for emphasis mid-paragraph, and treating a
    # bold phrase as a heading would reset the section on every emphasis.
    if BOLD_OR_ITALIC.search(font) and "bold" in font.lower() and len(text.split()) <= 10:
        return BlockKind.HEADING
    return BlockKind.BODY


# --------------------------------------------------------------------------- #
# reading order
# --------------------------------------------------------------------------- #


@dataclass
class Placed:
    kind: BlockKind
    bbox: BBox
    text: str
    column: int
    spans: bool
    payload: Any = None


def reading_order(placed: list[Placed], columns: list[tuple[float, float]]) -> list[Placed]:
    """Order blocks the way a person reads the page.

    Bands: a full-width element closes the band above it. Within a band, each
    column is emitted top-to-bottom, left to right. Sorting by `top` alone —
    which is what naive extraction effectively does — interleaves the columns;
    sorting by `(column, top)` alone puts a heading that appears halfway down
    the page after everything in column 0, including text that follows it.
    """
    if len(columns) < 2:
        return sorted(placed, key=lambda item: (item.kind is BlockKind.FOOTER, item.bbox.top, item.bbox.x0))

    ordered: list[Placed] = []
    band: list[Placed] = []
    # Running footers belong at the end of the page whatever column they sit
    # in. Left in the band they come out between the last paragraph of column 0
    # and the first of column 1, which is where nobody reads them.
    footers = [item for item in placed if item.kind is BlockKind.FOOTER]
    body = [item for item in placed if item.kind is not BlockKind.FOOTER]

    def flush() -> None:
        band.sort(key=lambda item: (item.column, item.bbox.top, item.bbox.x0))
        ordered.extend(band)
        band.clear()

    for item in sorted(body, key=lambda item: (item.bbox.top, item.bbox.x0)):
        if item.spans:
            flush()
            ordered.append(item)
        else:
            band.append(item)
    flush()
    ordered.extend(sorted(footers, key=lambda item: item.bbox.top))
    return ordered


# --------------------------------------------------------------------------- #
# captions
# --------------------------------------------------------------------------- #


def caption_label(text: str) -> str:
    match = LABEL.match(text)
    if not match:
        return ""
    kind = match.group(1).rstrip(".").title()
    kind = {"Fig": "Figure", "Tab": "Table"}.get(kind, kind)
    return f"{kind} {match.group(2)}"


def associate_caption(
    target: BBox,
    captions: list[tuple[BBox, str]],
    *,
    max_gap: float,
    min_overlap: float,
) -> tuple[str, str] | None:
    """Find the caption belonging to a figure or table.

    Two conditions, both required: vertical proximity and horizontal
    alignment. Proximity alone is the classic figure-caption misassociation —
    on a two-column page the nearest text to a figure in column 0 is very often
    the body text of column 1, and a system that takes it describes one figure
    with another's words and never notices.

    Below is preferred over above, because that is where captions overwhelmingly
    sit; an above-caption is accepted at a smaller distance so a figure whose
    caption is above it is still described correctly.
    """
    best: tuple[float, BBox, str] | None = None
    for box, text in captions:
        overlap = target.horizontal_overlap(box)
        if overlap < min_overlap:
            continue
        if box.top >= target.bottom:
            distance = box.top - target.bottom
            penalty = 0.0
        elif box.bottom <= target.top:
            distance = target.top - box.bottom
            penalty = max_gap * 0.5
        else:
            continue
        if distance > max_gap:
            continue
        score = distance + penalty
        if best is None or score < best[0]:
            best = (score, box, text)
    if best is None:
        return None
    return best[2], caption_label(best[2])


def make_block(
    doc_id: str,
    page: int,
    item: Placed,
    order: int,
    section: str,
) -> Block:
    return Block(
        block_id=stable_id("b", doc_id, str(page), str(order), item.text[:80]),
        doc_id=doc_id,
        page=page,
        kind=item.kind,
        bbox=item.bbox,
        order=order,
        column=item.column,
        text=item.text,
        section=section,
    )


def page_sections(blocks: list[Block]) -> dict[str, str]:
    """Map each block to the heading that governs it.

    Sections are assigned in reading order, which is the only order in which
    "the heading above this paragraph" is a meaningful phrase — another thing
    that silently breaks when reading order is wrong.
    """
    out: dict[str, str] = {}
    current = ""
    for block in blocks:
        if block.kind is BlockKind.HEADING:
            current = block.text.strip()
        out[block.block_id] = current
    return out


def merge_hyphenation(text: str) -> str:
    """Rejoin words split across a line break.

    "settle-\nment" is one word, and leaving it split costs the retriever the
    term entirely — it matches neither "settle" nor "settlement".
    """
    return re.sub(r"(\w)-\s+(\w)", r"\1\2", text)


def block_text(lines: list[Line]) -> str:
    return merge_hyphenation(" ".join(line.text for line in lines).strip())


def baseline_crosses_gutter(line: list[Word], columns: list[tuple[float, float]], min_gap: float) -> bool:
    """Is this baseline one line running across the gutter, or two beside it?

    Both look identical to a bucketing pass that considers words one at a time,
    and they need opposite treatment: two column lines must never be merged, a
    full-width line must never be split. The tell is the *gap at the gutter*. A
    caption running across the page continues over it with ordinary word
    spacing; two column lines are separated by the whole gutter, which is at
    least `min_gap` wide by construction — that is what made it a gutter.
    """
    if len(columns) < 2:
        return False
    ordered = sorted(line, key=lambda word: word.x0)
    for left_column, right_column in zip(columns, columns[1:], strict=False):
        gutter_start, gutter_end = left_column[1], right_column[0]
        # A word physically sitting in the gutter can only belong to a line
        # that crosses it.
        if any(word.x0 < gutter_end and word.x1 > gutter_start for word in ordered):
            return True
        before = [word.x1 for word in ordered if word.x1 <= gutter_start]
        after = [word.x0 for word in ordered if word.x0 >= gutter_end]
        if before and after and (min(after) - max(before)) < min_gap:
            return True
    return False


def assign_columns(
    words: list[Word],
    columns: list[tuple[float, float]],
    *,
    min_gap: float = 18.0,
    tolerance: float = 2.5,
) -> dict[int, list[Word]]:
    """Bucket WORDS by column, before any line grouping.

    The order matters and getting it wrong reproduces the exact bug this module
    exists to fix. Grouping lines first merges a line in column 0 with the line
    beside it in column 1 — they share a baseline — and the merged "line" then
    reads "Peak system demand is the single figure around Data quality remains
    the principal caveat." Assigning words to columns first makes that
    impossible: the two lines are never candidates to merge because they are
    never in the same bucket.

    The exception is the line that really does run across the page. Bucketing
    it word by word puts its tail in the next column, where it resurfaces as a
    stray fragment somewhere else in the document — the caption of Figure 1
    losing its final word to a paragraph reading "basis." is how this was
    found. So baselines are checked first (`spans_columns`), and a line that
    crosses the gutter continuously is kept whole in the column it starts in.
    """
    grouped: dict[int, list[Word]] = defaultdict(list)
    if len(columns) < 2:
        grouped[0].extend(words)
        return grouped

    for baseline in _baselines(words, tolerance):
        if baseline_crosses_gutter(baseline, columns, min_gap):
            first = min(baseline, key=lambda word: word.x0)
            home = column_of(BBox(x0=first.x0, top=first.top, x1=first.x1, bottom=first.bottom), columns)
            grouped[home].extend(baseline)
            continue
        for word in baseline:
            box = BBox(x0=word.x0, top=word.top, x1=word.x1, bottom=word.bottom)
            grouped[column_of(box, columns)].append(word)
    return grouped


def _baselines(words: list[Word], tolerance: float) -> list[list[Word]]:
    """Words grouped by shared baseline, across the whole page width.

    Deliberately the same rule `group_lines` uses, so a baseline that this pass
    treats as one line is one line there too. Two passes with two notions of
    "same line" would disagree on exactly the borderline cases that matter.
    """
    groups: list[list[Word]] = []
    for word in sorted(words, key=lambda item: (round(item.top, 1), item.x0)):
        placed = False
        for group in reversed(groups[-3:]):
            if abs(group[-1].middle - word.middle) <= tolerance:
                group.append(word)
                placed = True
                break
        if not placed:
            groups.append([word])
    return groups
