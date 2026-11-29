"""Words to blocks, with a rectangle on every one.

`pdfplumber.extract_text()` returns a string and throws the geometry away. That
is fine for a chatbot and unusable here: the geometry *is* the citation. So this
module works at the word level and keeps the box at every step — word, line,
block — because a box reconstructed after the fact is a guess.

Two details that decide whether the boxes are trustworthy:

**Coordinates stay in pdfplumber's top-left space** all the way through, and
the flip to PDF's bottom-left space happens in exactly one place
(`BBox.to_pdf_space`). Every misplaced-highlight bug in a system like this comes
from doing that conversion twice, or in two places with different page heights.

**Blocks are built from lines, and lines from words on a shared baseline** — not
from pdfplumber's own `extract_words(use_text_flow=True)`, which is faster and
merges across column boundaries. This corpus is single-column, so that would
work today and break on the first two-column exhibit.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from docint.models import BBox, BlockKind, TextBlock
from docint.telemetry import WATERMARK_GLYPHS

PARSER_VERSION = "layout-1"


@dataclass
class Word:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    size: float
    font: str

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2.0

    @property
    def bold(self) -> bool:
        return "bold" in self.font.lower()


@dataclass
class Line:
    words: list[Word] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(word.text for word in self.words)

    @property
    def bbox(self) -> BBox:
        return BBox(
            x0=min(word.x0 for word in self.words),
            top=min(word.top for word in self.words),
            x1=max(word.x1 for word in self.words),
            bottom=max(word.bottom for word in self.words),
        )

    @property
    def size(self) -> float:
        """The modal size, not the mean: one superscript should not move it."""
        sizes = [round(word.size, 1) for word in self.words]
        return max(set(sizes), key=sizes.count)

    @property
    def bold(self) -> bool:
        """Bold if most of the line is. A single bold word is emphasis."""
        return sum(1 for word in self.words if word.bold) * 2 > len(self.words)

    @property
    def indent(self) -> float:
        return min(word.x0 for word in self.words)


def read_words(page: Any) -> list[Word]:
    raw = page.extract_words(extra_attrs=["size", "fontname", "upright"], keep_blank_chars=False)
    return [
        Word(
            text=item["text"],
            x0=float(item["x0"]),
            top=float(item["top"]),
            x1=float(item["x1"]),
            bottom=float(item["bottom"]),
            size=float(item.get("size", 0.0)),
            font=str(item.get("fontname", "")),
        )
        for item in raw
    ]


def drop_decorative(words: list[Word], modal: float) -> tuple[list[Word], int]:
    """Remove watermark and stamp glyphs. Returns the words kept, and how many went.

    Legal documents are covered in overlays: "DRAFT", "CONFIDENTIAL", "COPY",
    a court stamp, and — in this repository's own corpus — "SYNTHETIC SAMPLE".
    Rotated text is rasterised glyph by glyph by most producers, so pdfplumber
    reports each letter as its own word at a very large point size, and those
    letters then interleave into the body text. It is not subtle once seen:

        'Section 3. Termination L'
        '3.1 Either party may terminate this Agreement by giving P the other ...'

    The `L` and the `P` are two letters of the watermark, and a liability clause
    that reads "giving P the other party" is a clause no reviewer will trust and
    no regex will match.

    The rule: a glyph more than three times the modal body size AND no longer
    than two characters is decoration. Both conditions are needed — a cover-page
    title is large but is made of real words, and the letter "I" in a sentence is
    short but is body-sized.

    **Its limit, stated plainly:** a watermark drawn as a single unrotated text
    run ("CONFIDENTIAL" as one word at 44pt) is not caught by this, because it
    is indistinguishable from a title by size and length alone. That case needs
    a page-region exclusion, and `docs/OPERATIONS.md` says how to configure one.
    """
    if modal <= 0:
        return words, 0
    kept = [word for word in words if not (word.size > modal * 3.0 and len(word.text.strip()) <= 2)]
    return kept, len(words) - len(kept)


def body_size(words: list[Word]) -> float:
    """The modal font size — the body text, by definition the most common."""
    if not words:
        return 0.0
    sizes = [round(word.size, 1) for word in words]
    return max(set(sizes), key=sizes.count)


def group_lines(words: list[Word], tolerance: float = 2.2) -> list[Line]:
    lines: list[Line] = []
    for word in sorted(words, key=lambda item: (round(item.top, 1), item.x0)):
        placed = False
        for line in reversed(lines[-3:]):
            if abs(line.words[-1].middle - word.middle) <= tolerance:
                line.words.append(word)
                placed = True
                break
        if not placed:
            lines.append(Line([word]))
    for line in lines:
        line.words.sort(key=lambda item: item.x0)
    return lines


def group_blocks(lines: list[Line], paragraph_gap: float) -> list[list[Line]]:
    """Lines into blocks, split on vertical gaps, indent changes and headings.

    The gap is measured against the previous line's own height rather than a
    fixed number of points, so a document set in 8pt and one set in 12pt split
    in the same places. A fixed threshold tuned on one produces one block per
    line on the other.
    """
    blocks: list[list[Line]] = []
    current: list[Line] = []
    for line in lines:
        if not current:
            current = [line]
            continue
        previous = current[-1]
        gap = line.bbox.top - previous.bbox.bottom
        height = max(previous.bbox.height, 1.0)
        indent_shift = abs(line.indent - previous.indent) > 8.0
        size_shift = abs(line.size - previous.size) > 0.6
        if gap > paragraph_gap * height or indent_shift or size_shift or previous.bold != line.bold:
            blocks.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append(current)
    return blocks


_CLAUSE_START = re.compile(
    r"^\s*(?:"
    r"(?:section|clause|article|schedule|annex|appendix|exhibit|part)\s+[\dIVXLC]+(?:\.\d+)*"
    r"|[\dIVXLC]+\.\d+(?:\.\d+)*"
    r"|\d+\.\s"
    r")",
    re.I,
)
_SIGNATURE = re.compile(r"(?i)^\s*(signed|signature|for and on behalf of|executed)\b")


def classify(block: list[Line], modal_size: float, page_height: float) -> BlockKind:
    """What kind of block this is, from geometry and typography.

    Order matters. The footer test comes first because a running footer in the
    bottom margin can look like body text and would otherwise land in the middle
    of a clause; the heading tests come before the clause test because
    "Section 5. Limitation of Liability" is both, and heading is the more useful
    answer.
    """
    text = " ".join(line.text for line in block).strip()
    top = block[0].bbox.top
    size = max(line.size for line in block)
    bold = any(line.bold for line in block)

    if top > page_height - 72 and len(text) < 160:
        return BlockKind.FOOTER
    if _SIGNATURE.match(text):
        return BlockKind.SIGNATURE
    if size > modal_size * 1.35 and len(text) < 120:
        return BlockKind.TITLE
    if bold and len(text) < 120:
        return BlockKind.HEADING
    if _CLAUSE_START.match(text):
        return BlockKind.CLAUSE
    return BlockKind.BODY


def block_id(doc_id: str, page: int, bbox: BBox, text: str) -> str:
    """Stable across runs over the same bytes, and only over the same bytes.

    Includes the rounded geometry as well as the text, because two identical
    sentences in different places are different blocks — and a citation that
    resolved to "one of these two" would be no citation at all.
    """
    box = bbox.rounded()
    payload = f"{doc_id}|{page}|{box.x0},{box.top},{box.x1},{box.bottom}|{text}"
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest()


def blocks_for_page(
    doc_id: str,
    page: Any,
    page_number: int,
    paragraph_gap: float,
    mask: list[BBox] | None = None,
) -> list[TextBlock]:
    """Every text block on one page, in reading order, each with its rectangle.

    `mask` excludes regions already consumed by a table. Without it a financial
    statement's figures appear twice — once as table cells and once as prose —
    and a reviewer shown the prose copy has no cell to check against.
    """
    words = read_words(page)
    if not words:
        return []
    if mask:
        words = [word for word in words if not _inside_any(word, mask)]
        if not words:
            return []

    modal = body_size(words)
    words, decorative = drop_decorative(words, modal)
    if decorative:
        WATERMARK_GLYPHS.inc(decorative)
    if not words:
        return []
    height = float(page.height)
    out: list[TextBlock] = []
    for group in group_blocks(group_lines(words), paragraph_gap):
        text = " ".join(line.text for line in group).strip()
        if not text:
            continue
        bbox = group[0].bbox
        for line in group[1:]:
            bbox = bbox.union(line.bbox)
        kind = classify(group, modal, height)
        out.append(
            TextBlock(
                block_id=block_id(doc_id, page_number, bbox, text),
                page=page_number,
                kind=kind,
                text=merge_hyphenation(text),
                bbox=bbox.rounded(),
                font_size=round(max(line.size for line in group), 2),
                bold=any(line.bold for line in group),
            )
        )
    # Footers last, whatever their position: they are page furniture, and a
    # footer emitted mid-page breaks the clause a reader is following.
    body = [block for block in out if block.kind is not BlockKind.FOOTER]
    footers = [block for block in out if block.kind is BlockKind.FOOTER]
    return [*body, *footers]


def _inside_any(word: Word, regions: list[BBox]) -> bool:
    centre_x = (word.x0 + word.x1) / 2.0
    centre_y = (word.top + word.bottom) / 2.0
    return any(region.contains_point(centre_x, centre_y) for region in regions)


_HYPHEN = re.compile(r"(\w)-\s+(\w)")


def merge_hyphenation(text: str) -> str:
    """Rejoin a word split across a line break.

    Applied once, to a word followed by whitespace — never to "twenty-four",
    where the hyphen is part of the word and no break follows it.
    """
    return _HYPHEN.sub(r"\1\2", text)
