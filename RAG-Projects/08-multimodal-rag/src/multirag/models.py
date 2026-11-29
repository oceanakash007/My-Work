"""Data contracts.

The organising idea: **a page is a set of typed blocks, not a string.**

Naive PDF extraction produces one string per page in whatever order the content
stream happens to emit, which on a two-column page interleaves the columns line
by line and on a figure-heavy page drops the figure entirely. Everything
downstream then inherits that damage: the chunker splits mid-sentence across two
unrelated columns, the retriever indexes prose that nobody wrote, and the
generator cites it.

So the unit here is a `Block` with a kind (`text`, `heading`, `table`,
`figure`), a page, a bounding box and a reading order that was *computed* rather
than assumed. Three consequences run through the file:

* a **figure** carries its pixels, its caption and — separately — what a vision
  model said about it, so "retrieved because of the image" and "retrieved
  because of the caption" stay distinguishable, which is the whole question this
  system has to be able to answer about itself;
* a **table** carries structured rows *and* a linearisation, because the two are
  retrieved by different mechanisms and the pair is the point;
* every citation carries its **modality**, because "[Figure 2]" and
  "[Section 2.1]" are different kinds of evidence and a reader deserves to know
  which one a sentence rests on.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


def now() -> datetime:
    return datetime.now(UTC)


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


class RoundTrips(BaseModel):
    """Serialises to JSON that can be read back, at any nesting depth."""

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        computed = cls.model_computed_fields
        if computed and isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in computed}
        return data

    def dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Frozen(RoundTrips):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mutable(RoundTrips):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# geometry and blocks
# --------------------------------------------------------------------------- #


class BBox(Frozen):
    """A rectangle in PDF points, top-left origin (pdfplumber's convention)."""

    x0: float
    top: float
    x1: float
    bottom: float

    @computed_field  # type: ignore[prop-decorator]
    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def height(self) -> float:
        return self.bottom - self.top

    def vertical_gap(self, other: BBox) -> float:
        """Points of clear space between two boxes, or 0 if they overlap."""
        return max(0.0, max(self.top, other.top) - min(self.bottom, other.bottom))

    def horizontal_overlap(self, other: BBox) -> float:
        """Shared width as a fraction of the narrower box.

        Used to decide whether a caption belongs to the figure above it. A
        caption is nearly always *under* its figure and *aligned with* it;
        proximity alone associates a caption with whatever happens to be
        closest, which on a two-column page is frequently the wrong column.
        """
        overlap = max(0.0, min(self.x1, other.x1) - max(self.x0, other.x0))
        narrower = min(self.width, other.width) or 1.0
        return overlap / narrower


class Modality(StrEnum):
    """What kind of evidence a block is.

    Not a cosmetic label. The eval's visual-grounding metric is defined over
    it, the citation format is chosen by it, and the retrieval fusion weights
    are set per modality — because a text query scoring 0.61 against a text
    chunk and 0.61 against an image mean different things and must not be
    compared as if they did.
    """

    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"


class BlockKind(StrEnum):
    HEADING = "heading"
    BODY = "body"
    CAPTION = "caption"
    TABLE = "table"
    FIGURE = "figure"
    FOOTER = "footer"


class Block(Frozen):
    """One laid-out region of a page."""

    block_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    kind: BlockKind
    bbox: BBox
    # Reading order *within the page*, computed by the layout pass. Sequential
    # extraction gets this wrong on any multi-column page, which is the single
    # most damaging silent failure in document ingestion.
    order: int = Field(default=0, ge=0)
    column: int = Field(default=0, ge=0)
    text: str = ""
    section: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def words(self) -> int:
        return len(self.text.split())


class Cell(Frozen):
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    text: str = ""
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)


class Table(Frozen):
    """A table as *data*, plus the sentences that make it retrievable.

    Both representations, always. The structured rows are what a reader or a
    downstream calculation needs; the linearisation is what a text embedder can
    match a question against. A system that keeps only the structure cannot
    retrieve the table at all with a natural-language query, and one that keeps
    only the flattened text has thrown away the column a number belongs to —
    which is exactly the information that makes it an answer.
    """

    table_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    bbox: BBox
    header: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    caption: str = ""
    section: str = ""
    extraction: str = "ruled"
    merged_cells: tuple[Cell, ...] = ()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.header) or (len(self.rows[0]) if self.rows else 0))

    def linearise(self) -> str:
        """Row-by-row natural-language sentences.

        "In the Eastern region, peak (MW) is 12,880 and utilisation is 96%."
        Each row becomes one sentence naming its header for every value, so a
        question phrased in the header's words matches the row that answers it
        — which a bare tab-separated dump does not, because the header is then
        thirty words away from the number and the embedder never connects them.
        """
        if not self.rows:
            return self.caption
        header = list(self.header) or [f"column {index + 1}" for index in range(len(self.rows[0]))]
        sentences: list[str] = []
        if self.caption:
            sentences.append(self.caption)
        for row in self.rows:
            label = row[0] if row else ""
            pairs = [f"{name} is {value}" for name, value in zip(header[1:], row[1:], strict=False) if value]
            if pairs:
                sentences.append(f"For {header[0]} {label}, " + ", ".join(pairs) + ".")
        return " ".join(sentences)


class ChartKind(StrEnum):
    BAR = "bar"
    LINE = "line"
    DIAGRAM = "diagram"
    PHOTO = "photo"
    UNKNOWN = "unknown"


class ChartSeries(Frozen):
    """What was read off a chart, in the chart's own units where they are
    legible and in pixel-relative units where they are not."""

    kind: ChartKind
    labels: tuple[str, ...] = ()
    values: tuple[float, ...] = ()
    units: str = ""
    axis_min: float | None = None
    axis_max: float | None = None
    trend: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def readable(self) -> bool:
        return bool(self.values) and self.confidence >= 0.5


class Figure(Frozen):
    """An image, everything known about it, and how that was learned.

    `caption`, `description` and `series` are kept apart on purpose. The
    caption came from the page; the description came from a vision model; the
    series came from the pixels. Merging them into one "text" field is the
    shortcut that makes a text-only system look multimodal — and makes it
    impossible to tell afterwards whether an answer was grounded in the image
    or in words that happened to sit near it.
    """

    figure_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    page: int = Field(ge=1)
    bbox: BBox
    image_path: str = ""
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    caption: str = ""
    label: str = ""
    section: str = ""
    description: str = ""
    description_source: str = "none"
    ocr_text: str = ""
    series: ChartSeries | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def aspect(self) -> float:
        return (self.width / self.height) if self.height else 0.0

    def searchable_text(self) -> str:
        """Everything about this figure that a *text* index can match.

        Deliberately excludes nothing — but note that retrieving a figure by
        this string is retrieving it by its words. The joint image embedding is
        the path that retrieves it by its pixels, and `Retrieved.matched_on`
        records which one fired.
        """
        return " ".join(part for part in (self.label, self.caption, self.description, self.ocr_text) if part)


class Document(Frozen):
    """One parsed source document."""

    doc_id: str = Field(min_length=1)
    path: str = ""
    title: str = ""
    pages: int = Field(default=0, ge=0)
    blocks: tuple[Block, ...] = ()
    tables: tuple[Table, ...] = ()
    figures: tuple[Figure, ...] = ()
    parser: str = ""
    parsed_at: datetime = Field(default_factory=now)
    notes: tuple[str, ...] = ()

    def page_blocks(self, page: int) -> list[Block]:
        return sorted((b for b in self.blocks if b.page == page), key=lambda b: b.order)

    def reading_order_text(self, page: int | None = None) -> str:
        blocks = self.page_blocks(page) if page else sorted(self.blocks, key=lambda b: (b.page, b.order))
        return "\n\n".join(b.text for b in blocks if b.text and b.kind is not BlockKind.FOOTER)


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #


class Chunk(Frozen):
    """One retrievable unit, of any modality."""

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    modality: Modality
    page: int = Field(ge=1)
    text: str = ""
    section: str = ""
    label: str = ""
    source_ref: str = ""
    figure_id: str = ""
    table_id: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def citation(self) -> str:
        """What appears inline in an answer.

        "[Figure 2]" for an image, "[Table 1]" for a table, "[page 3]" or a
        section reference for prose. The reader can tell at a glance which
        claims rest on something visual — and the eval can check it.
        """
        if self.label:
            return f"[{self.label}]"
        if self.section:
            # "Section: " rather than the bare heading, so that every marker in
            # a rendered answer is recognisable as a citation by one regex.
            # Without the prefix a heading like "[Regional demand]" reads as a
            # citation to a person and matches nothing, and the integrity check
            # scores the answer as uncited.
            return f"[Section: {self.section}]"
        return f"[page {self.page}]"


class Retrieved(Frozen):
    """A candidate, with the arithmetic that put it there.

    `matched_on` is the field that makes this system auditable. A figure that
    scored well because its caption contains the query's words is a different
    result from one that scored well because its pixels look like what was
    asked for, and only one of those is evidence that the multimodal path works.
    """

    chunk: Chunk
    score: float = 0.0
    text_score: float = 0.0
    image_score: float = 0.0
    rerank_score: float | None = None
    matched_on: str = "text"
    rank: int = Field(default=0, ge=0)

    def with_rerank(self, score: float, rank: int) -> Retrieved:
        return self.model_copy(update={"rerank_score": score, "score": score, "rank": rank})


class Citation(Frozen):
    marker: str
    modality: Modality
    doc_id: str
    page: int
    label: str = ""
    image_path: str = ""


class Degradation(Frozen):
    """A recorded fallback. Never silent.

    A multimodal system that quietly answers from text when the vision model is
    down looks identical, from the outside, to one that is working — until
    someone checks a chart question months later. Every fallback is recorded
    here, counted in a metric and rendered in the answer.
    """

    stage: str
    reason: str
    fell_back_to: str
    at: datetime = Field(default_factory=now)


CITATION = re.compile(r"\[(?:Figure|Table|Section|page)[^\]]*\]", re.I)
FIGURE_CITATION = re.compile(r"\[Figure[^\]]*\]", re.I)


def cited_markers(text: str) -> list[str]:
    return CITATION.findall(text)


class Answer(Mutable):
    """The generated answer, its evidence and how it was produced."""

    answer_id: str = Field(default_factory=lambda: stable_id("ans", now().isoformat()))
    question: str = Field(min_length=1)
    text: str = ""
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[Retrieved] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)
    degradations: list[Degradation] = Field(default_factory=list)
    generator: str = ""
    seconds: float = 0.0
    abstained: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def visual(self) -> bool:
        """Did any claim in this answer rest on an image?"""
        return any(citation.modality is Modality.FIGURE for citation in self.citations)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def modalities(self) -> list[str]:
        return sorted({citation.modality.value for citation in self.citations})
