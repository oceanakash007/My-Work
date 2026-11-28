"""The data contracts. The `Anchor` is the one that matters.

Everything in this system exists to make one thing true: **every extracted fact
can be traced to the exact place in the source PDF that says it** — not the
document, not the page, but a rectangle on a page containing a quoted span of
text inside a named clause.

That is not over-engineering for a legal or financial corpus. "Page 2" is a
useless citation in a forty-page agreement: a reviewer has to read the page to
find out whether the answer is there, which is the work the extraction was
supposed to save. "Section 5.1, page 2, at these coordinates, quoting these
eleven words" is a citation a reviewer can verify in two seconds and an auditor
can accept.
"""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, date, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BBox(BaseModel):
    """A rectangle on a page, in PDF points, top-left origin.

    pdfplumber reports `top` growing downwards from the top of the page while
    PDF's own coordinate space grows upwards from the bottom. Mixing the two is
    the single most common cause of a highlight box that lands on the wrong
    paragraph, so this class is documented as top-left throughout and
    `to_pdf_space` is the only place the flip happens.
    """

    model_config = ConfigDict(frozen=True)

    x0: float
    top: float
    x1: float
    bottom: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def to_pdf_space(self, page_height: float) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) with y growing upwards, for a PDF drawing library."""
        return (self.x0, page_height - self.bottom, self.x1, page_height - self.top)

    def union(self, other: BBox) -> BBox:
        return BBox(
            x0=min(self.x0, other.x0),
            top=min(self.top, other.top),
            x1=max(self.x1, other.x1),
            bottom=max(self.bottom, other.bottom),
        )

    def scaled(self, factor: float) -> BBox:
        """Same rectangle in a raster image rendered at `factor` times 72 dpi."""
        return BBox(x0=self.x0 * factor, top=self.top * factor, x1=self.x1 * factor, bottom=self.bottom * factor)

    def contains_point(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.top <= y <= self.bottom

    def rounded(self, digits: int = 2) -> BBox:
        """Coordinates rounded, for stable comparison and stable hashes.

        Floating-point noise from a re-render would otherwise make an
        idempotent extraction look like a changed one.
        """
        return BBox(
            x0=round(self.x0, digits),
            top=round(self.top, digits),
            x1=round(self.x1, digits),
            bottom=round(self.bottom, digits),
        )


class BlockKind(StrEnum):
    TITLE = "title"
    HEADING = "heading"
    BODY = "body"
    CLAUSE = "clause"
    TABLE_ROW = "table_row"
    FOOTER = "footer"
    SIGNATURE = "signature"


class TextBlock(BaseModel):
    """A run of text with a rectangle. The atom of the parse."""

    model_config = ConfigDict(frozen=True)

    block_id: str
    page: int = Field(ge=1)
    kind: BlockKind
    text: str
    bbox: BBox
    font_size: float = 0.0
    bold: bool = False


class Clause(BaseModel):
    """A numbered or titled division of a document.

    Legal documents are *addressed* by clause: an obligation lives in "Section
    5.1" or "ARTICLE IV", and that label is how every other document, email and
    dispute refers to it. Chunking on token windows throws the labels away and
    with them the only stable address the document has.
    """

    model_config = ConfigDict(frozen=True)

    clause_id: str
    label: str = ""
    """As printed: "Section 5.1", "ARTICLE IV", "4.1", "Schedule 1"."""
    normalised: str = ""
    """Canonical form for comparison: "5.1" for all of "Section 5.1", "5.1", "ARTICLE V / 5.1"."""
    heading: str = ""
    depth: int = 0
    page: int = Field(default=1, ge=1)
    bbox: BBox
    text: str = ""
    defined_terms: tuple[str, ...] = ()
    """Capitalised defined terms introduced here, e.g. ("Effective Date", "Services")."""

    @property
    def citation(self) -> str:
        parts = [part for part in (self.label, self.heading) if part]
        head = " — ".join(parts) if parts else "untitled"
        return f"[{head}, p{self.page}]"


class Anchor(BaseModel):
    """Where a fact came from. The heart of the audit trail.

    `quote` is stored as well as the coordinates, deliberately. Coordinates
    alone go stale the moment a document is re-rendered by a different producer,
    and a citation that cannot be checked after a re-render is not an audit
    trail. With the quote, a stale box can be re-found by searching for the
    text; `parsing/verify.py` does exactly that and reports the drift.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    page: int = Field(ge=1)
    bbox: BBox
    quote: str = ""
    clause_label: str = ""
    clause_id: str = ""
    block_ids: tuple[str, ...] = ()

    @property
    def citation(self) -> str:
        where = f"{self.clause_label}, " if self.clause_label else ""
        return f"[{self.doc_id}, {where}p{self.page}]"

    def fingerprint(self) -> str:
        """Stable identity of this location, for idempotency checks."""
        box = self.bbox.rounded()
        payload = f"{self.doc_id}|{self.page}|{box.x0},{box.top},{box.x1},{box.bottom}|{self.quote.strip()}"
        return hashlib.blake2b(payload.encode("utf-8"), digest_size=12).hexdigest()


class FieldStatus(StrEnum):
    AUTO_ACCEPTED = "auto_accepted"
    NEEDS_REVIEW = "needs_review"
    HUMAN_APPROVED = "human_approved"
    HUMAN_CORRECTED = "human_corrected"
    NOT_FOUND = "not_found"


class ExtractedField(BaseModel):
    """One field, its value, where it came from, and how sure we are.

    Confidence and anchor travel *with the value*, not in a sidecar. A schema
    whose fields are plain values and whose confidences live in a parallel
    dictionary loses the association at the first refactor, and then every
    consumer has to be trusted to look up the right one.
    """

    name: str
    value: Any = None
    raw: str = ""
    """The text the value was read from, before any normalisation."""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    anchor: Anchor | None = None
    status: FieldStatus = FieldStatus.AUTO_ACCEPTED
    reasons: list[str] = Field(default_factory=list)
    """Why it needs review, or why confidence is low. Written for a human."""
    method: str = ""
    """Which rule or model produced it, for debugging a systematic error."""

    @property
    def found(self) -> bool:
        return self.value is not None and self.status is not FieldStatus.NOT_FOUND

    def flag(self, reason: str) -> ExtractedField:
        """Route to review, with the reason FIRST.

        First, not appended. A reviewer reads the top line of a queue entry, and
        appending put "confidence 0.70 is below the threshold" underneath three
        neutral observations about where the value was found — so the queue
        showed every flagged field explaining why it was fine.
        """
        return self.model_copy(
            update={
                "status": FieldStatus.NEEDS_REVIEW,
                "reasons": [reason, *self.reasons],
            }
        )


class ValidationIssue(BaseModel):
    """A cross-field contradiction. Names the fields, not just the document."""

    model_config = ConfigDict(frozen=True)

    rule: str
    severity: Literal["error", "warning"] = "error"
    message: str
    fields: tuple[str, ...] = ()
    detail: str = ""


class ExtractionStatus(StrEnum):
    COMPLETE = "complete"
    NEEDS_REVIEW = "needs_review"
    FAILED = "failed"


class Extraction(BaseModel):
    """Everything extracted from one document under one schema, one version.

    `extractor_version` and `prompt_version` are stored on the record itself.
    Reproducibility in this domain means being able to say "this number was
    extracted by version 3 of the contract prompt against model X on this date",
    and a store that keeps only the latest values cannot answer an auditor who
    asks what the system said in March.
    """

    extraction_id: str
    doc_id: str
    schema_name: str
    schema_version: str
    extractor_version: str
    prompt_version: str
    model_name: str
    fields: list[ExtractedField] = Field(default_factory=list)
    issues: list[ValidationIssue] = Field(default_factory=list)
    status: ExtractionStatus = ExtractionStatus.COMPLETE
    document_hash: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    seconds: float = 0.0

    def field(self, name: str) -> ExtractedField | None:
        return next((item for item in self.fields if item.name == name), None)

    def value(self, name: str) -> Any:
        found = self.field(name)
        return found.value if found else None

    @property
    def needs_review(self) -> list[ExtractedField]:
        return [item for item in self.fields if item.status is FieldStatus.NEEDS_REVIEW]

    @property
    def mean_confidence(self) -> float:
        scored = [item.confidence for item in self.fields if item.found]
        return sum(scored) / len(scored) if scored else 0.0

    def fingerprint(self) -> str:
        """Identity of the *result*, for idempotency assertions.

        Deliberately excludes `created_at`, `extraction_id` and timings: two
        runs of the same extractor over the same bytes must fingerprint
        identically, and a timestamp would guarantee they never do.
        """
        parts = [self.doc_id, self.schema_name, self.schema_version, self.extractor_version, self.prompt_version]
        for item in sorted(self.fields, key=lambda field: field.name):
            anchor = item.anchor.fingerprint() if item.anchor else "-"
            # `status` is part of the identity of a result, not metadata about
            # it. Leaving it out made the fingerprint blind to routing: changing
            # the review policy so that contradictions no longer reach a human
            # produced the same fingerprint, so nothing was re-saved and the
            # store kept its old, correct-looking routing while the live policy
            # had stopped flagging anything. The eval read the stale rows and
            # passed.
            parts.append(f"{item.name}={item.value!r}@{anchor}#{item.confidence:.4f}/{item.status.value}")
        for issue in sorted(self.issues, key=lambda issue: issue.rule):
            parts.append(f"!{issue.rule}")
        return hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=16).hexdigest()


class Chunk(BaseModel):
    """A retrievable span, anchored. Used for open-ended questions."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    text: str
    anchor: Anchor
    clause_label: str = ""
    heading: str = ""
    kind: BlockKind = BlockKind.BODY

    @property
    def citation(self) -> str:
        return self.anchor.citation


class Retrieved(BaseModel):
    chunk: Chunk
    rank: int
    score: float
    matched_on: str = "text"


class Citation(BaseModel):
    """What a caller needs to open the PDF at the right place and check."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    page: int
    bbox: BBox
    quote: str
    clause_label: str = ""
    marker: str = ""

    @classmethod
    def from_anchor(cls, anchor: Anchor) -> Citation:
        return cls(
            doc_id=anchor.doc_id,
            page=anchor.page,
            bbox=anchor.bbox,
            quote=anchor.quote,
            clause_label=anchor.clause_label,
            marker=anchor.citation,
        )


class Answer(BaseModel):
    """An answer, and the route by which it was obtained.

    `source` is not cosmetic. A question about a property of the extracted data
    ("which contracts have a notice period under thirty days?") must be answered
    by querying the structured store, because re-running text retrieval over
    every document to answer it is both slower and wrong — retrieval returns
    what looks relevant, not what satisfies a predicate.
    """

    question: str
    text: str
    source: Literal["structured", "retrieval", "none"] = "retrieval"
    citations: list[Citation] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    retrieved: list[Retrieved] = Field(default_factory=list)
    abstained: bool = False
    redacted: bool = False
    seconds: float = 0.0


class Document(BaseModel):
    """A parsed PDF: blocks, clauses, tables, and the hash of the bytes."""

    doc_id: str
    path: str
    title: str = ""
    pages: int = 0
    page_sizes: list[tuple[float, float]] = Field(default_factory=list)
    blocks: list[TextBlock] = Field(default_factory=list)
    clauses: list[Clause] = Field(default_factory=list)
    tables: list[TableBlock] = Field(default_factory=list)
    document_hash: str = ""
    parser_version: str = ""
    notes: list[str] = Field(default_factory=list)

    def page_blocks(self, page: int) -> list[TextBlock]:
        return [block for block in self.blocks if block.page == page]

    def clause_for(self, block: TextBlock) -> Clause | None:
        """Which clause a block sits inside, by page then by vertical position."""
        candidates = [
            clause for clause in self.clauses if clause.page == block.page and clause.bbox.top <= block.bbox.top + 1.0
        ]
        return max(candidates, key=lambda clause: clause.bbox.top) if candidates else None

    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks)

    def page_size(self, page: int) -> tuple[float, float]:
        if 1 <= page <= len(self.page_sizes):
            return self.page_sizes[page - 1]
        return (595.276, 841.89)


class TableBlock(BaseModel):
    """A table, kept as rows *and* anchored per cell.

    Financial extraction needs the cell's rectangle, not the table's: "operating
    expenses, 2025" is one number in one cell, and a reviewer asked to check it
    should be shown that cell rather than a page-sized box.
    """

    model_config = ConfigDict(frozen=True)

    table_id: str
    doc_id: str
    page: int = Field(ge=1)
    bbox: BBox
    header: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    cell_boxes: tuple[tuple[BBox | None, ...], ...] = ()
    caption: str = ""

    def cell(self, row: int, column: int) -> str:
        if 0 <= row < len(self.rows) and 0 <= column < len(self.rows[row]):
            return self.rows[row][column]
        return ""

    def cell_box(self, row: int, column: int) -> BBox | None:
        if 0 <= row < len(self.cell_boxes) and 0 <= column < len(self.cell_boxes[row]):
            return self.cell_boxes[row][column]
        return None

    def find_row(self, label: str) -> int:
        """The row whose first cell matches a label, case- and space-insensitively."""
        wanted = _squash(label)
        for index, row in enumerate(self.rows):
            if row and _squash(row[0]) == wanted:
                return index
        for index, row in enumerate(self.rows):
            if row and wanted in _squash(row[0]):
                return index
        return -1

    def column_for(self, header: str) -> int:
        wanted = _squash(header)
        for index, name in enumerate(self.header):
            if _squash(name) == wanted:
                return index
        return -1


Document.model_rebuild()


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


# -- helpers shared across modules ------------------------------------------------ #

MONEY = re.compile(
    r"(?P<currency>GBP|EUR|USD|£|€|\$)\s?(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d+)?)"
    r"|(?P<amount2>\d{1,3}(?:,\d{3})*(?:\.\d+)?)\s?(?P<currency2>GBP|EUR|USD|pounds|euros|dollars)"
)
DATE_LONG = re.compile(
    r"\b(?P<day>\d{1,2})\s+(?P<month>January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+(?P<year>\d{4})\b",
    re.I,
)
DATE_ISO = re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\b")

_MONTHS = {
    name.lower(): number
    for number, name in enumerate(
        [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ],
        start=1,
    )
}


def parse_date(text: str) -> date | None:
    """Parse the two formats this corpus uses, and refuse everything else.

    Deliberately narrow. A permissive date parser will read "4 April 2024" out
    of a sentence about a *different* agreement, and in this domain a confidently
    wrong date is worse than a missing one. Callers pass a span they have
    already located, not a whole page.
    """
    match = DATE_LONG.search(text)
    if match:
        month = _MONTHS.get(match.group("month").lower())
        if month:
            return date(int(match.group("year")), month, int(match.group("day")))
    match = DATE_ISO.search(text)
    if match:
        return date(int(match.group("year")), int(match.group("month")), int(match.group("day")))
    return None


class Money(BaseModel):
    """An amount with its currency. Never a bare float.

    A liability cap of 850,000 is meaningless without knowing whether it is
    pounds or euros, and two caps in different currencies cannot be compared.
    Keeping them together makes the structured query "caps above one million"
    answerable honestly — it has to refuse to compare across currencies, and it
    can only know to refuse if the currency is still attached.
    """

    model_config = ConfigDict(frozen=True)

    amount: float
    currency: str = "GBP"

    @field_validator("currency")
    @classmethod
    def _normalise(cls, value: str) -> str:
        symbols = {"£": "GBP", "€": "EUR", "$": "USD", "pounds": "GBP", "euros": "EUR", "dollars": "USD"}
        return symbols.get(value.strip().lower(), symbols.get(value.strip(), value.strip().upper()))

    def __str__(self) -> str:
        return f"{self.currency} {self.amount:,.0f}"

    @model_validator(mode="after")
    def _sane(self) -> Money:
        if self.amount < 0:
            raise ValueError("a monetary amount in these schemas is never negative")
        return self


def parse_money(text: str) -> Money | None:
    match = MONEY.search(text)
    if not match:
        return None
    amount = match.group("amount") or match.group("amount2")
    currency = match.group("currency") or match.group("currency2") or "GBP"
    if not amount:
        return None
    return Money(amount=float(amount.replace(",", "")), currency=currency)


class UncorrectableFieldError(ValueError):
    """A reviewer's text cannot be read as this field's type.

    Raised rather than stored. Accepting "forty five" for a numeric field would
    put a string where every structured query expects a number, and the query
    would then skip the field silently — the correction would appear in the
    review UI and in the audit log, and be absent from every answer.
    """


def coerce_like(original: Any, text: str) -> Any:
    """Read a reviewer's text as the type the field already holds.

    A review UI is a text box, and a text box returns a string. Storing that
    string beside a numeric column is how a corrected notice period of 45 days
    keeps answering questions as 14: the text changes, the number does not, and
    nothing complains.

    Composite values (a list of parties, a set of obligations) are refused. A
    single text box cannot express them unambiguously, and guessing at a
    structure is worse here than declining to.
    """
    value = text.strip()
    if not value:
        raise UncorrectableFieldError("a correction must supply a new value")
    if isinstance(original, list | dict | tuple):
        raise UncorrectableFieldError(
            f"{type(original).__name__} fields cannot be corrected from a text box; "
            "fix the extraction rule, or correct the individual fields it is built from"
        )
    if isinstance(original, bool):
        return _as_bool(value)
    if isinstance(original, Money):
        return _as_money(value)
    if isinstance(original, date | datetime):
        return _as_date(value)
    if isinstance(original, int | float):
        return _as_number(value, whole=isinstance(original, int))
    if original is None:
        return _as_untyped(value)
    return value


def _as_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"true", "yes", "y", "1"}:
        return True
    if lowered in {"false", "no", "n", "0"}:
        return False
    raise UncorrectableFieldError(f"{value!r} is not true or false")


def _as_money(value: str) -> Money:
    money = parse_money(value)
    if money is None:
        raise UncorrectableFieldError(f"{value!r} is not an amount with a currency, e.g. 'GBP 1,200,000'")
    return money


def _as_date(value: str) -> date:
    parsed = parse_date(value)
    if parsed is None:
        raise UncorrectableFieldError(f"{value!r} is not a date this system reads, e.g. '2027-01-12'")
    return parsed


def _as_number(value: str, whole: bool) -> float | int:
    try:
        number = float(value.replace(",", "").replace("_", ""))
    except ValueError:
        raise UncorrectableFieldError(f"{value!r} is not a number") from None
    return int(number) if whole and number.is_integer() else number


def _as_untyped(value: str) -> Any:
    """A field that was not found has no type to imitate.

    A date-shaped or number-shaped correction is read as one so it lands in the
    column a query will look in; anything else stays text.
    """
    parsed = parse_date(value)
    if parsed is not None:
        return parsed
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return value
