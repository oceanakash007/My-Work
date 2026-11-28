"""Data contracts.

The parent/child split is the central design decision of this system and the
models make it explicit rather than leaving it to a ``parent_id`` field that
may or may not be set.

A **child** is what gets embedded and matched: small (~200 tokens), so a query
about one specific clause lands on the chunk that contains it rather than on a
1500-token section where the clause is a tenth of the text and the embedding is
a blur of everything else in it.

A **parent** is what gets read: a whole section (~1500 tokens), so the
generator sees the clause in context -- its defined terms, its exceptions, the
sentence before it that changes its meaning. A child is never sent to the
generator alone.

Everything carries provenance down to the section, because the answer to a
cross-document question is worthless without "which document, which section".
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


NonEmptyStr = Annotated[str, Field(min_length=1)]


class RoundTrips(BaseModel):
    """A model whose JSON can be read back.

    ``model_dump`` includes ``@computed_field`` values and ``extra="forbid"``
    rejects them on the way in; a model that serialises perfectly and cannot
    be loaded is a failure that only a save-then-load path exposes. Excluding
    computed fields at dump time handles the top level only -- a nested
    ``Decomposition.decomposed`` still went out and was still refused on the
    way back (caught by the round-trip test). So the fix is on the way IN:
    every model drops its own computed-field keys before validation, at any
    depth, and ``dump`` stays a plain JSON dump.
    """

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
# documents
# --------------------------------------------------------------------------- #


class DocType(StrEnum):
    CONTRACT = "contract"
    POLICY = "policy"
    REPORT = "report"
    MEMO = "memo"
    OTHER = "other"


class DocumentMeta(Frozen):
    """Filterable metadata. Every field here is a first-class query parameter.

    Kept flat and typed on purpose: Qdrant payload filters work on scalar
    fields, and "filter by department" only works if department is a string
    field with a payload index, not a key inside a nested JSON blob.
    """

    doc_type: DocType = DocType.OTHER
    department: str = ""
    author: str = ""
    counterparty: str = ""
    effective_date: str = ""  # ISO date, kept as a string for range filters
    year: int = 0
    tags: list[str] = Field(default_factory=list)


class Document(Frozen):
    doc_id: NonEmptyStr
    title: str = ""
    path: str = ""
    text: str = ""
    meta: DocumentMeta = DocumentMeta()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def content_hash(self) -> str:
        return content_hash(self.text)


# --------------------------------------------------------------------------- #
# chunks
# --------------------------------------------------------------------------- #


class ParentChunk(Frozen):
    """A section: what the generator reads."""

    parent_id: NonEmptyStr
    doc_id: NonEmptyStr
    ordinal: int = Field(ge=0)
    heading: str = ""
    text: NonEmptyStr
    token_count: int = Field(ge=0)

    @staticmethod
    def make(doc_id: str, ordinal: int, heading: str, text: str, token_count: int) -> ParentChunk:
        return ParentChunk(
            parent_id=stable_id("p", doc_id, str(ordinal)),
            doc_id=doc_id,
            ordinal=ordinal,
            heading=heading,
            text=text,
            token_count=token_count,
        )


class ChildChunk(Mutable):
    """A passage: what gets embedded and matched.

    ``duplicate_of`` points at the canonical child when this one is a near
    duplicate. The duplicate is still stored and still searchable -- it is
    flagged, not discarded -- so a query scoped to *this* document by filter
    still finds its own copy of the boilerplate, while an unscoped query is
    not flooded with 500 copies of the same disclaimer.
    """

    child_id: NonEmptyStr
    parent_id: NonEmptyStr
    doc_id: NonEmptyStr
    ordinal: int = Field(ge=0)
    text: NonEmptyStr
    token_count: int = Field(ge=0)
    duplicate_of: str | None = None
    duplicate_similarity: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_duplicate(self) -> bool:
        return self.duplicate_of is not None

    @staticmethod
    def make(doc_id: str, parent_id: str, ordinal: int, text: str, token_count: int) -> ChildChunk:
        return ChildChunk(
            child_id=stable_id("c", parent_id, str(ordinal)),
            parent_id=parent_id,
            doc_id=doc_id,
            ordinal=ordinal,
            text=text,
            token_count=token_count,
        )


# --------------------------------------------------------------------------- #
# retrieval
# --------------------------------------------------------------------------- #


class SearchFilter(Frozen):
    """Metadata filters as first-class query parameters.

    Applied INSIDE the vector search (Qdrant pre-filtering), never as a
    post-filter on the top-k. A post-filter on k=10 that keeps 2 matching
    results has silently thrown away recall; a pre-filter on the same query
    returns 10 matching results.
    """

    doc_types: list[DocType] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    departments: list[str] = Field(default_factory=list)
    counterparties: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    year_from: int | None = None
    year_to: int | None = None
    tags: list[str] = Field(default_factory=list)
    include_duplicates: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def is_empty(self) -> bool:
        return not any(
            [
                self.doc_types,
                self.doc_ids,
                self.departments,
                self.counterparties,
                self.authors,
                self.year_from is not None,
                self.year_to is not None,
                self.tags,
            ]
        )


class Hit(Mutable):
    """One retrieved child, with the parent it expands to."""

    child: ChildChunk
    parent: ParentChunk
    doc_id: NonEmptyStr
    doc_title: str = ""
    meta: DocumentMeta = DocumentMeta()
    dense_score: float = 0.0
    rerank_score: float | None = None
    rank: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.dense_score

    @computed_field  # type: ignore[prop-decorator]
    @property
    def locator(self) -> str:
        """The citation form: ``doc_id § heading``."""
        heading = self.parent.heading or f"section {self.parent.ordinal + 1}"
        return f"{self.doc_id} § {heading}"


class SourceGroup(Mutable):
    """Hits grouped by source document, which is what the generator receives.

    Grouping before generation is what makes per-document attribution
    possible: the prompt presents "Document A: [sections]", "Document B:
    [sections]", and every claim in the answer is asked to name which.
    """

    doc_id: NonEmptyStr
    doc_title: str = ""
    meta: DocumentMeta = DocumentMeta()
    hits: list[Hit] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def best_score(self) -> float:
        return max((h.score for h in self.hits), default=0.0)


class SubQuestion(Frozen):
    text: NonEmptyStr
    filter: SearchFilter = SearchFilter()
    reason: str = ""


class Decomposition(Frozen):
    original: NonEmptyStr
    sub_questions: list[SubQuestion] = Field(default_factory=list)
    strategy: str = "none"  # none | per_document | per_facet | llm
    population: int = 0  # documents the question was judged to range over
    # When the population exceeds the fan-out cap, the sub-questions cover
    # only the first `len(sub_questions)` of `population` documents. That is
    # stated in the answer, because "7 of 8 contracts allow X" is a different
    # claim from "7 of the 8 contracts searched, out of 40, allow X".
    capped: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def decomposed(self) -> bool:
        return len(self.sub_questions) > 1


class RetrievalTrace(Mutable):
    candidates: int = 0
    after_dedup_collapse: int = 0
    after_diversity: int = 0
    reranked: int = 0
    duplicates_suppressed: int = 0
    per_document_cap_hits: int = 0
    latency_ms: dict[str, float] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# answers
# --------------------------------------------------------------------------- #


class Claim(Frozen):
    """One sentence of the answer and the sources it rests on.

    ``locators`` is a list because a genuinely cross-document claim -- "both
    contracts allow termination for convenience" -- rests on two sources, and
    a citation model that allows one per claim forces the writer to either
    pick one (wrong) or split the claim (worse).
    """

    text: NonEmptyStr
    locators: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)


class SubAnswer(Mutable):
    question: NonEmptyStr
    answer: str = ""
    claims: list[Claim] = Field(default_factory=list)
    groups: list[SourceGroup] = Field(default_factory=list)
    abstained: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    # How well the best claim matches the sub-question: the extractive
    # generator's normalised term overlap, or 1.0 for a model answer with
    # citations. Used to ORDER a structured comparison, so that the one
    # contract that actually answers "which vendor provides X" is listed
    # first rather than alphabetically eighth.


class Answer(Mutable):
    question: str
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    decomposition: Decomposition
    sub_answers: list[SubAnswer] = Field(default_factory=list)
    groups: list[SourceGroup] = Field(default_factory=list)
    trace: RetrievalTrace = RetrievalTrace()
    abstained: bool = False
    degraded: bool = False
    degraded_reason: str = ""
    model: str = ""
    latency_ms: float = 0.0
    answered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cited_documents(self) -> list[str]:
        return sorted({d for c in self.claims for d in c.doc_ids})


# --------------------------------------------------------------------------- #
# ingestion
# --------------------------------------------------------------------------- #


class IngestOutcome(StrEnum):
    ADDED = "added"
    UPDATED = "updated"
    UNCHANGED = "unchanged"
    DELETED = "deleted"
    FAILED = "failed"


class IngestRecord(Frozen):
    doc_id: NonEmptyStr
    outcome: IngestOutcome
    parents: int = 0
    children: int = 0
    duplicates: int = 0
    error: str = ""


class IngestReport(Mutable):
    records: list[IngestRecord] = Field(default_factory=list)
    seconds: float = 0.0

    def count(self, outcome: IngestOutcome) -> int:
        return sum(1 for r in self.records if r.outcome is outcome)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> str:
        return (
            f"{self.count(IngestOutcome.ADDED)} added, "
            f"{self.count(IngestOutcome.UPDATED)} updated, "
            f"{self.count(IngestOutcome.UNCHANGED)} unchanged, "
            f"{self.count(IngestOutcome.DELETED)} deleted, "
            f"{self.count(IngestOutcome.FAILED)} failed; "
            f"{sum(r.children for r in self.records)} children, "
            f"{sum(r.duplicates for r in self.records)} flagged duplicate; "
            f"{self.seconds:.2f}s"
        )


class CollectionStats(Frozen):
    name: str
    points: int = 0
    documents: int = 0
    duplicates: int = 0
    embedder: str = ""
    dim: int = 0
    is_live: bool = False
