"""Pydantic v2 data contracts for the whole pipeline.

Every boundary in this system -- ingestion -> index -> retrieval -> generation ->
eval -> API -- exchanges one of the models defined here. Nothing passes raw dicts
across a module boundary. That is what makes the pipeline auditable: any object
that shows up in a log or a trace can be round-tripped through a schema.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class ChunkStrategy(str, Enum):
    """The three from-scratch chunking strategies."""

    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"


class RetrievalMode(str, Enum):
    DENSE = "dense"
    LEXICAL = "lexical"
    HYBRID = "hybrid"


class SourceKind(str, Enum):
    TXT = "txt"
    MARKDOWN = "md"
    PDF = "pdf"


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #


class SourceDocument(BaseModel):
    """A raw document as loaded from disk, before chunking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str = Field(..., description="Stable id: relative path of the source file.")
    path: str
    kind: SourceKind
    text: str
    # page_offsets[i] = character offset in `text` at which page i+1 begins.
    # For non-paginated formats this is [0] (the whole doc is "page 1").
    page_offsets: list[int] = Field(default_factory=lambda: [0])
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("page_offsets")
    @classmethod
    def _offsets_sorted(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("page_offsets must contain at least one offset")
        if v[0] != 0:
            raise ValueError("page_offsets must start at 0")
        if any(b < a for a, b in zip(v, v[1:], strict=False)):
            raise ValueError("page_offsets must be non-decreasing")
        return v

    def page_for_offset(self, offset: int) -> int:
        """1-indexed page number containing `offset`."""
        page = 1
        for i, start in enumerate(self.page_offsets):
            if offset >= start:
                page = i + 1
            else:
                break
        return page

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


class ChunkSpan(BaseModel):
    """Exactly where a chunk came from inside its source document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)
    line_start: int = Field(..., ge=1)
    line_end: int = Field(..., ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> ChunkSpan:
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        if self.line_end < self.line_start:
            raise ValueError("line_end must be >= line_start")
        return self


class Chunk(BaseModel):
    """The atomic retrievable unit."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    source_path: str
    chunk_index: int = Field(..., ge=0)
    text: str
    span: ChunkSpan
    strategy: ChunkStrategy
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @staticmethod
    def make_hash(text: str) -> str:
        """Stable content hash used for dedup and incremental re-indexing.

        Normalised on whitespace so that a cosmetic reflow of a source file does
        not force a re-embed of every chunk in it.
        """
        normalised = " ".join(text.split())
        return hashlib.sha256(normalised.encode("utf-8")).hexdigest()

    @staticmethod
    def make_id(doc_id: str, chunk_index: int, content_hash: str) -> str:
        return f"{doc_id}::{chunk_index:05d}::{content_hash[:12]}"

    @property
    def token_estimate(self) -> int:
        """Cheap 4-chars-per-token estimate. Good enough for budget guards."""
        return max(1, len(self.text) // 4)


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #


class ScoredChunk(BaseModel):
    """A chunk plus the provenance of every score that touched it.

    `stage_scores` is the debugging surface that makes OPERATIONS.md's
    "was this a retrieval failure or a generation failure?" question answerable:
    you can see the dense score, the lexical score, the fused score and the
    reranker score side by side for every candidate.
    """

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float
    stage_scores: dict[str, float] = Field(default_factory=dict)
    ranks: dict[str, int] = Field(default_factory=dict)

    def with_stage(self, stage: str, score: float, rank: int | None = None) -> ScoredChunk:
        stage_scores = {**self.stage_scores, stage: score}
        ranks = dict(self.ranks)
        if rank is not None:
            ranks[stage] = rank
        return ScoredChunk(chunk=self.chunk, score=score, stage_scores=stage_scores, ranks=ranks)


class RetrievalDiagnostics(BaseModel):
    """Per-query retrieval telemetry, attached to every answer."""

    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode
    dense_candidates: int = 0
    lexical_candidates: int = 0
    fused_candidates: int = 0
    after_mmr: int = 0
    after_rerank: int = 0
    reranker_used: bool = False
    top_score: float = 0.0
    score_margin: float = Field(
        default=0.0,
        description="top1 - top2 reranked score. A small margin means the ranking was a coin flip.",
    )
    low_confidence: bool = False
    latency_ms: dict[str, float] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    chunks: list[ScoredChunk]
    diagnostics: RetrievalDiagnostics


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    marker: int = Field(..., ge=1, description="The [n] marker used in the answer text.")
    chunk_id: str
    source_path: str
    page_start: int
    page_end: int
    line_start: int
    line_end: int
    score: float
    preview: str


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    text: str
    citations: list[Citation]
    diagnostics: RetrievalDiagnostics
    abstained: bool = False
    model: str = ""
    usage: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


class GoldenExample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    expected_answer: str
    expected_sources: list[str] = Field(
        default_factory=list,
        description="Source file basenames that MUST appear in the citations.",
    )
    must_abstain: bool = False
    tags: list[str] = Field(default_factory=list)


class ExampleScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    answer: str
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    context_precision: float = Field(..., ge=0.0, le=1.0)
    context_recall: float = Field(..., ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    source_hit: bool
    abstained: bool
    notes: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    n_examples: int
    faithfulness: float
    context_precision: float
    context_recall: float
    answer_relevancy: float
    source_hit_rate: float
    per_example: list[ExampleScore]
    thresholds: dict[str, float] = Field(default_factory=dict)
    judge: str = "builtin"

    @property
    def failures(self) -> list[str]:
        out: list[str] = []
        for metric, floor in self.thresholds.items():
            actual = getattr(self, metric, None)
            if actual is None:
                continue
            if actual < floor:
                out.append(f"{metric}={actual:.3f} < threshold {floor:.3f}")
        return out

    @property
    def passed(self) -> bool:
        return not self.failures


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., description="Directory or file to ingest, relative to the data root.")
    strategy: ChunkStrategy | None = None
    force: bool = Field(False, description="Re-embed even if the content hash is unchanged.")


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents_seen: int
    documents_indexed: int
    documents_skipped_unchanged: int
    chunks_added: int
    chunks_reused: int
    duration_ms: float
    manifest_id: str


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, Field(min_length=1, max_length=4000)]
    top_k: int = Field(5, ge=1, le=50)
    mode: RetrievalMode = RetrievalMode.HYBRID
    stream: bool = True


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    version: str
    index_ready: bool
    chunks: int
    embedding_model: str
    llm_model: str
    detail: list[str] = Field(default_factory=list)
