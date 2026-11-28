"""Request and response bodies. Separate from the domain models on purpose.

The domain models carry everything (parents, dense scores, duplicate pointers);
the API returns what a caller can use. Coupling the two means every internal
refactor is a breaking API change.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from docrag.models import DocType


class FilterBody(BaseModel):
    model_config = {"extra": "forbid"}

    doc_types: list[DocType] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list, max_length=200)
    departments: list[str] = Field(default_factory=list)
    counterparties: list[str] = Field(default_factory=list)
    authors: list[str] = Field(default_factory=list)
    year_from: int | None = Field(default=None, ge=1900, le=2200)
    year_to: int | None = Field(default=None, ge=1900, le=2200)
    tags: list[str] = Field(default_factory=list)
    include_duplicates: bool = False


class QueryRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=2000)
    filter: FilterBody = Field(default_factory=FilterBody)
    decompose: bool | None = Field(default=None, description="Force decomposition on/off; None = automatic.")
    max_per_document: int | None = Field(default=None, ge=1, le=50)
    include_sources: bool = True


class ClaimView(BaseModel):
    text: str
    locators: list[str]
    doc_ids: list[str]


class SourceView(BaseModel):
    doc_id: str
    doc_title: str
    locator: str
    score: float
    is_duplicate: bool
    excerpt: str


class SubAnswerView(BaseModel):
    question: str
    doc_ids: list[str]
    answer: str
    abstained: bool
    confidence: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    degraded: bool
    degraded_reason: str
    latency_ms: float
    model: str
    strategy: str
    decomposed: bool
    population: int
    capped: bool
    cited_documents: list[str]
    claims: list[ClaimView]
    sub_answers: list[SubAnswerView]
    sources: list[SourceView]
    trace: dict[str, Any]


class IngestRequest(BaseModel):
    model_config = {"extra": "forbid"}

    directory: str | None = Field(default=None, description="Corpus directory; default from settings.")


class IngestResponse(BaseModel):
    summary: str
    records: list[dict[str, Any]]
    seconds: float


class DeleteRequest(BaseModel):
    model_config = {"extra": "forbid"}

    doc_ids: list[str] = Field(min_length=1, max_length=500)


class DeleteResponse(BaseModel):
    summary: str
    purged: dict[str, bool]


class HealthResponse(BaseModel):
    ready: bool
    live_collection: str | None
    collections: list[str]
    points: int
    documents: int
    duplicates: int
    embedder: str
    generator: str
    reranker: str
    insecure_defaults: list[str]


class StatsResponse(BaseModel):
    collection: str
    points: int
    duplicates: int
    documents: int
    doc_types: dict[str, int]
    departments: dict[str, int]
    years: dict[str, int]
    embedder: str
