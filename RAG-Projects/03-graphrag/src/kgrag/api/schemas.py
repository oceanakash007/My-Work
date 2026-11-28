"""Request and response contracts for the HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["auto", "local", "global", "vector"] = "auto"
    include_context: bool = False
    # Context is opt-in rather than always returned. A local answer carries up
    # to forty units including whole source passages, which is a large
    # response body for a caller that only wanted the answer -- and it is the
    # part most likely to contain text the caller should not be logging.


class QueryResponse(BaseModel):
    question: str
    answer: str
    mode: str
    classifier: str
    confidence: float
    reason: str
    linked_entities: list[str] = Field(default_factory=list)
    abstained: bool
    degraded: bool
    degraded_reason: str
    latency_ms: float
    model: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    context: list[dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    ready: bool
    entities: int
    relations: int
    communities: int
    levels: int
    isolated_entities: int
    largest_component: int
    chunks_indexed: int
    embedder: str
    generator: str
    insecure_defaults: list[str] = Field(default_factory=list)


class EntityView(BaseModel):
    entity_id: str
    name: str
    type: str
    description: str
    aliases: list[str]
    support: int
    doc_ids: list[str]
    degree: int
    neighbours: list[dict[str, Any]]


class CommunityView(BaseModel):
    community_id: str
    level: int
    title: str
    summary: str
    summary_model: str
    size: int
    rank: float
    entities: list[str]
