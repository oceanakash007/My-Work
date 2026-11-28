"""Request and response bodies.

Every answer body carries its evidence's age. That is not decoration: a client
rendering an answer from a live system has to be able to say "as of 4 minutes
ago", and a client that has to make a second call to find out will not.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from liverag.models import Answer, Passage, SourceHealth, SourceKind


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    # A client may opt out of the cache — useful for a "refresh" button — but
    # cannot opt out of freshness ranking, which is not a preference.
    use_cache: bool = True
    include_passages: bool = False


class PassageView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    locator: str
    source: str
    kind: SourceKind
    title: str
    text: str
    url: str = ""
    published_at: datetime
    age_seconds: float
    similarity: float
    recency_weight: float
    final_score: float
    superseded_by: str = ""

    @staticmethod
    def of(passage: Passage) -> PassageView:
        return PassageView(
            locator=passage.locator,
            source=passage.chunk.source,
            kind=passage.chunk.kind,
            title=passage.chunk.title,
            text=passage.chunk.text,
            url=passage.chunk.url,
            published_at=passage.chunk.published_at,
            age_seconds=round(passage.age_seconds, 3),
            similarity=passage.similarity,
            recency_weight=passage.recency_weight,
            final_score=passage.final_score,
            superseded_by=passage.superseded_by,
        )


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: Answer
    passages: list[PassageView] | None = None


class WebhookEvent(BaseModel):
    """One delivery. Extra keys are *allowed* here, unlike everywhere else.

    A third-party feed will add fields, and rejecting a delivery because the
    publisher started sending `category` would be an outage caused by someone
    else's improvement. Unknown keys are ignored; the fields we use are typed.
    """

    model_config = ConfigDict(extra="allow")

    text: str = Field(min_length=1, max_length=200_000)
    title: str = ""
    id: str = ""
    source: str = ""
    kind: SourceKind = SourceKind.NEWS
    url: str = ""
    published_at: Any = None
    entities: list[str] = Field(default_factory=list)


class WebhookResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accepted: int
    message_ids: list[str]
    queued_at: datetime


class SourceView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    kind: SourceKind
    health: SourceHealth
    seconds_since_success: float | None = None
    consecutive_failures: int = 0
    items_ingested: int = 0
    last_error: str = ""


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    ready: bool
    chunks: int
    documents: int
    store: str
    bus: str
    generator: str
    queue_depth: int
    pending: int
    dead_letters: int
    sources: list[SourceView]
    cache: dict[str, float | int]
    warnings: list[str] = Field(default_factory=list)


class FreshnessRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    half_life_hours: float
    half_weight_after: str
    tenth_weight_after: str


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detail: str
    code: str = "error"
