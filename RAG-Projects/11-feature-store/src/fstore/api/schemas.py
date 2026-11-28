"""Request and response shapes. Explicit, because the API is a contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class FeatureRequest(BaseModel):
    entity: str
    keys: list[str] = Field(min_length=1)
    features: list[str] = Field(min_length=1)
    as_of: datetime | None = None
    """Left unset in production. Present because replaying a past decision is a
    real need, and because a test that cannot fix the clock cannot assert on
    freshness."""


class ServedValueOut(BaseModel):
    value: Any = None
    freshness: str
    age_seconds: float | None = None
    event_time: datetime | None = None
    created_time: datetime | None = None


class FeatureVectorOut(BaseModel):
    entity_key: str
    as_of: datetime
    values: dict[str, ServedValueOut]
    stale: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    degraded: bool = False
    degraded_reason: str = ""
    source: str = "online"


class FeatureResponse(BaseModel):
    entity: str
    vectors: list[FeatureVectorOut]


class SkewResponse(BaseModel):
    view: str
    checked: int
    mismatches: list[dict[str, Any]]
    missing_online: list[dict[str, Any]]
    rate: float
    ok: bool
