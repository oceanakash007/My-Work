"""Request and response shapes. Explicit, because the API is a contract."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    features: dict[str, Any]
    request_id: str | None = None
    """Supplied by the caller when it has one.

    Worth accepting rather than always generating: the assignment is a hash of this
    value, so a caller that passes its own trace id can reproduce which variant served
    a given request from the trace alone — without the gateway's logs."""


class PredictResponse(BaseModel):
    request_id: str
    served_by: str
    role: str
    score: float
    label: str = ""
    latency_ms: float
    shadows_dispatched: int = 0


class CanaryRequest(BaseModel):
    reference: str
    weight: float = Field(gt=0.0, lt=1.0)
    """Strictly between zero and one. A canary at 100% is a deployment, and a canary
    at 0% is a shadow; both have their own endpoints, and conflating them here would
    let a typo promote a version instantly."""


class ShadowRequest(BaseModel):
    reference: str


class DecisionResponse(BaseModel):
    verdict: str
    reason: str
    detail: str
    looks_taken: int = 0
    required_sample: int = 0
    p_value: float | None = None
    boundary: float | None = None
    baseline: dict[str, Any] | None = None
    candidate: dict[str, Any] | None = None


class ReplayRequest(BaseModel):
    reference: str


class ReplayResponse(BaseModel):
    reference: str
    requests: int
    matched: int
    agreement: float
    mean_absolute_difference: float
    differed: list[dict[str, Any]]
    errors: list[dict[str, Any]]
