"""Request and response shapes. Explicit, because the API is a contract.

The response models are where the honeypot answers do *not* appear. That is enforced by the
shape rather than by remembering: `QueuedItem` has no field for it, so a future endpoint that
returns the item cannot leak the answer by accident.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class QueuedItem(BaseModel):
    """An item as an annotator sees it. No honeypot field, deliberately."""

    item_id: str
    text: str
    labels: list[str]


class SubmitRequest(BaseModel):
    item_id: str
    label: str
    guideline: str
    seconds: float = Field(default=0.0, ge=0.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    note: str = ""
    annotator: str | None = None
    """Only honoured for a caller with the `annotate:onbehalf` scope.

    An annotation's author is otherwise the authenticated subject. A tool that lets any caller
    name the annotator lets one annotator submit under a colleague's name, which breaks every
    measurement in this repository at once -- agreement, leave-one-out scoring and the honeypot
    record all assume the author is who the row says."""


class SubmitResponse(BaseModel):
    item_id: str
    annotator: str
    label: str
    guideline: str
    accepted: bool = True


class BatchRequest(BaseModel):
    task: str
    guideline: str | None = None
    exclude: list[str] = Field(default_factory=list)
    """A what-if: drop these annotators before computing anything. Recorded on the report."""


class BatchResponse(BaseModel):
    verdict: str
    reason: str
    detail: str
    task: str
    guideline: str
    items: int
    annotations: int
    resolved: int
    unresolved: int
    coverage: float
    agreement: dict[str, Any] = Field(default_factory=dict)
    interval: list[float] | None = None
    raw_agreement: float = 0.0
    suspended: list[str] = Field(default_factory=list)
    excluded_by_hand: list[str] = Field(default_factory=list)
    scores: list[dict[str, Any]] = Field(default_factory=list)
