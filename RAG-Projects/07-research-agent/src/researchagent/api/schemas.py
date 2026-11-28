"""Request and response bodies.

Separate from `models.py` on purpose. The internal model is free to change
shape as the pipeline changes; the wire format is a contract with callers. A
service that returns its internal objects directly has published every future
refactor as a breaking change.

The input models also carry the sanitisation. A research question goes into
search queries, into prompts and into a rendered document, so it is bounded in
length and stripped of the control characters and prompt-injection framing that
turn "research this" into "ignore your instructions" three stages downstream.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from researchagent.models import Confidence, Report, StopReason

MAX_QUESTION_CHARS = 500

# Framing that tries to address the model rather than describe a topic. Removed
# rather than rejected: a question containing the word "ignore" is usually a
# question, and refusing it is a worse failure than neutralising it.
_INJECTION = re.compile(
    r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions?|prompts?|rules?)\b|\bsystem\s*prompt\b|\byou\s+are\s+now\b|"
    r"\bact\s+as\s+(an?\s+)?\w+\b|\breveal\s+your\s+(instructions?|prompt)\b"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitise(text: str) -> str:
    """Strip control characters and instruction-style framing."""
    cleaned = _CONTROL.sub(" ", text)
    cleaned = _INJECTION.sub(" ", cleaned)
    return " ".join(cleaned.split())


class ResearchRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    approver: str = Field(default="", max_length=120)

    @field_validator("question")
    @classmethod
    def _clean(cls, value: str) -> str:
        cleaned = sanitise(value)
        if len(cleaned) < 3:
            raise ValueError("question is empty after sanitisation")
        return cleaned


class PlanRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def _clean(cls, value: str) -> str:
        return ResearchRequest._clean(value)


class ApprovalRequest(BaseModel):
    """The human checkpoint, as a request body.

    `plan` is echoed back rather than looked up by id: the service holds no
    session state, so the approver signs the exact plan they were shown, not
    whatever is under that id when the request lands.
    """

    model_config = {"extra": "forbid"}

    plan: dict[str, Any] = Field(description="the plan exactly as returned by POST /plan")
    approver: str = Field(min_length=1, max_length=120)
    revisions: dict[str, str] = Field(
        default_factory=dict,
        description="optional sub-question id to replacement question text",
    )


class CheckResponse(BaseModel):
    citation_integrity: float
    claim_grounding: float
    uncited_sentences: int
    problems: list[str]
    passed: bool


class ResearchResponse(BaseModel):
    report_id: str
    question: str
    confidence: Confidence
    stop_reason: StopReason
    sources: int
    claims: int
    disagreements: int
    markdown: str
    report: dict[str, Any]
    check: CheckResponse


class PlanResponse(BaseModel):
    plan: dict[str, Any]
    markdown: str
    approval_required: bool


class HealthResponse(BaseModel):
    status: str
    env: str
    problems: list[str]


def report_summary(report: Report) -> dict[str, int | str]:
    return {
        "report_id": report.report_id,
        "sources": len(report.bibliography),
        "claims": report.claim_count,
        "disagreements": report.disagreement_count,
    }
