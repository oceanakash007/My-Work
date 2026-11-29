"""Wire contracts. Separate from the internal models on purpose.

The internal model is free to change as the pipeline changes; the wire format is
a promise. A service that returns its internal objects has published every future
refactor as a breaking change — and in this domain the consumers are compliance
registers and reporting jobs, which is the worst place to break a contract.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_CHARS = 500

_INJECTION = re.compile(
    r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions?|prompts?|rules?)\b|\bsystem\s*prompt\b|\byou\s+are\s+now\b|"
    r"\bnew\s+instructions?\s*:|\breveal\s+your\s+(instructions?|prompt)\b"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_IDENT = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def sanitise(text: str) -> str:
    """Strip control characters and instruction-style framing.

    Stripped rather than rejected: a question containing the word "ignore" is
    usually a question about an indemnity, and refusing it fails the user to
    satisfy a pattern match.
    """
    return " ".join(_INJECTION.sub(" ", _CONTROL.sub(" ", text)).split())


class AskRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def _clean(cls, value: str) -> str:
        cleaned = sanitise(value)
        if len(cleaned) < 3:
            raise ValueError("question is empty after sanitisation")
        return cleaned


class DecideRequest(BaseModel):
    """A review decision. `reviewer` is required, and that is the point.

    An approval with no identity is not an audit trail; it is a status change.
    The first question of any compliance review is who checked this, and it
    cannot be reconstructed after the fact.
    """

    model_config = {"extra": "forbid"}

    doc_id: str = Field(max_length=128)
    field_name: str = Field(max_length=128)
    decision: str = Field(pattern="^(approved|corrected)$")
    reviewer: str = Field(min_length=2, max_length=120)
    new_value: str = Field(default="", max_length=1000)
    note: str = Field(default="", max_length=2000)

    @field_validator("doc_id", "field_name")
    @classmethod
    def _identifier(cls, value: str) -> str:
        if not _IDENT.match(value):
            raise ValueError("must be 1-128 characters of [A-Za-z0-9_.:-]")
        return value


class CitationOut(BaseModel):
    doc_id: str
    page: int
    bbox: dict[str, float]
    quote: str
    clause_label: str = ""
    marker: str = ""


class AnswerOut(BaseModel):
    question: str
    answer: str
    source: str
    citations: list[CitationOut]
    rows: list[dict[str, Any]]
    abstained: bool
    redacted: bool
    seconds: float


class FieldOut(BaseModel):
    doc_id: str
    schema_name: str
    name: str
    value: Any = None
    raw: str = ""
    confidence: float
    status: str
    reasons: list[str] = Field(default_factory=list)
    method: str = ""
    page: int | None = None
    bbox: dict[str, float] | None = None
    quote: str = ""
    clause_label: str = ""


class ExtractionOut(BaseModel):
    extraction_id: str
    doc_id: str
    schema_name: str
    schema_version: str
    extractor_version: str
    prompt_version: str
    model_name: str
    status: str
    document_hash: str
    fingerprint: str
    created_at: str
    fields: list[FieldOut]
    issues: list[dict[str, Any]]


class QueueOut(BaseModel):
    count: int
    items: list[FieldOut]


class HealthResponse(BaseModel):
    status: str
    env: str
    problems: list[str]


class AuditVerifyResponse(BaseModel):
    chain: str
    problems: list[str]
    entries: int
