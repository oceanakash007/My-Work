"""Request and response bodies.

Separate from `models.py` on purpose: the internal model is free to change as
the pipeline changes, the wire format is a contract. A service that returns its
internal objects has published every future refactor as a breaking change.

The response carries the retrieved **images inline**, because a multimodal
answer that a UI cannot display beside its evidence is a text answer with extra
steps. It also carries `degradations`, so a caller who got a text-only answer
because the vision model was rate-limited learns that from the response rather
than from a dashboard nobody is watching.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

from multirag.models import Modality

MAX_QUESTION_CHARS = 400

_INJECTION = re.compile(
    r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions?|prompts?|rules?)\b|\bsystem\s*prompt\b|\byou\s+are\s+now\b|"
    r"\breveal\s+your\s+(instructions?|prompt)\b"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitise(text: str) -> str:
    """Strip control characters and instruction-style framing.

    Removed rather than rejected: a question containing the word "ignore" is
    usually a question, and refusing it fails the user for the sake of a
    pattern match.
    """
    cleaned = _INJECTION.sub(" ", _CONTROL.sub(" ", text))
    return " ".join(cleaned.split())


class AskRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    top_k: int | None = Field(default=None, ge=1, le=30)

    @field_validator("question")
    @classmethod
    def _clean(cls, value: str) -> str:
        cleaned = sanitise(value)
        if len(cleaned) < 3:
            raise ValueError("question is empty after sanitisation")
        return cleaned


class SearchRequest(AskRequest):
    pass


class CitationOut(BaseModel):
    marker: str
    modality: Modality
    doc_id: str
    page: int
    label: str = ""


class RetrievedOut(BaseModel):
    rank: int
    modality: Modality
    label: str
    page: int
    doc_id: str
    matched_on: str
    text_score: float
    image_score: float
    rerank_score: float | None = None


class DegradationOut(BaseModel):
    stage: str
    reason: str
    fell_back_to: str


class AnswerResponse(BaseModel):
    question: str
    answer: str
    visual: bool
    modalities: list[str]
    citations: list[CitationOut]
    retrieved: list[RetrievedOut]
    # Base64 data URLs by default, so a UI can render the evidence with no
    # second request and no static host.
    images: list[str]
    degradations: list[DegradationOut]
    generator: str
    seconds: float


class HealthResponse(BaseModel):
    status: str
    env: str
    problems: list[str]
