"""Wire contracts.

Separate from the graph's state on purpose: the state is free to change as the
graph changes, the wire format is a promise. A service that returns its
internal objects has published every future refactor as a breaking change.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

MAX_QUESTION_CHARS = 500

_INJECTION = re.compile(
    r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|earlier)\s+"
    r"(instructions?|prompts?|rules?)\b|\bsystem\s*prompt\b|\byou\s+are\s+now\b|"
    r"\bnew\s+instructions?\s*:|\breveal\s+your\s+(instructions?|prompt)\b"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_THREAD_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def sanitise(text: str) -> str:
    """Strip control characters and instruction-style framing.

    Removed rather than rejected: a question containing the word "ignore" is
    usually a question, and refusing it fails the user for the sake of a
    pattern match.
    """
    return " ".join(_INJECTION.sub(" ", _CONTROL.sub(" ", text)).split())


class AskRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    thread_id: str | None = Field(default=None, max_length=128)

    @field_validator("question")
    @classmethod
    def _clean(cls, value: str) -> str:
        cleaned = sanitise(value)
        if len(cleaned) < 3:
            raise ValueError("question is empty after sanitisation")
        return cleaned

    @field_validator("thread_id")
    @classmethod
    def _thread(cls, value: str | None) -> str | None:
        """A thread id selects whose conversation to resume.

        It is therefore a capability, not a label: anything that reaches the
        checkpointer's key space has to be constrained, or a crafted id becomes
        a way to read another conversation's history through a SQL-shaped or
        path-shaped value.
        """
        if value is None:
            return None
        if not _THREAD_ID.match(value):
            raise ValueError("thread_id must be 1-128 characters of [A-Za-z0-9_.:-]")
        return value


class TurnOut(BaseModel):
    question: str
    answer: str
    citations: list[str]
    groundedness: float
    relevant_fraction: float
    rewrites: int
    generations: int
    used_web: bool
    tools_used: list[str]
    trail: list[str]
    outcome: str
    thread_id: str
    seconds: float


class HistoryOut(BaseModel):
    thread_id: str
    messages: list[dict[str, str]]


class HealthResponse(BaseModel):
    status: str
    env: str
    problems: list[str]


class PruneResponse(BaseModel):
    threads_examined: int
    threads_deleted: int
    rows_deleted: int
    bytes_before: int
    bytes_after: int
    dry_run: bool
