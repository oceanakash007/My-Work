"""Request and response bodies.

The trace is the design decision visible in this file. `POST /ask` returns the
answer; the trace is returned **only** when the caller asks for it and is
allowed to, and is otherwise reachable by id from `GET /trace/{id}`. Two
reasons, both operational rather than aesthetic:

* a trace contains the raw text of every passage the retriever touched,
  including ones the agent then judged irrelevant. That is a wider disclosure
  than the answer, and it should not ride along by default;
* an answer body that changes shape depending on how the agent happened to
  reach it is an answer body no client can parse. `answer` is the same object
  whether the run took four steps or twenty.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agentrag.models import Answer, Trace


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    # Per-request budget overrides, clamped to the configured ceiling by the
    # route: a client may ask for *less* work, never for more. A budget a
    # caller can raise is not a budget.
    max_steps: int | None = Field(default=None, ge=1, le=500)
    max_retrievals: int | None = Field(default=None, ge=1, le=20)
    max_seconds: float | None = Field(default=None, gt=0, le=600)
    include_trace: bool = False


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: Answer
    trace_id: str
    trace: Trace | None = None


class TraceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace: Trace
    rendered: str


class ToolInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    arguments: dict[str, str]
    required: list[str]
    external: bool


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    ready: bool
    chunks: int
    documents: int
    tools: list[str]
    reflector: str
    generator: str
    warnings: list[str] = Field(default_factory=list)
    budget: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detail: str
    code: str = "error"
