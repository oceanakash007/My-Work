"""Data contracts for the agent: state, reflections, tools, trace.

Two principles shape everything here.

**Every decision is typed.** A production agent's decisions are branch
conditions in a state machine, and a branch condition parsed out of free text
is a branch condition that fails silently on the day the model phrases itself
differently. Every reflection and every grade is a structured value with a
closed set of outcomes, a confidence and a reason.

**The trace is a first-class artefact, not logging.** The reasoning trace is
what an operator replays when an answer is wrong. It is captured in the same
objects the agent runs on, is returned separately from the user-facing answer,
and is never mixed into it.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator


def stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"


class RoundTrips(BaseModel):
    """Serialises to JSON that can be read back.

    ``model_dump`` emits ``@computed_field`` values and ``extra="forbid"``
    rejects them on the way in, at any depth. Dropping computed keys at
    validation time rather than at dump time fixes it for nested models too --
    a save-then-load path is the only thing that exposes the difference.
    """

    @model_validator(mode="before")
    @classmethod
    def _drop_computed(cls, data: Any) -> Any:
        computed = cls.model_computed_fields
        if computed and isinstance(data, dict):
            return {k: v for k, v in data.items() if k not in computed}
        return data

    def dump(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Frozen(RoundTrips):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Mutable(RoundTrips):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- #
# corpus
# --------------------------------------------------------------------------- #


class Chunk(Frozen):
    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    doc_title: str = ""
    heading: str = ""
    text: str = Field(min_length=1)
    ordinal: int = Field(default=0, ge=0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def locator(self) -> str:
        return f"{self.doc_id} § {self.heading}" if self.heading else self.doc_id

    @staticmethod
    def make(doc_id: str, doc_title: str, heading: str, text: str, ordinal: int) -> Chunk:
        return Chunk(
            chunk_id=stable_id("c", doc_id, str(ordinal)),
            doc_id=doc_id,
            doc_title=doc_title,
            heading=heading,
            text=text,
            ordinal=ordinal,
        )


class Passage(Mutable):
    """A retrieved chunk, with everything the graph later decides about it."""

    chunk: Chunk
    score: float = 0.0
    source: Literal["corpus", "web"] = "corpus"
    url: str = ""
    # Filled in by the ISREL reflection step.
    relevant: bool | None = None
    relevance_score: float = 0.0
    relevance_reason: str = ""

    @computed_field  # type: ignore[prop-decorator]
    @property
    def locator(self) -> str:
        return self.chunk.locator if self.source == "corpus" else (self.url or "web")

    @computed_field  # type: ignore[prop-decorator]
    @property
    def external(self) -> bool:
        return self.source == "web"


# --------------------------------------------------------------------------- #
# reflections (Self-RAG style)
# --------------------------------------------------------------------------- #


class RetrievalNeed(StrEnum):
    """ISRET: does this query need the corpus at all?"""

    NEEDED = "needed"
    NOT_NEEDED = "not_needed"
    UNCERTAIN = "uncertain"


class SupportLevel(StrEnum):
    """ISSUP: how well the retrieved context supports the answer."""

    FULLY = "fully_supported"
    PARTIALLY = "partially_supported"
    NOT = "not_supported"


class Usefulness(StrEnum):
    """ISUSE: does the answer actually answer the question?"""

    USEFUL = "useful"
    PARTIAL = "partial"
    NOT_USEFUL = "not_useful"


class RetrievalQuality(StrEnum):
    """CRAG: the quality of the retrieved set as a whole."""

    CORRECT = "correct"
    AMBIGUOUS = "ambiguous"
    INCORRECT = "incorrect"


class Reflection(Frozen):
    """One typed judgement, with the reason that produced it.

    ``confidence`` is not decoration: the uncertain band of the retrieval
    necessity check is what routes a borderline query to retrieval rather than
    to a confident guess.
    """

    kind: Literal["isret", "isrel", "issup", "isuse", "crag"]
    verdict: str
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""
    judge: str = ""
    target: str = ""  # chunk locator, for per-passage judgements


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #


class ToolCall(Mutable):
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    result: str = ""
    error: str = ""
    seconds: float = 0.0
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def summary(self) -> str:
        head = f"{self.tool}({', '.join(f'{k}={v!r}' for k, v in self.arguments.items())})"
        return f"{head} -> {'ok' if self.ok else 'ERROR'}: {(self.result or self.error)[:160]}"


# --------------------------------------------------------------------------- #
# the state machine
# --------------------------------------------------------------------------- #


class State(StrEnum):
    PLAN = "plan"
    RETRIEVE = "retrieve"
    GRADE = "grade"
    REWRITE = "rewrite"
    FALLBACK = "fallback"
    TOOL = "tool"
    GENERATE = "generate"
    CRITIQUE = "critique"
    REFINE = "refine"
    FINISH = "finish"


TERMINAL = State.FINISH


class StopReason(StrEnum):
    ANSWERED = "answered"
    ABSTAINED = "abstained"
    MAX_RETRIEVALS = "max_retrievals"
    MAX_TOOL_CALLS = "max_tool_calls"
    MAX_STEPS = "max_steps"
    TIME_BUDGET = "time_budget"
    COST_BUDGET = "cost_budget"
    TOKEN_BUDGET = "token_budget"
    BLOCKED = "blocked"
    ERROR = "error"

    @property
    def is_limit(self) -> bool:
        return self in {
            StopReason.MAX_RETRIEVALS,
            StopReason.MAX_TOOL_CALLS,
            StopReason.MAX_STEPS,
            StopReason.TIME_BUDGET,
            StopReason.COST_BUDGET,
            StopReason.TOKEN_BUDGET,
        }


class Step(Mutable):
    """One transition, with everything that happened inside it."""

    index: int
    state: State
    next_state: State
    note: str = ""
    reflections: list[Reflection] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    passages: list[str] = Field(default_factory=list)  # locators, for the trace
    query: str = ""
    seconds: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0


class Usage(Mutable):
    tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    retrievals: int = 0
    steps: int = 0
    seconds: float = 0.0


class Claim(Frozen):
    text: str
    locators: list[str] = Field(default_factory=list)
    external: bool = False


class Answer(Mutable):
    """What the user sees. The trace is deliberately not part of it."""

    question: str
    answer: str = ""
    claims: list[Claim] = Field(default_factory=list)
    abstained: bool = False
    used_retrieval: bool = False
    used_web: bool = False
    stop_reason: StopReason = StopReason.ANSWERED
    degraded: bool = False
    degraded_reason: str = ""
    usage: Usage = Usage()
    model: str = ""
    latency_ms: float = 0.0
    answered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cited_documents(self) -> list[str]:
        return sorted({loc.split(" § ")[0] for c in self.claims for loc in c.locators})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hit_a_limit(self) -> bool:
        return self.stop_reason.is_limit


class Trace(Mutable):
    """The reasoning trace: logged, replayable, never shown by default."""

    trace_id: str
    question: str
    steps: list[Step] = Field(default_factory=list)
    scratchpad: list[str] = Field(default_factory=list)
    usage: Usage = Usage()
    stop_reason: StopReason = StopReason.ANSWERED
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @computed_field  # type: ignore[prop-decorator]
    @property
    def path(self) -> list[str]:
        return [s.state.value for s in self.steps] + [TERMINAL.value]

    def reflections(self, kind: str) -> list[Reflection]:
        return [r for s in self.steps for r in s.reflections if r.kind == kind]

    def tool_calls(self) -> list[ToolCall]:
        return [c for s in self.steps for c in s.tool_calls]

    def render(self) -> str:
        """The human-readable replay. What an operator reads first."""
        lines = [f"trace {self.trace_id}  question: {self.question!r}", ""]
        for step in self.steps:
            lines.append(
                f"[{step.index:02d}] {step.state.value:<9} → {step.next_state.value:<9} "
                f"{step.seconds * 1000:7.1f}ms  {step.note}"
            )
            if step.query:
                lines.append(f"       query: {step.query!r}")
            for reflection in step.reflections:
                target = f" on {reflection.target}" if reflection.target else ""
                lines.append(
                    f"       {reflection.kind.upper():<5}{target}: {reflection.verdict} "
                    f"({reflection.confidence:.2f}) — {reflection.reason}"
                )
            for call in step.tool_calls:
                lines.append(f"       tool  {call.summary}")
            for locator in step.passages:
                lines.append(f"       kept  {locator}")
        lines += [
            "",
            f"stop: {self.stop_reason.value}  steps={self.usage.steps} "
            f"retrievals={self.usage.retrievals} tools={self.usage.tool_calls} "
            f"tokens={self.usage.tokens} cost=${self.usage.cost_usd:.4f} "
            f"{self.usage.seconds * 1000:.0f}ms",
        ]
        return "\n".join(lines)
