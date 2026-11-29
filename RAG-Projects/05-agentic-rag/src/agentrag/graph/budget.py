"""The budget: the part of the system that makes termination a guarantee.

An agent graph with cycles (REWRITE → RETRIEVE, REFINE → GENERATE) does not
terminate because of its transition table. It terminates because every cycle
passes through a counter that only increases and is checked before the
transition is taken. This module is that counter.

Five independent limits, because they bind in different failure modes:

* **retrievals** — the CRAG correction loop's budget. A grader that is wrong
  in a systematic way (always AMBIGUOUS) burns this and only this.
* **tool calls** — a multi-step task's budget, separate from retrievals so a
  chain of tool calls cannot be starved by a noisy grader.
* **steps** — the catch-all. Any cycle at all, including ones added later by
  someone who forgot to add a counter.
* **wall clock** — the user's budget. The others can all be within limits
  while a slow provider takes a minute.
* **tokens and cost** — the operator's budget. A request that is cheap in
  steps can be expensive in context, because context grows with every
  retrieval that gets appended rather than replaced.

Every check is `remaining() -> StopReason | None`, called by the graph before
each transition. Nothing in the graph may skip it, and the test suite asserts
termination against deliberately adversarial components (a grader that never
says CORRECT, a critic that never accepts) rather than against the happy path.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from agentrag.models import StopReason, Usage
from agentrag.settings import BudgetSettings, LLMSettings


@dataclass
class Budget:
    settings: BudgetSettings
    llm: LLMSettings = field(default_factory=LLMSettings)
    usage: Usage = field(default_factory=Usage)
    started: float = field(default_factory=time.perf_counter)
    refinements: int = 0
    # Injected so tests can drive the clock without sleeping. A time limit that
    # can only be tested by waiting is a time limit that is not tested.
    clock: object = None

    def now(self) -> float:
        clock = self.clock
        return clock() if callable(clock) else time.perf_counter()

    def __post_init__(self) -> None:
        self.started = self.now()

    # -- accounting ---------------------------------------------------------- #

    def charge_tokens(self, input_tokens: int, output_tokens: int) -> float:
        cost = (input_tokens * self.llm.input_usd_per_mtok + output_tokens * self.llm.output_usd_per_mtok) / 1_000_000
        self.usage.tokens += input_tokens + output_tokens
        self.usage.cost_usd = round(self.usage.cost_usd + cost, 8)
        return cost

    def count_step(self) -> None:
        self.usage.steps += 1

    def count_retrieval(self) -> None:
        self.usage.retrievals += 1

    def count_tool_call(self) -> None:
        self.usage.tool_calls += 1

    def count_refinement(self) -> None:
        self.refinements += 1

    @property
    def elapsed(self) -> float:
        return self.now() - self.started

    def snapshot(self) -> Usage:
        usage = self.usage.model_copy(deep=True)
        usage.seconds = round(self.elapsed, 4)
        return usage

    # -- the guards ---------------------------------------------------------- #

    def remaining(self) -> StopReason | None:
        """The reason to stop now, or None. Checked before every transition."""
        s = self.settings
        if self.usage.steps >= s.max_steps:
            return StopReason.MAX_STEPS
        if self.elapsed >= s.max_seconds:
            return StopReason.TIME_BUDGET
        if self.usage.tokens >= s.max_tokens:
            return StopReason.TOKEN_BUDGET
        if self.usage.cost_usd >= s.max_cost_usd:
            return StopReason.COST_BUDGET
        return None

    def may_retrieve(self) -> StopReason | None:
        if self.usage.retrievals >= self.settings.max_retrievals:
            return StopReason.MAX_RETRIEVALS
        return self.remaining()

    def may_call_tool(self) -> StopReason | None:
        if self.usage.tool_calls >= self.settings.max_tool_calls:
            return StopReason.MAX_TOOL_CALLS
        return self.remaining()

    def may_refine(self) -> bool:
        return self.refinements < self.settings.max_refinements and self.remaining() is None

    def describe(self) -> str:
        s = self.settings
        return (
            f"steps {self.usage.steps}/{s.max_steps} retrievals {self.usage.retrievals}/{s.max_retrievals} "
            f"tools {self.usage.tool_calls}/{s.max_tool_calls} refinements {self.refinements}/{s.max_refinements} "
            f"tokens {self.usage.tokens}/{s.max_tokens} cost ${self.usage.cost_usd:.4f}/${s.max_cost_usd} "
            f"{self.elapsed:.2f}s/{s.max_seconds}s"
        )
