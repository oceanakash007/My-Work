"""The agent as an explicit state machine.

    PLAN → RETRIEVE → GRADE → (REWRITE | FALLBACK | GENERATE)
                                  ↓         ↓
                              RETRIEVE   GENERATE → CRITIQUE → (REFINE | FINISH)
                                                                  ↓
                                                              GENERATE

Why a machine rather than a ReAct loop
--------------------------------------
A ReAct loop is a `while` loop around a model that decides what to do next.
Its control flow is whatever the model emits, which means: it cannot be
enumerated, its transitions cannot be tested in isolation, an operator cannot
be told what the agent is allowed to do, and it terminates only because
someone put a step counter around it.

Here the transitions are a closed set, written down in `TRANSITIONS` and
asserted by a test. Each state is a method with one job. That buys four
things a loop does not have:

* **Termination is provable.** Every cycle (REWRITE→RETRIEVE,
  REFINE→GENERATE) passes a counter that strictly increases and is checked
  before the transition is taken. See `Budget` and `test_termination.py`,
  which proves it against adversarial components rather than typical ones.
* **Every decision is auditable.** Each transition records why it was taken.
* **A tool cannot be invented.** The agent selects from the registry.
* **The graph can be reasoned about by a person** who has to fix it at 3am.

What the model still decides
----------------------------
Everything that requires judgement, and nothing that requires control: whether
retrieval is needed, whether each passage is relevant, whether the set is good
enough, whether the answer is supported and useful, how to rewrite a weak
query, and what the answer says. The machine decides only what follows from
those judgements — which is exactly the split that makes the behaviour both
adaptive and boundable.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

from agentrag.correct.rewrite import QueryRewriter
from agentrag.generate import Generator
from agentrag.graph.budget import Budget
from agentrag.logging_setup import get_logger
from agentrag.models import (
    Answer,
    Chunk,
    Claim,
    Passage,
    Reflection,
    RetrievalNeed,
    RetrievalQuality,
    State,
    Step,
    StopReason,
    SupportLevel,
    Trace,
    Usefulness,
)
from agentrag.reflect.reflectors import Reflector
from agentrag.retrieval.index import HybridIndex
from agentrag.settings import Settings
from agentrag.telemetry import (
    AGENT_STEPS,
    LIMIT_HITS,
    REFLECTIONS,
    RETRIEVAL_ATTEMPTS,
    REWRITES,
    stage_span,
)
from agentrag.tools.base import ToolRegistry

log = get_logger(__name__)

# The complete transition table. A transition not listed here cannot happen;
# `test_graph.py` asserts that the implementation takes no other edge, which is
# what stops the graph from growing an undocumented path over time.
TRANSITIONS: dict[State, frozenset[State]] = {
    State.PLAN: frozenset({State.RETRIEVE, State.GENERATE, State.TOOL, State.FINISH}),
    State.RETRIEVE: frozenset({State.GRADE, State.FINISH}),
    State.GRADE: frozenset({State.GENERATE, State.REWRITE, State.FALLBACK, State.TOOL, State.FINISH}),
    State.REWRITE: frozenset({State.RETRIEVE, State.GENERATE, State.FINISH}),
    State.FALLBACK: frozenset({State.GRADE, State.TOOL, State.GENERATE, State.FINISH}),
    State.TOOL: frozenset({State.GENERATE, State.TOOL, State.RETRIEVE, State.FINISH}),
    State.GENERATE: frozenset({State.CRITIQUE, State.FINISH}),
    State.CRITIQUE: frozenset({State.REFINE, State.FINISH}),
    State.REFINE: frozenset({State.GENERATE, State.RETRIEVE, State.FINISH}),
    State.FINISH: frozenset(),
}


def _estimate_tokens(question: str, passages: list[Passage], tool_results: list[str], answer: str) -> tuple[int, int]:
    """A characters/4 estimate of input and output tokens.

    Deliberately an estimate, and deliberately documented as one. The exact
    count comes from the provider's response and is charged instead when a
    model is configured; this keeps the cost budget meaningful on the offline
    path, where there is no provider to ask. It errs high (4 chars/token is
    optimistic for English prose) so the budget binds early rather than late.
    """
    context = sum(len(p.chunk.text) for p in passages) + sum(len(t) for t in tool_results) + len(question)
    return context // 4, len(answer) // 4


# "Total revenue for Q3 FY2025 was 4,830,000 dollars" -- a period label and the
# figure that belongs to it, in one sentence. Matching the pair is what makes
# the extraction a reading rather than a guess.
_PERIOD_FIGURE = re.compile(
    r"(?P<period>Q[1-4]\s+FY\d{2,4}|FY\d{2,4}|Q[1-4])[^.\n]{0,60}?\bwas\s+(?P<figure>\d[\d,]*(?:\.\d+)?)",
    re.I,
)


def _labelled_figures(passages: list[Passage]) -> dict[str, float]:
    """Period-labelled figures from the relevant passages.

    Only the *total* for a period is taken, and only where the sentence names
    both the period and the figure. Regional breakdowns ("EMEA contributed
    1,940,000") are deliberately not matched: they are figures for a period
    too, and mixing them with totals is how a growth rate ends up comparing a
    region against a company.
    """
    series: dict[str, float] = {}
    for passage in passages:
        if not passage.relevant:
            continue
        text = passage.chunk.text
        for match in _PERIOD_FIGURE.finditer(text):
            sentence_start = text.rfind(".", 0, match.start()) + 1
            sentence = text[sentence_start : match.end()].lower()
            if "total" not in sentence:
                continue
            period = re.sub(r"\s+", " ", match.group("period").upper())
            series.setdefault(period, float(match.group("figure").replace(",", "")))
    return series


# "EMEA contributed 1,940,000 dollars, up from 1,610,000 in the prior quarter."
# The words "up from" are what make this a *labelled* pair rather than a
# positional one: the sentence itself says which figure is the earlier.
_ENTITY_CHANGE = re.compile(
    r"\b(?P<entity>[A-Z][A-Za-z]{1,19}(?: [A-Z][A-Za-z]{1,19})?)\s+contributed\s+"
    r"(?P<latest>\d[\d,]*(?:\.\d+)?)[^.\n]{0,40}?\b(?:up|down)\s+from\s+(?P<previous>\d[\d,]*(?:\.\d+)?)"
)


def _entity_change(question: str, passages: list[Passage]) -> tuple[float, float] | None:
    """A (previous, latest) pair for an entity the question actually names.

    Scoped to the named entity on purpose. Without the scope, "what was the
    growth in EMEA revenue between Q2 and Q3" falls through to the company
    totals and answers a question nobody asked, with a number that looks
    plausible -- 9.52% instead of 20.50%.
    """
    lowered = question.lower()
    for passage in passages:
        if not passage.relevant:
            continue
        for match in _ENTITY_CHANGE.finditer(passage.chunk.text):
            entity = match.group("entity")
            if entity.lower() not in lowered:
                continue
            previous = float(match.group("previous").replace(",", ""))
            latest = float(match.group("latest").replace(",", ""))
            if previous:
                return previous, latest
    return None


def _tool_passages(tool_results: list[str]) -> list[Passage]:
    """Tool output as passages, so reflection can treat it as evidence."""
    return [
        Passage(
            chunk=Chunk.make(f"tool:{i + 1}", "tool output", "", result, i),
            score=1.0,
            relevant=True,
            relevance_score=1.0,
            relevance_reason="tool output is evidence by construction",
        )
        for i, result in enumerate(tool_results)
    ]


@dataclass
class Plan:
    """What PLAN decided: whether to retrieve, and which tools the task needs.

    Tool selection is deliberately made once, up front, from the question's
    shape, rather than re-decided at every step. An agent that re-picks its
    tools each turn is an agent that can oscillate between two tools forever
    within its step budget, doing nothing.
    """

    needs_retrieval: bool
    tools: list[tuple[str, dict[str, object]]] = field(default_factory=list)
    reason: str = ""


@dataclass
class AgentRun:
    """One request's mutable state. Nothing here is shared between requests."""

    question: str
    query: str
    trace: Trace
    budget: Budget
    passages: list[Passage] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    tried_queries: list[str] = field(default_factory=list)
    used_web: bool = False
    used_retrieval: bool = False
    answer_text: str = ""
    claims: list[Claim] = field(default_factory=list)
    stop_reason: StopReason = StopReason.ANSWERED
    degraded_reason: str = ""
    plan: Plan | None = None
    pending_tools: list[tuple[str, dict[str, object]]] = field(default_factory=list)


class AgentGraph:
    """The machine. One instance is reusable across requests and stateless."""

    def __init__(
        self,
        settings: Settings,
        index: HybridIndex,
        reflector: Reflector,
        generator: Generator,
        tools: ToolRegistry,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        self._s = settings
        self._index = index
        self._reflect = reflector
        # Named `_generator`, not `_generate`: the state handlers are looked up
        # as `_<state>`, so an attribute called `_generate` would shadow the
        # GENERATE handler and the graph would try to call the Generator.
        self._generator = generator
        self._tools = tools
        self._rewriter = rewriter or QueryRewriter()

    # -- entry point ---------------------------------------------------------- #

    def run(self, question: str, budget: Budget | None = None) -> tuple[Answer, Trace]:
        started = time.perf_counter()
        run = AgentRun(
            question=question,
            query=question,
            trace=Trace(trace_id=uuid.uuid4().hex[:12], question=question),
            budget=budget or Budget(self._s.budget, self._s.llm),
        )
        state = State.PLAN

        while state is not State.FINISH:
            limit = run.budget.remaining()
            if limit is not None:
                # Graceful stop: record why, then answer with whatever we have.
                LIMIT_HITS.labels(limit=limit.value).inc()
                run.stop_reason = limit
                self._record(run, state, State.FINISH, note=f"budget exhausted: {limit.value}; {run.budget.describe()}")
                state = State.FINISH
                break

            run.budget.count_step()
            handler = getattr(self, f"_{state.value}")
            with stage_span(state.value):
                next_state = handler(run)

            if next_state not in TRANSITIONS[state]:  # pragma: no cover - guarded by a test
                raise AssertionError(f"illegal transition {state.value} -> {next_state.value}")
            AGENT_STEPS.labels(state=state.value).inc()
            state = next_state

        if run.stop_reason.is_limit and not run.answer_text:
            # The limit was hit before anything was generated. Say that plainly
            # rather than returning an empty answer with a 200.
            run.answer_text, run.claims = self._generator.generate(run.question, run.passages, run.tool_results)
            run.degraded_reason = f"stopped early: {run.stop_reason.value}"

        usage = run.budget.snapshot()
        run.trace.usage = usage
        run.trace.stop_reason = run.stop_reason
        answer = Answer(
            question=question,
            answer=run.answer_text,
            claims=run.claims,
            abstained=not run.claims,
            used_retrieval=run.used_retrieval,
            used_web=run.used_web,
            stop_reason=run.stop_reason,
            degraded=bool(run.degraded_reason),
            degraded_reason=run.degraded_reason,
            usage=usage,
            model=self._generator.name,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        log.info(
            "agent_finished",
            trace_id=run.trace.trace_id,
            stop=run.stop_reason.value,
            steps=usage.steps,
            retrievals=usage.retrievals,
            tools=usage.tool_calls,
            used_web=run.used_web,
            abstained=answer.abstained,
        )
        return answer, run.trace

    # -- bookkeeping ---------------------------------------------------------- #

    def _record(
        self,
        run: AgentRun,
        state: State,
        next_state: State,
        note: str = "",
        reflections: list[Reflection] | None = None,
        tool_calls: list[object] | None = None,
        passages: list[str] | None = None,
        query: str = "",
        seconds: float = 0.0,
    ) -> State:
        step = Step(
            index=len(run.trace.steps),
            state=state,
            next_state=next_state,
            note=note,
            reflections=reflections or [],
            tool_calls=list(tool_calls or []),  # type: ignore[arg-type]
            passages=passages or [],
            query=query,
            seconds=round(seconds, 5),
        )
        run.trace.steps.append(step)
        for reflection in step.reflections:
            REFLECTIONS.labels(kind=reflection.kind, verdict=reflection.verdict).inc()
        return next_state

    # -- states --------------------------------------------------------------- #

    def _plan(self, run: AgentRun) -> State:
        """Decide whether to retrieve, and which tools this task needs."""
        started = time.perf_counter()
        isret = self._reflect.needs_retrieval(run.question)
        verdict = RetrievalNeed(isret.verdict)
        # UNCERTAIN retrieves. Retrieving needlessly costs a little latency;
        # answering a corpus question from parametric memory is a different
        # and much worse kind of error.
        needs = verdict is not RetrievalNeed.NOT_NEEDED
        tools = self._select_tools(run.question)
        run.plan = Plan(needs_retrieval=needs, tools=tools, reason=isret.reason)
        run.pending_tools = list(tools)

        if needs:
            note, nxt = f"retrieval {verdict.value}; {len(tools)} tool(s) queued", State.RETRIEVE
        elif tools:
            note, nxt = f"no retrieval needed; {len(tools)} tool(s) queued", State.TOOL
        else:
            note, nxt = "no retrieval needed and no tool applies; answering directly", State.GENERATE
        return self._record(run, State.PLAN, nxt, note=note, reflections=[isret], seconds=time.perf_counter() - started)

    def _select_tools(self, question: str) -> list[tuple[str, dict[str, object]]]:
        """Which non-retrieval tools this question needs, from its shape.

        Deliberately conservative and deliberately explicit. The alternative --
        letting the model emit a tool call in free text -- is how an agent ends
        up calling a tool that does not exist, with arguments that do not
        parse, and spending its budget discovering that.
        """
        selected: list[tuple[str, dict[str, object]]] = []
        lowered = question.lower()

        # Three ways a question can be arithmetic, and all three were needed:
        # an intent *word*, a symbolic *expression*, or a *spelled-out*
        # operator. The word list alone missed "what is 17 * 23?", which the
        # agent then answered "I don't know" -- correctly declining to retrieve
        # and then failing to use the tool that could answer it. Adding the
        # symbolic expression left "what is 4830000 minus 4410000?", which
        # retrieved the report containing both figures and quoted it.
        arithmetic = (
            re.search(
                r"\b(calculate|compute|growth|grew|increase[d]?|decrease[d]?|qoq|yoy|percentage|per cent|percent|average|difference|ratio|total of)\b",
                lowered,
            )
            or re.search(r"\d+\s*[-+*/^%]\s*\d+", question)
            or re.search(r"\d[\d,.]*\s+(?:minus|plus|times|divided by|multiplied by)\s+\d", lowered)
        )
        if arithmetic and "calculator" in self._tools:
            # The expression is filled in later, once retrieval has produced
            # the figures. Queuing it here records the intent in the trace.
            selected.append(("calculator", {}))

        tabular = re.search(
            r"\b(how many|count|head ?count|employees?|staff|per (?:region|month|quarter)|top \d+|list all|database|table|rows?)\b",
            lowered,
        )
        if tabular and "sql" in self._tools:
            selected.append(("sql", {}))
        return selected

    def _retrieve(self, run: AgentRun) -> State:
        started = time.perf_counter()
        limit = run.budget.may_retrieve()
        if limit is not None:
            LIMIT_HITS.labels(limit=limit.value).inc()
            run.stop_reason = limit
            return self._record(run, State.RETRIEVE, State.FINISH, note=f"retrieval budget exhausted ({limit.value})")

        run.budget.count_retrieval()
        RETRIEVAL_ATTEMPTS.inc()
        run.tried_queries.append(run.query)
        found = self._index.search(run.query, self._s.retrieval.top_k)
        run.used_retrieval = True
        # Accumulate across attempts rather than replace: a rewrite that finds
        # something new should not lose what the first attempt found. Dedup by
        # chunk id, keeping the better score.
        by_id = {p.chunk.chunk_id: p for p in run.passages}
        for passage in found:
            existing = by_id.get(passage.chunk.chunk_id)
            if existing is None or passage.score > existing.score:
                by_id[passage.chunk.chunk_id] = passage
        run.passages = sorted(by_id.values(), key=lambda p: -p.score)[: self._s.retrieval.candidates]

        return self._record(
            run,
            State.RETRIEVE,
            State.GRADE,
            note=f"attempt {run.budget.usage.retrievals}: {len(found)} passage(s), {len(run.passages)} total",
            query=run.query,
            passages=[p.locator for p in found],
            seconds=time.perf_counter() - started,
        )

    def _grade(self, run: AgentRun) -> State:
        """ISREL per passage, then the CRAG grade over the set."""
        started = time.perf_counter()
        reflections: list[Reflection] = []
        for passage in run.passages:
            if passage.relevant is not None:
                continue  # graded on an earlier attempt; do not pay twice
            judgement = self._reflect.grade_passage(run.question, passage)
            passage.relevant = judgement.verdict == "relevant"
            passage.relevance_score = judgement.confidence
            passage.relevance_reason = judgement.reason
            reflections.append(judgement)

        crag = self._reflect.grade_set(run.question, run.passages)
        reflections.append(crag)
        quality = RetrievalQuality(crag.verdict)
        kept = [p for p in run.passages if p.relevant]

        if quality is RetrievalQuality.CORRECT:
            nxt = State.TOOL if run.pending_tools else State.GENERATE
            note = f"CORRECT: {len(kept)} relevant passage(s) kept"
        elif quality is RetrievalQuality.AMBIGUOUS:
            if run.budget.may_retrieve() is None:
                nxt, note = State.REWRITE, "AMBIGUOUS: rewriting the query and retrying"
            else:
                # Out of retrievals. Answer with what we have and say so --
                # this is the graceful-degradation path, not an error path.
                nxt = State.TOOL if run.pending_tools else State.GENERATE
                run.degraded_reason = "retrieval was ambiguous and the retry budget was exhausted"
                note = "AMBIGUOUS but no retrieval budget left: answering with what was found"
        elif self._tools.get("web_search") is not None and run.budget.may_call_tool() is None:
            nxt, note = State.FALLBACK, "INCORRECT: the corpus does not cover this; trying the web"
        else:
            nxt = State.TOOL if run.pending_tools else State.GENERATE
            note = "INCORRECT and no web fallback available; the answer will say so"

        return self._record(
            run,
            State.GRADE,
            nxt,
            note=note,
            reflections=reflections,
            passages=[p.locator for p in kept],
            seconds=time.perf_counter() - started,
        )

    def _rewrite(self, run: AgentRun) -> State:
        started = time.perf_counter()
        rewrite = self._rewriter.rewrite(
            run.question,
            attempt=run.budget.usage.retrievals,
            passages=run.passages,
            history=run.tried_queries,
        )
        REWRITES.labels(strategy=rewrite.strategy).inc()
        if rewrite.strategy == "exhausted":
            # No rewrite differs from what has been tried. Retrying would burn
            # a retrieval to run an identical query, which is the "rewrite loop
            # that does not improve" failure mode in OPERATIONS.md.
            run.degraded_reason = "retrieval was ambiguous and no further rewrite was available"
            nxt = State.TOOL if run.pending_tools else State.GENERATE
            return self._record(
                run,
                State.REWRITE,
                nxt,
                note="no new rewrite available; answering with what was found",
                seconds=time.perf_counter() - started,
            )
        run.query = rewrite.query
        return self._record(
            run,
            State.REWRITE,
            State.RETRIEVE,
            note=f"{rewrite.strategy}: {rewrite.reason}",
            query=rewrite.query,
            seconds=time.perf_counter() - started,
        )

    def _fallback(self, run: AgentRun) -> State:
        """The CRAG INCORRECT branch: search outside the corpus."""
        started = time.perf_counter()
        limit = run.budget.may_call_tool()
        if limit is not None:
            LIMIT_HITS.labels(limit=limit.value).inc()
            run.stop_reason = limit
            return self._record(run, State.FALLBACK, State.FINISH, note=f"tool budget exhausted ({limit.value})")

        run.budget.count_tool_call()
        call = self._tools.call("web_search", query=run.question)
        tool = self._tools.get("web_search")
        results = list(getattr(tool, "last_results", []) or [])
        if call.ok and results:
            from agentrag.tools.web import to_passages

            web_passages = to_passages(results)
            for passage in web_passages:
                judgement = self._reflect.grade_passage(run.question, passage)
                passage.relevant = judgement.verdict == "relevant"
                passage.relevance_score = judgement.confidence
                passage.relevance_reason = judgement.reason
            run.passages.extend(web_passages)
            run.used_web = any(p.relevant for p in web_passages)
            note = f"{len(web_passages)} external result(s), {sum(1 for p in web_passages if p.relevant)} relevant"
            nxt = State.TOOL if run.pending_tools else State.GENERATE
        else:
            note = f"no external results ({call.error or 'empty'}); the answer will say the corpus does not cover this"
            nxt = State.TOOL if run.pending_tools else State.GENERATE
        return self._record(
            run, State.FALLBACK, nxt, note=note, tool_calls=[call], seconds=time.perf_counter() - started
        )

    def _tool(self, run: AgentRun) -> State:
        """Run one queued tool. One per visit, so each is separately traced."""
        started = time.perf_counter()
        if not run.pending_tools:
            return self._record(run, State.TOOL, State.GENERATE, note="no tools left to run")

        limit = run.budget.may_call_tool()
        if limit is not None:
            LIMIT_HITS.labels(limit=limit.value).inc()
            run.degraded_reason = f"tool budget exhausted ({limit.value})"
            return self._record(
                run, State.TOOL, State.GENERATE, note=f"tool budget exhausted ({limit.value}); answering without it"
            )

        name, arguments = run.pending_tools.pop(0)
        arguments = dict(arguments) or self._arguments_for(name, run)
        if not arguments:
            return self._record(
                run,
                State.TOOL,
                State.TOOL if run.pending_tools else State.GENERATE,
                note=f"{name}: skipped, no arguments could be derived from the context",
                seconds=time.perf_counter() - started,
            )

        run.budget.count_tool_call()
        call = self._tools.call(name, **arguments)
        if call.ok:
            run.tool_results.append(f"{name}: {call.result}")
        else:
            run.degraded_reason = run.degraded_reason or f"{name} failed: {call.error}"
        nxt = State.TOOL if run.pending_tools else State.GENERATE
        return self._record(
            run, State.TOOL, nxt, note=call.summary, tool_calls=[call], seconds=time.perf_counter() - started
        )

    def _arguments_for(self, name: str, run: AgentRun) -> dict[str, object]:
        """Derive a queued tool's arguments from the question and what was retrieved.

        This is the join between retrieval and tool use: the calculator's
        expression is built from figures that retrieval actually found, so
        "retrieve last quarter's revenue, then compute QoQ growth" works
        without the model having to restate the numbers (and risk mistyping
        them).
        """
        import re

        if name == "calculator":
            # Figures are taken from LABELLED extractions, never by position.
            # An earlier version took the first two numbers found in the
            # concatenated relevant passages and called them (old, new): on
            # "retrieve last quarter's revenue figures and calculate the QoQ
            # growth rate" that produced -17.0% from a sentence reading
            # "EMEA contributed 1,940,000 dollars, up from 1,610,000 in the
            # prior quarter" -- the right numbers, the wrong order, a
            # confidently wrong financial figure with a citation attached.
            # That is the failure this whole system exists to prevent, so the
            # rule is now: extract period-labelled figures, or decline.
            lowered = run.question.lower()
            if re.search(r"\b(qoq|quarter[- ]on[- ]quarter|growth)\b", lowered):
                # An entity the question names takes precedence over the
                # company totals: "growth in EMEA revenue" is not a question
                # about total revenue, and answering it with total revenue is
                # the most dangerous kind of wrong -- right shape, right
                # citation, wrong subject.
                scoped = _entity_change(run.question, run.passages)
                if scoped is not None:
                    previous, latest = scoped
                    return {"expression": f"({latest} - {previous}) / {previous} * 100"}
                series = _labelled_figures(run.passages)
                if len(series) >= 2:
                    periods = sorted(series)
                    previous, latest = series[periods[-2]], series[periods[-1]]
                    if previous:
                        return {"expression": f"({latest} - {previous}) / {previous} * 100"}
                log.info("calculator_declined", reason="fewer than two period-labelled figures found")
                return {}
            numbers = [
                float(m.replace(",", "")) for m in re.findall(r"\b\d[\d,]*\.?\d*\b", " ".join(run.tool_results))
            ][:12]
            if re.search(r"\baverage\b", lowered) and numbers:
                return {"expression": f"({' + '.join(str(n) for n in numbers)}) / {len(numbers)}"}
            if re.search(r"\btotal\b|\bsum\b", lowered) and numbers:
                return {"expression": " + ".join(str(n) for n in numbers)}
            percent = re.search(r"(\d[\d,.]*)\s*(?:%|percent|per cent)\s+of\s+(\d[\d,.]*)", lowered)
            if percent:
                share, whole = (g.replace(",", "").rstrip(".") for g in percent.groups())
                return {"expression": f"{whole} * {share} / 100"}
            worded = re.search(r"(\d[\d,.]*)\s+(minus|plus|times|divided by|multiplied by)\s+(\d[\d,.]*)", lowered)
            if worded:
                left, word, right = worded.groups()
                operator = {"minus": "-", "plus": "+", "times": "*", "divided by": "/", "multiplied by": "*"}[word]
                return {"expression": f"{left.replace(',', '')} {operator} {right.replace(',', '').rstrip('.')}"}
            expression = re.search(r"[-+\d][-+\d\s().*/%^]{3,}", run.question)
            # An "expression" containing no operator is a number that happened
            # to be long enough to match. Passing it through produced the
            # calculator result "240000 = 240000" for "calculate 15 percent of
            # 240000" -- a tool call that looks like it worked and answers
            # nothing. Declining is the correct outcome when the figures cannot
            # be read.
            if expression and re.search(r"[-+*/%^]", expression.group(0)):
                return {"expression": expression.group(0).strip()}
            log.info("calculator_declined", reason="no arithmetic expression could be read from the question")
            return {}
        if name == "sql":
            query, params = self._sql_for(run.question)
            return {"query": query, "params": params}
        return {}

    def _sql_for(self, question: str) -> tuple[str, list[str]]:
        """A conservative query from the question's shape, with bound literals.

        Deliberately a small, closed set rather than free-form generation: an
        agent writing arbitrary SQL against a warehouse it has never seen is a
        source of confidently wrong answers even when the SQL is valid. The
        offline path covers the demonstrated tasks; with a model configured,
        the model generates and the validator still gates it.

        Any value lifted out of the question is returned as a *parameter*, not
        spliced into the string. The agent is not an adversary, but the words
        it is splicing came from a user, and the distance between those two
        facts is exactly one prompt.
        """
        lowered = question.lower()
        # Headcount is checked BEFORE revenue: "how many people work in
        # Engineering?" reached the revenue fallback and returned a table of
        # regional revenue, which the generator then presented as the answer.
        # A tool that answers confidently with the wrong table is worse than
        # one that declines.
        if re.search(r"\bhead ?count\b|\bemployees?\b|\bpeople\b|\bstaff\b|\bwork in\b|\bdepartment", lowered):
            if re.search(r"\btotal\b|\ball departments\b|\bacross\b|\baltogether\b|\bcompany\b", lowered):
                return ("SELECT SUM(headcount) AS total_headcount FROM headcount", [])
            # A capitalised word that is not the sentence's first word is the
            # only entity signal available offline. It is bound, so a question
            # containing "Engineering'; --" is a query that returns no rows.
            named = re.findall(r"(?<!^)(?<![.?!]\s)\b([A-Z][a-zA-Z]{2,})\b", question)
            if named:
                return (
                    "SELECT department, headcount FROM headcount WHERE lower(department) = lower(?)",
                    [named[0]],
                )
            return ("SELECT department, headcount FROM headcount ORDER BY headcount DESC", [])
        if re.search(r"\bincidents?\b|\bsev[12]\b|\boutage", lowered):
            if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", lowered):
                return (
                    "SELECT quarter, COUNT(*) AS incidents, SUM(minutes) AS minutes "
                    "FROM incidents GROUP BY quarter ORDER BY quarter",
                    [],
                )
            return (
                "SELECT incident_id, severity, quarter, minutes FROM incidents ORDER BY quarter DESC, minutes DESC",
                [],
            )
        if "region" in lowered:
            return ("SELECT region, SUM(amount) AS total FROM revenue GROUP BY region ORDER BY total DESC", [])
        if re.search(r"\bquarter|\bqoq\b|\brevenue\b", lowered):
            return ("SELECT quarter, SUM(amount) AS total FROM revenue GROUP BY quarter ORDER BY quarter", [])
        return ("SELECT quarter, region, amount FROM revenue ORDER BY quarter DESC LIMIT 20", [])

    def _generate(self, run: AgentRun) -> State:
        """Write the answer from the passages ISREL kept, plus any tool output."""
        started = time.perf_counter()
        usable = [p for p in run.passages if p.relevant]
        if not usable and run.passages:
            # Everything was graded irrelevant. Generating from the dropped
            # passages anyway would make ISREL decorative; the generator is
            # given nothing and says so.
            log.info("all_passages_dropped", trace_id=run.trace.trace_id, retrieved=len(run.passages))
        run.answer_text, run.claims = self._generator.generate(run.question, usable, run.tool_results)
        tokens = _estimate_tokens(run.question, usable, run.tool_results, run.answer_text)
        run.budget.charge_tokens(tokens[0], tokens[1])
        return self._record(
            run,
            State.GENERATE,
            State.CRITIQUE,
            note=f"{len(run.claims)} claim(s) from {len(usable)} passage(s) and {len(run.tool_results)} tool result(s)",
            passages=[p.locator for p in usable],
            seconds=time.perf_counter() - started,
        )

    def _critique(self, run: AgentRun) -> State:
        """ISSUP and ISUSE. Either failing routes back into the graph."""
        started = time.perf_counter()
        # Tool output is evidence. Judging support against retrieved passages
        # alone marked every tool-derived answer "not_supported" -- "17 * 23 =
        # 391" has no supporting passage because it never needed one -- and the
        # agent then refined until its refinement budget ran out, three times
        # per arithmetic question. Tool results are wrapped as passages so
        # ISSUP checks all the evidence uniformly.
        usable = [p for p in run.passages if p.relevant] + _tool_passages(run.tool_results)
        issup = self._reflect.supported(run.answer_text, usable)
        isuse = self._reflect.useful(run.question, run.answer_text)
        reflections = [issup, isuse]

        support = SupportLevel(issup.verdict)
        usefulness = Usefulness(isuse.verdict)
        refusal = not run.claims

        if refusal:
            # A correct refusal is a finished answer. Refining it would produce
            # a *less* honest one, which is the pathology this whole design is
            # meant to avoid.
            run.stop_reason = StopReason.ABSTAINED
            note = "the answer is a refusal; accepted as final"
            nxt = State.FINISH
        elif support is SupportLevel.FULLY and usefulness is Usefulness.USEFUL:
            note = "supported and useful; finishing"
            nxt = State.FINISH
        elif not run.budget.may_refine():
            run.degraded_reason = (
                run.degraded_reason or f"accepted with {support.value}/{usefulness.value}: refinement budget exhausted"
            )
            note = f"{support.value}/{usefulness.value} but no refinement budget left; accepting"
            nxt = State.FINISH
        else:
            note = f"{support.value}/{usefulness.value}; refining"
            nxt = State.REFINE

        return self._record(
            run, State.CRITIQUE, nxt, note=note, reflections=reflections, seconds=time.perf_counter() - started
        )

    def _refine(self, run: AgentRun) -> State:
        """Try again: retrieve more if we can, otherwise regenerate."""
        started = time.perf_counter()
        run.budget.count_refinement()
        if run.budget.may_retrieve() is None and run.used_retrieval:
            rewrite = self._rewriter.rewrite(
                run.question, attempt=run.budget.usage.retrievals, passages=run.passages, history=run.tried_queries
            )
            if rewrite.strategy != "exhausted":
                REWRITES.labels(strategy=rewrite.strategy).inc()
                run.query = rewrite.query
                return self._record(
                    run,
                    State.REFINE,
                    State.RETRIEVE,
                    note=f"refinement {run.budget.refinements}: re-retrieving with {rewrite.strategy}",
                    query=rewrite.query,
                    seconds=time.perf_counter() - started,
                )
        # Nothing new to retrieve: regenerate from what we have. Drop the
        # weakest passages so the second attempt is not identical to the first.
        before = len(run.passages)
        run.passages = [p for p in run.passages if p.relevant] or run.passages
        return self._record(
            run,
            State.REFINE,
            State.GENERATE,
            note=f"refinement {run.budget.refinements}: regenerating from {len(run.passages)} of {before} passages",
            seconds=time.perf_counter() - started,
        )

    def _finish(self, run: AgentRun) -> State:  # pragma: no cover - never entered
        return State.FINISH
