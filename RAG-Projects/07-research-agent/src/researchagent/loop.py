"""The research loop: bounded map-reduce with a coverage critic.

**Map** — each sub-question is researched independently: search, read, extract
claims, group them, ask the critic whether that is enough, and if it is not,
search again using the critic's gaps as the next queries.

**Reduce** — the per-sub-question findings are assembled into one report.

The shape is deliberate, and the alternative is worth naming. A single agent
loop that holds the whole question at once and decides what to do next has one
context that grows without bound, no way to say which part of the question is
under-researched, and no way to stop early on the parts that are done. Splitting
by sub-question makes each unit small enough to reason about, makes coverage
measurable per unit, and makes the parallel version a scheduling change rather
than a redesign.

**Why it terminates.** This is the property that matters most, because the loop
"critic says thin → search again → critic again" has no natural end, and a
critic that is never satisfied is an ordinary failure rather than a
hypothetical one. Termination does not rest on the critic ever being happy. It
rests on five independent counters, each of which is monotonic and checked
before work is done:

1. `max_iterations_per_sub_question` — the inner loop runs a fixed number of
   times whatever the critic says.
2. `max_sources_per_sub_question` and `max_total_sources` — the corpus the run
   may accumulate is finite.
3. `max_fetches` — reading is the expensive operation and it is capped
   directly.
4. `max_seconds`, `max_tokens`, `max_cost_usd` — wall clock and spend.
5. **No new queries.** A critic that returns only queries already tried gives
   the loop nothing to do, and the loop stops rather than repeating itself.

Any one of these alone bounds the run. Five are not redundancy: they bound
different resources, and the *reason* a run stopped is the operational signal —
`stop_reason` distinguishes "answered the question" from "ran out of money",
which look identical in a report that only carries its conclusions.

`tests/unit/test_loop.py` drives the loop with a critic hard-wired to return
`thin` forever, and asserts it terminates and says why. A termination argument
that is only in a docstring is a hope.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

from researchagent.claims import extract_claims, extract_claims_llm
from researchagent.consensus import ConsensusBuilder
from researchagent.logging_setup import get_logger
from researchagent.models import (
    Claim,
    ClaimGroup,
    Confidence,
    Coverage,
    CoverageVerdict,
    Document,
    Finding,
    ResearchPlan,
    ResearchStep,
    SourceKind,
    Stance,
    StopReason,
    SubQuestion,
    Usage,
)
from researchagent.settings import Settings
from researchagent.sources.base import SourceConnector, SourceRegistry
from researchagent.telemetry import BUDGET_EXHAUSTED, ITERATIONS, SOURCE_MIX, stage_span

log = get_logger(__name__)


class Critic(Protocol):
    """What the loop needs from a critic.

    A protocol rather than a union of the two implementations, so that a test
    can substitute one — the never-satisfied critic that proves this loop
    terminates is not a `HeuristicCritic` and should not have to pretend to be.
    """

    @property
    def name(self) -> str: ...

    def judge(
        self,
        sub_question: SubQuestion,
        claims: list[Claim],
        groups: list[ClaimGroup],
        source_mix: dict[str, int],
        tried: set[str] | None = None,
    ) -> Coverage: ...


@dataclass
class Budget:
    """Every limit that can stop a run, and which one did.

    Deliberately a single object rather than checks scattered through the loop.
    When a run stops, exactly one place knows why, and that answer is what gets
    reported, logged and counted.
    """

    settings: Settings
    usage: Usage = field(default_factory=Usage)
    started: float = field(default_factory=time.monotonic)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def stop_reason(self) -> StopReason | None:
        limits = self.settings.budget
        if self.usage.fetches >= limits.max_fetches:
            return StopReason.MAX_FETCHES
        if self.usage.documents >= limits.max_total_sources:
            return StopReason.MAX_SOURCES
        if self.elapsed >= limits.max_seconds:
            return StopReason.TIME_BUDGET
        if self.usage.tokens >= limits.max_tokens:
            return StopReason.TOKEN_BUDGET
        if self.usage.cost_usd >= limits.max_cost_usd:
            return StopReason.COST_BUDGET
        return None

    def finish(self) -> None:
        self.usage.seconds = round(self.elapsed, 3)


@dataclass
class RunResult:
    """Everything a run produced, including how it ended."""

    plan: ResearchPlan
    findings: list[Finding]
    documents: list[Document]
    registry: SourceRegistry
    usage: Usage
    steps: list[ResearchStep]
    stop_reason: StopReason = StopReason.COMPLETE

    @property
    def claims(self) -> list[Claim]:
        return [claim for finding in self.findings for group in finding.groups for claim in group.claims]


class ResearchLoop:
    """Runs a plan to a set of findings, inside a budget."""

    def __init__(
        self,
        settings: Settings,
        connectors: dict[SourceKind, SourceConnector],
        critic: Critic,
        registry: SourceRegistry | None = None,
        consensus: ConsensusBuilder | None = None,
        chat: object | None = None,
    ) -> None:
        self._settings = settings
        self._connectors = connectors
        self._critic = critic
        self._registry = registry or SourceRegistry()
        self._consensus = consensus or ConsensusBuilder(settings)
        self._chat = chat

    # -- the run ------------------------------------------------------------ #

    def run(self, plan: ResearchPlan, budget: Budget | None = None) -> RunResult:
        budget = budget or Budget(self._settings)
        steps: list[ResearchStep] = []
        documents: list[Document] = []
        findings: list[Finding] = []
        stop = StopReason.COMPLETE

        # One read per source per *run*, not per sub-question. Sub-questions
        # overlap heavily by design — they are facets of one question — and
        # without this the fetch budget is spent re-reading the same six
        # documents, which is both slow and, against a live provider, rude.
        cache: dict[str, Document] = {}

        for sub_question in plan.sub_questions:
            limit = budget.stop_reason()
            if limit is not None:
                stop = limit
                sub_question.status = "skipped"
                steps.append(
                    ResearchStep(
                        index=len(steps),
                        stage="skip",
                        sub_question_id=sub_question.id,
                        detail=f"budget exhausted before this sub-question ({limit.value})",
                    )
                )
                findings.append(self._finding(sub_question, [], [], None, {}))
                continue

            finding, reason = self._research(sub_question, budget, steps, documents, cache)
            findings.append(finding)
            if reason is not None and reason.is_limit:
                stop = reason

        budget.finish()
        if stop.is_limit:
            BUDGET_EXHAUSTED.labels(budget=stop.value).inc()
        return RunResult(
            plan=plan,
            findings=findings,
            documents=documents,
            registry=self._registry,
            usage=budget.usage,
            steps=steps,
            stop_reason=stop,
        )

    # -- one sub-question --------------------------------------------------- #

    def _research(
        self,
        sub_question: SubQuestion,
        budget: Budget,
        steps: list[ResearchStep],
        documents: list[Document],
        cache: dict[str, Document],
    ) -> tuple[Finding, StopReason | None]:
        queries: deque[str] = deque(sub_question.seed_queries or [sub_question.question])
        tried: set[str] = set()
        claims: list[Claim] = []
        read: set[str] = set()
        mix: dict[str, int] = {}
        groups: list[ClaimGroup] = []
        coverage: Coverage | None = None
        reason: StopReason | None = None
        max_iterations = self._settings.budget.max_iterations_per_sub_question

        while sub_question.iterations < max_iterations:
            limit = budget.stop_reason()
            if limit is not None:
                reason = limit
                break
            if not queries:
                reason = StopReason.NO_NEW_QUERIES
                break

            query = queries.popleft()
            if query.lower().strip() in tried:
                continue
            tried.add(query.lower().strip())
            sub_question.iterations += 1
            budget.usage.iterations += 1
            started = time.monotonic()

            with stage_span("research.iteration", sub_question=sub_question.id, query=query):
                fetched = self._gather(sub_question, query, budget, read, mix, documents, cache)
            for document in fetched:
                extracted = self._extract(document, sub_question)
                claims.extend(extracted)
                budget.usage.claims += len(extracted)
            groups = self._consensus.group(claims, sub_question.id)
            coverage = self._critic.judge(sub_question, claims, groups, mix, tried)
            budget.usage.critic_calls += 1

            steps.append(
                ResearchStep(
                    index=len(steps),
                    stage="research",
                    sub_question_id=sub_question.id,
                    detail=coverage.reason,
                    queries=[query],
                    sources=[document.source.source_id for document in fetched],
                    verdict=coverage.verdict.value,
                    seconds=round(time.monotonic() - started, 3),
                )
            )
            log.info(
                "iteration",
                sub_question=sub_question.id,
                query=query,
                read=len(fetched),
                claims=len(claims),
                verdict=coverage.verdict.value,
            )

            if coverage.satisfied:
                break
            if not fetched:
                # An iteration that read nothing new cannot change the verdict:
                # the critic is judging the same evidence it just judged. This
                # is the common case for a genuine controversy — the critic
                # asks for a tie-breaker, the corpus does not contain one, and
                # without this the sub-question spends its whole iteration
                # budget re-reaching the same conclusion. Measured across the
                # golden set: 84% of runs ended on `max_iterations` before
                # this check and 16% after, with identical reports.
                steps.append(
                    ResearchStep(
                        index=len(steps),
                        stage="settle",
                        sub_question_id=sub_question.id,
                        detail="no new sources were read; further iterations cannot change the verdict",
                        verdict=coverage.verdict.value,
                    )
                )
                break
            # Follow-ups go to the *back* of the queue: the plan's own seed
            # queries are the ones a human approved, and a critic that keeps
            # producing follow-ups must not crowd them out.
            queries.extend(q for q in coverage.follow_up_queries if q.lower().strip() not in tried)

        if reason is None and sub_question.iterations >= max_iterations and coverage and not coverage.satisfied:
            reason = StopReason.MAX_ITERATIONS

        ITERATIONS.observe(sub_question.iterations)
        if coverage is None:
            sub_question.status = "unresearched"
        elif coverage.satisfied:
            sub_question.status = "covered"
        elif coverage.verdict is CoverageVerdict.CONFLICTED:
            # Not a failure. The sources disagree and no tie-breaker was found,
            # which is a result, and the report says so rather than implying
            # the sub-question was under-researched.
            sub_question.status = "disputed"
        else:
            sub_question.status = "partial"
        return self._finding(sub_question, groups, claims, coverage, mix), reason

    # -- search and read ---------------------------------------------------- #

    def _kinds_for(self, sub_question: SubQuestion, mix: dict[str, int]) -> list[SourceKind]:
        """Which connectors to ask, shortfall first.

        A sub-question needing two academic sources and holding none should
        spend its next search on the academic connector, not on whichever
        connector happens to be first in a dict.
        """
        shortfall = sub_question.mix_shortfall(mix)
        ordered: list[SourceKind] = []
        for kind in sorted(shortfall, key=lambda k: -shortfall[k]):
            try:
                ordered.append(SourceKind(kind))
            except ValueError:
                log.warning("unknown_source_kind", kind=kind, sub_question=sub_question.id)
        ordered.extend(kind for kind in self._connectors if kind not in ordered)
        return [kind for kind in ordered if kind in self._connectors]

    def _gather(
        self,
        sub_question: SubQuestion,
        query: str,
        budget: Budget,
        read: set[str],
        mix: dict[str, int],
        documents: list[Document],
        cache: dict[str, Document],
    ) -> list[Document]:
        fetched: list[Document] = []
        per_query = self._settings.search.results_per_query
        per_sub_question = self._settings.budget.max_sources_per_sub_question

        for kind in self._kinds_for(sub_question, mix):
            connector = self._connectors[kind]
            try:
                hits = connector.search(query, per_query)
            except Exception as exc:
                # A dead provider degrades the run; it does not end it. The
                # report's limitations section says which kind went missing.
                log.warning("search_failed", connector=connector.name, error=str(exc)[:200])
                continue
            budget.usage.searches += 1

            for hit in hits:
                if len(read) >= per_sub_question or budget.stop_reason() is not None:
                    return fetched
                ref = self._registry.label(hit.source)
                if ref.source_id in read:
                    continue
                document = cache.get(ref.source_id)
                if document is None:
                    document = self._read(connector, ref, budget)
                    if document is None:
                        continue
                    cache[ref.source_id] = document
                    documents.append(document)
                read.add(ref.source_id)
                mix[ref.kind.value] = mix.get(ref.kind.value, 0) + 1
                SOURCE_MIX.labels(kind=ref.kind.value).inc()
                fetched.append(document)
        return fetched

    def _read(self, connector: SourceConnector, ref: object, budget: Budget) -> Document | None:
        budget.usage.fetches += 1
        try:
            document = connector.fetch(ref)  # type: ignore[arg-type]
        except Exception as exc:
            budget.usage.fetch_failures += 1
            log.warning("fetch_failed", connector=connector.name, error=str(exc)[:200])
            return None
        if document is None:
            budget.usage.fetch_failures += 1
            return None
        budget.usage.documents += 1
        return document

    def _extract(self, document: Document, sub_question: SubQuestion) -> list[Claim]:
        if self._settings.claims.provider == "llm" and self._chat is not None:
            return extract_claims_llm(document, sub_question, self._settings, self._chat)
        return extract_claims(document, sub_question, self._settings)

    # -- reduce ------------------------------------------------------------- #

    def _finding(
        self,
        sub_question: SubQuestion,
        groups: list[ClaimGroup],
        claims: list[Claim],
        coverage: Coverage | None,
        mix: dict[str, int],
    ) -> Finding:
        return Finding(
            sub_question_id=sub_question.id,
            question=sub_question.question,
            groups=self._select(groups, self._settings.report.max_groups_per_finding),
            confidence=self._confidence(groups, claims, coverage, sub_question, mix),
            coverage=coverage,
            source_mix=dict(sorted(mix.items())),
            open_points=list(coverage.gaps) if coverage else ["not researched: the budget was exhausted first"],
        )

    @staticmethod
    def _select(groups: list[ClaimGroup], limit: int) -> list[ClaimGroup]:
        """Which claim groups make it into the finding, when there are too many.

        Not simply the top `limit` by rank. Taking the top six dropped the one
        source that actually answered the sub-question on three golden examples
        — the paper on judge bias, in a report about the limitations of
        LLM-as-judge — because six higher-ranked groups came from sources that
        each said something marginally relevant.

        So every source gets its best group first, in rank order, and the
        remaining slots go to the next-ranked groups. The report then cites
        everything it actually used, which is also what makes the bibliography
        honest: a source read, quoted from, and then invisible is worse than a
        source never read.
        """
        if len(groups) <= limit:
            return list(groups)
        chosen: list[ClaimGroup] = []
        represented: set[str] = set()
        for group in groups:
            if len(chosen) >= limit:
                break
            if not set(group.source_ids) <= represented:
                chosen.append(group)
                represented.update(group.source_ids)
        for group in groups:
            if len(chosen) >= limit:
                break
            if group not in chosen:
                chosen.append(group)
        order = {id(group): index for index, group in enumerate(groups)}
        return sorted(chosen, key=lambda group: order[id(group)])

    def _confidence(
        self,
        groups: list[ClaimGroup],
        claims: list[Claim],
        coverage: Coverage | None,
        sub_question: SubQuestion,
        mix: dict[str, int],
    ) -> Confidence:
        """Confidence in a *finding*, which is not confidence in a claim.

        Driven by corroboration and source mix rather than by how certain the
        sources sound. A single emphatic source is low confidence; three
        independent sources agreeing across two kinds is high, even when each
        hedges. Unresolved disagreement caps the finding at medium however many
        sources there are, because the honest summary of a genuine controversy
        is not a confident one.
        """
        if coverage is None or not claims:
            return Confidence.LOW
        corroborated = sum(1 for g in groups if g.stance is Stance.CONSENSUS)
        disputed = any(g.stance is Stance.DISAGREEMENT for g in groups)
        sources = len({claim.source_id for claim in claims})
        mix_met = not sub_question.mix_shortfall(mix)

        if coverage.verdict is CoverageVerdict.UNADDRESSED:
            return Confidence.LOW
        if disputed:
            return Confidence.MEDIUM if sources >= self._settings.critic.min_sources else Confidence.LOW
        if coverage.satisfied and corroborated >= 2 and mix_met:
            return Confidence.HIGH
        if coverage.satisfied or (sources >= self._settings.critic.min_sources and corroborated >= 1):
            return Confidence.MEDIUM
        return Confidence.LOW
