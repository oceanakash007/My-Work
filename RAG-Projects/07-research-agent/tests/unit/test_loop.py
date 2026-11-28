"""The research loop, and the property the whole design rests on: it stops.

The central test drives the loop with a critic wired to say "thin" forever. A
termination argument that lives only in a docstring is a hope; this is the
version that fails the build.
"""

from __future__ import annotations

import pytest

from researchagent.critic import HeuristicCritic
from researchagent.loop import Budget, ResearchLoop
from researchagent.models import (
    Claim,
    ClaimGroup,
    Coverage,
    CoverageVerdict,
    Document,
    ResearchPlan,
    SearchHit,
    SourceKind,
    SourceRef,
    StopReason,
    SubQuestion,
)
from researchagent.settings import Settings, build_settings
from researchagent.sources import build_connectors
from researchagent.sources.base import SourceConnector


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture
def connectors(settings: Settings) -> dict[SourceKind, SourceConnector]:
    return build_connectors(settings)


def plan_of(question: str, *, seeds: list[str] | None = None, count: int = 2) -> ResearchPlan:
    return ResearchPlan(
        question=question,
        sub_questions=[
            SubQuestion(
                id=f"SQ{index}",
                question=question,
                target_mix={"academic": 1},
                seed_queries=seeds or ["retrieval recall production target", "evaluation metrics"],
            )
            for index in range(1, count + 1)
        ],
    )


class NeverSatisfied:
    """A critic that always wants more, and always has somewhere new to look.

    Both halves matter. A critic that returns no new queries would stop the
    loop through the `NO_NEW_QUERIES` path and prove nothing about the
    iteration cap, so this one invents a fresh query every time.
    """

    name = "never-satisfied"

    def __init__(self) -> None:
        self.calls = 0

    def judge(
        self,
        sub_question: SubQuestion,
        claims: list[Claim],
        groups: list[ClaimGroup],
        source_mix: dict[str, int],
        tried: set[str] | None = None,
    ) -> Coverage:
        self.calls += 1
        return Coverage(
            sub_question_id=sub_question.id,
            verdict=CoverageVerdict.THIN,
            reason="never satisfied",
            follow_up_queries=(f"another query {self.calls}", f"and another {self.calls}"),
            judge=self.name,
        )


class EndlessSource:
    """A connector with an inexhaustible supply of new sources.

    Without this the loop stops because it runs out of things to read, which
    would make the iteration cap untested.
    """

    kind = SourceKind.ACADEMIC
    name = "endless"

    def __init__(self) -> None:
        self.fetches = 0

    def search(self, query: str, limit: int) -> list[SearchHit]:
        return [
            SearchHit(
                source=SourceRef(
                    source_id=f"{query}-{index}",
                    key=f"{query}-{index}",
                    kind=SourceKind.ACADEMIC,
                    title=f"Paper {index}",
                ),
                snippet="",
                score=1.0,
                query=query,
            )
            for index in range(limit)
        ]

    def fetch(self, ref: SourceRef) -> Document:
        self.fetches += 1
        return Document(
            source=ref,
            text="Retrieval recall in production systems is reported at 0.90 by several evaluation studies.",
        )


def test_a_never_satisfied_critic_still_terminates(settings: Settings) -> None:
    critic = NeverSatisfied()
    loop = ResearchLoop(settings, {SourceKind.ACADEMIC: EndlessSource()}, critic)
    result = loop.run(plan_of("does this ever stop?"))
    assert result.stop_reason.is_limit
    for sub in result.plan.sub_questions:
        assert sub.iterations <= settings.budget.max_iterations_per_sub_question


def test_the_iteration_cap_is_what_stops_it(settings: Settings) -> None:
    small = settings.model_copy(
        update={"budget": settings.budget.model_copy(update={"max_iterations_per_sub_question": 2})}
    )
    loop = ResearchLoop(small, {SourceKind.ACADEMIC: EndlessSource()}, NeverSatisfied())
    result = loop.run(plan_of("q", count=1))
    assert result.stop_reason is StopReason.MAX_ITERATIONS
    assert result.plan.sub_questions[0].iterations == 2


def test_the_fetch_budget_stops_a_run_before_the_iteration_cap(settings: Settings) -> None:
    tight = settings.model_copy(update={"budget": settings.budget.model_copy(update={"max_fetches": 3})})
    source = EndlessSource()
    loop = ResearchLoop(tight, {SourceKind.ACADEMIC: source}, NeverSatisfied())
    result = loop.run(plan_of("q", count=3))
    assert result.stop_reason is StopReason.MAX_FETCHES
    assert source.fetches <= 3


def test_a_critic_with_no_new_queries_stops_the_sub_question(settings: Settings) -> None:
    class Repetitive(NeverSatisfied):
        def judge(
            self,
            sub_question: SubQuestion,
            claims: list[Claim],
            groups: list[ClaimGroup],
            source_mix: dict[str, int],
            tried: set[str] | None = None,
        ) -> Coverage:
            coverage = super().judge(sub_question, claims, groups, source_mix, tried)
            return coverage.model_copy(update={"follow_up_queries": ("retrieval recall production target",)})

    loop = ResearchLoop(settings, {SourceKind.ACADEMIC: EndlessSource()}, Repetitive())
    result = loop.run(plan_of("q", seeds=["retrieval recall production target"], count=1))
    assert not result.stop_reason.is_limit


def test_an_iteration_that_reads_nothing_new_ends_the_sub_question(
    settings: Settings, connectors: dict[SourceKind, SourceConnector]
) -> None:
    """A critic judging evidence it has already judged cannot change its mind,
    and spending the iteration budget to re-confirm that is pure waste."""
    loop = ResearchLoop(settings, connectors, NeverSatisfied())
    result = loop.run(plan_of("what retrieval recall target should production use?", count=1))
    settled = [step for step in result.steps if step.stage == "settle"]
    assert settled, [step.stage for step in result.steps]
    assert not result.stop_reason.is_limit


def test_a_source_is_read_once_per_run_not_once_per_sub_question(settings: Settings) -> None:
    source = EndlessSource()
    loop = ResearchLoop(settings, {SourceKind.ACADEMIC: source}, HeuristicCritic(settings))
    result = loop.run(plan_of("q", seeds=["one query"], count=3))
    keys = [document.source.key for document in result.documents]
    assert len(keys) == len(set(keys)), "the same source was fetched more than once"


def test_a_failing_connector_degrades_the_run_rather_than_ending_it(
    settings: Settings, connectors: dict[SourceKind, SourceConnector]
) -> None:
    class Broken:
        kind = SourceKind.WEB
        name = "broken"

        def search(self, query: str, limit: int) -> list[SearchHit]:
            raise RuntimeError("provider is down")

        def fetch(self, ref: SourceRef) -> Document | None:
            return None

    mixed = dict(connectors)
    mixed[SourceKind.WEB] = Broken()
    loop = ResearchLoop(settings, mixed, HeuristicCritic(settings))
    result = loop.run(plan_of("what retrieval recall target should production use?", count=1))
    assert result.documents, "the run produced nothing despite a working academic connector"


def test_the_budget_reports_which_limit_it_hit(settings: Settings) -> None:
    budget = Budget(settings.model_copy(update={"budget": settings.budget.model_copy(update={"max_seconds": 1.0})}))
    assert budget.stop_reason() is None
    budget.started -= 5.0
    assert budget.stop_reason() is StopReason.TIME_BUDGET


def test_sub_questions_after_an_exhausted_budget_are_marked_skipped(settings: Settings) -> None:
    tight = settings.model_copy(update={"budget": settings.budget.model_copy(update={"max_fetches": 1})})
    loop = ResearchLoop(tight, {SourceKind.ACADEMIC: EndlessSource()}, NeverSatisfied())
    result = loop.run(plan_of("q", count=3))
    assert any(sub.status == "skipped" for sub in result.plan.sub_questions)
    assert any("budget exhausted" in step.detail for step in result.steps)
