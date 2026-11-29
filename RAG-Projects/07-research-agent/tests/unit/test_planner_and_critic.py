"""The plan, and the critic that decides when a sub-question is done."""

from __future__ import annotations

import pytest

from researchagent.critic import HeuristicCritic
from researchagent.models import Claim, ClaimGroup, CoverageVerdict, Stance, SubQuestion
from researchagent.planner import HeuristicPlanner, approve, revise, topic_of
from researchagent.settings import Settings, build_settings


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


@pytest.fixture
def planner(settings: Settings) -> HeuristicPlanner:
    return HeuristicPlanner(settings)


# -- topic extraction ----------------------------------------------------------- #


def test_the_interrogative_framing_is_removed() -> None:
    assert "what" not in topic_of("What retrieval recall should production target?").split()


def test_the_head_noun_survives_truncation() -> None:
    """Truncating from the front threw away what the question was about, and
    every sub-question then retrieved documents matching nothing."""
    topic = topic_of("What open problems and risks should we expect when adopting automated RAG evaluation?")
    assert "evaluation" in topic


def test_only_the_first_clause_becomes_the_topic() -> None:
    topic = topic_of("What retrieval targets should we use, and how should teams evaluate them?")
    assert "teams" not in topic


# -- planning -------------------------------------------------------------------- #


def test_a_plan_has_between_the_configured_minimum_and_maximum(planner: HeuristicPlanner, settings: Settings) -> None:
    plan = planner.plan("How should a team evaluate a production RAG system?")
    assert settings.plan.min_sub_questions <= plan.size <= settings.plan.max_sub_questions


def test_a_question_about_cost_gets_a_cost_sub_question(planner: HeuristicPlanner) -> None:
    plan = planner.plan("What does RAG evaluation cost to run?")
    assert any("cost" in sub.rationale for sub in plan.sub_questions)


def test_a_question_about_our_own_systems_gets_an_internal_sub_question(planner: HeuristicPlanner) -> None:
    plan = planner.plan("What does our internal policy require for evaluating assistants?")
    assert any("internal" in sub.rationale for sub in plan.sub_questions)


def test_every_sub_question_carries_a_source_mix_floor(planner: HeuristicPlanner) -> None:
    plan = planner.plan("How should a team evaluate a production RAG system?")
    assert all(sub.target_mix for sub in plan.sub_questions)


def test_sub_questions_do_not_all_start_with_the_same_query(planner: HeuristicPlanner) -> None:
    """Four sub-questions leading with the same topic phrase retrieve the same
    eight documents, and the plan stops being a decomposition."""
    plan = planner.plan("How should a team evaluate a production RAG system?")
    leads = {sub.seed_queries[0] for sub in plan.sub_questions}
    assert len(leads) == plan.size


def test_planning_is_deterministic(planner: HeuristicPlanner) -> None:
    question = "What does RAG evaluation cost, and what are its limitations?"
    first = [sub.question for sub in planner.plan(question).sub_questions]
    assert first == [sub.question for sub in planner.plan(question).sub_questions]


# -- the human checkpoint --------------------------------------------------------- #


def test_approval_records_who(planner: HeuristicPlanner) -> None:
    plan = approve(planner.plan("q about evaluation"), "alex@example.org")
    assert plan.approved and plan.approved_by == "alex@example.org"


def test_editing_an_approved_plan_clears_the_signature(planner: HeuristicPlanner) -> None:
    """A signature that survives an edit is not a signature."""
    plan = approve(planner.plan("q about evaluation"), "alex@example.org")
    revise(plan, plan.sub_questions[0].id, "a different question entirely")
    assert not plan.approved
    assert plan.revision == 2


def test_revising_an_unknown_sub_question_is_an_error(planner: HeuristicPlanner) -> None:
    with pytest.raises(KeyError):
        revise(planner.plan("q about evaluation"), "SQ99", "x")


# -- the critic --------------------------------------------------------------------- #


def claim(source: str, text: str) -> Claim:
    return Claim.make(sub_question_id="SQ1", source_id=source, text=text, quote=text)


def group(stance: Stance, sources: list[str], topic: str = "topic") -> ClaimGroup:
    return ClaimGroup(
        group_id=f"g-{topic}",
        sub_question_id="SQ1",
        topic=topic,
        stance=stance,
        claims=[claim(source, f"{topic} according to {source}") for source in sources],
    )


def sub_question(mix: dict[str, int] | None = None) -> SubQuestion:
    return SubQuestion(
        id="SQ1",
        question="What retrieval target should production use?",
        target_mix=mix or {},
        seed_queries=["retrieval target production"],
    )


def test_no_claims_is_unaddressed_not_thin(settings: Settings) -> None:
    """The remedy differs: broaden the query rather than deepen it."""
    verdict = HeuristicCritic(settings).judge(sub_question(), [], [], {})
    assert verdict.verdict is CoverageVerdict.UNADDRESSED
    assert verdict.follow_up_queries


def test_a_missing_source_kind_is_a_coverage_failure(settings: Settings) -> None:
    """Ten citations from papers do not cover a question about practice."""
    claims = [claim(f"S{i}", f"a claim about production targets number {i}") for i in range(4)]
    verdict = HeuristicCritic(settings).judge(
        sub_question({"web": 2}), claims, [group(Stance.CONSENSUS, ["S0", "S1"])], {"academic": 4}
    )
    assert verdict.verdict is CoverageVerdict.THIN
    assert any("web" in gap for gap in verdict.gaps)
    assert verdict.follow_up_queries


def test_adequate_coverage_stops_the_loop(settings: Settings) -> None:
    claims = [claim(f"S{i}", f"a claim about production targets number {i}") for i in range(4)]
    verdict = HeuristicCritic(settings).judge(
        sub_question(), claims, [group(Stance.CONSENSUS, ["S0", "S1"])], {"academic": 2, "web": 2}
    )
    assert verdict.satisfied
    assert not verdict.follow_up_queries


def test_a_one_sided_disagreement_is_escalated_once(settings: Settings) -> None:
    claims = [claim(f"S{i}", f"a claim about production targets number {i}") for i in range(4)]
    verdict = HeuristicCritic(settings).judge(
        sub_question(),
        claims,
        [group(Stance.CONSENSUS, ["S0", "S1"]), group(Stance.DISAGREEMENT, ["S2", "S3"], "conflict")],
        {"academic": 2, "web": 2},
    )
    assert verdict.verdict is CoverageVerdict.CONFLICTED
    assert verdict.follow_up_queries, "a conflicted verdict with no tie-breaker query is a wasted iteration"


def test_the_critic_never_returns_a_query_it_has_already_tried(settings: Settings) -> None:
    tried = {"retrieval target production", "topic"}
    verdict = HeuristicCritic(settings).judge(sub_question(), [], [], {}, tried)
    assert all(query.lower().strip() not in tried for query in verdict.follow_up_queries)


def test_a_disagreement_alone_does_not_make_coverage_inadequate_when_disabled(settings: Settings) -> None:
    relaxed = settings.model_copy(
        update={"critic": settings.critic.model_copy(update={"escalate_unresolved_conflicts": False})}
    )
    claims = [claim(f"S{i}", f"a claim about production targets number {i}") for i in range(4)]
    verdict = HeuristicCritic(relaxed).judge(
        sub_question(),
        claims,
        [group(Stance.CONSENSUS, ["S0", "S1"]), group(Stance.DISAGREEMENT, ["S2", "S3"], "conflict")],
        {"academic": 2, "web": 2},
    )
    assert verdict.satisfied
