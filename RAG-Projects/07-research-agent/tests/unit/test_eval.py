"""Testing the tests.

Every judge is run against a report broken in the exact way it exists to
detect. A judge that has never returned zero has never been tested, and an
evaluation suite of judges like that reports a perfect score on a broken
system — which is worse than no evaluation at all, because someone believes it.

The golden set itself is checked too: it has to contain the cases the headline
metrics are computed from, or `conflict_recall` reads 1.000 over zero examples
and the gate passes vacuously.
"""

from __future__ import annotations

import pytest

from researchagent.eval import judges
from researchagent.eval.harness import Example, load_golden, run_eval
from researchagent.models import (
    Claim,
    ClaimGroup,
    Document,
    Finding,
    Report,
    ResearchPlan,
    SourceKind,
    SourceRef,
    Stance,
    StopReason,
    SubQuestion,
)
from researchagent.report.render import render_markdown
from researchagent.service import ResearchService
from researchagent.settings import Settings, build_settings

QUOTE = "We recommend a production retrieval target of 0.90 recall at k equals 10."


@pytest.fixture(scope="module")
def service() -> ResearchService:
    return ResearchService.build("test")


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


def ref(source_id: str, key: str, kind: SourceKind = SourceKind.WEB) -> SourceRef:
    return SourceRef(source_id=source_id, key=key, kind=kind, title=f"Source {key}")


def claim(source: str, text: str) -> Claim:
    return Claim.make(sub_question_id="SQ1", source_id=source, text=text, quote=text)


def report_with(stance: Stance, sources: list[tuple[str, str]], text: str = QUOTE) -> tuple[Report, list[Document]]:
    group = ClaimGroup(
        group_id="g1",
        sub_question_id="SQ1",
        topic="production retrieval target",
        stance=stance,
        claims=[claim(sid, f"{text} ({sid})") for sid, _ in sources],
    )
    finding = Finding(sub_question_id="SQ1", question="q", summary="", groups=[group])
    report = Report(
        question="q",
        findings=[finding],
        bibliography=[ref(sid, key) for sid, key in sources],
        plan=ResearchPlan(question="q", sub_questions=[SubQuestion(id="SQ1", question="q", rationale="facet: cost")]),
    )
    documents = [Document(source=ref(sid, key), text=f"{text} ({sid})") for sid, key in sources]
    return report, documents


# -- the judges, against reports broken on purpose --------------------------------- #


def test_the_citation_judge_fails_a_dangling_citation(settings: Settings) -> None:
    report, documents = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    markdown = render_markdown(report, settings) + "\nAnother assertion entirely [S9].\n"
    assert judges.judge_citation_integrity(report, markdown, documents, settings).score < 1.0


def test_the_grounding_judge_fails_a_quote_that_is_not_in_the_source(settings: Settings) -> None:
    report, documents = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    report.findings[0].groups[0].claims.append(claim("S1", "A sentence the source never contained."))
    markdown = render_markdown(report, settings)
    assert judges.judge_claim_grounding(report, markdown, documents, settings).score < 1.0


def test_the_uncited_judge_counts_an_uncited_assertion(settings: Settings) -> None:
    report, documents = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    markdown = render_markdown(report, settings).replace(
        "## Sources", "Retrieval recall above 0.95 is required everywhere.\n\n## Sources"
    )
    assert judges.judge_uncited(report, markdown, documents, settings).score > 0


def test_the_conflict_judge_fails_when_the_disagreement_was_not_surfaced() -> None:
    agreeing, _ = report_with(Stance.CONSENSUS, [("S1", "S-vendor-eval"), ("S2", "S-practitioner-recall")])
    verdict = judges.judge_conflict(agreeing, ["S-vendor-eval", "S-practitioner-recall"])
    assert verdict.score == 0.0
    disputed, _ = report_with(Stance.DISAGREEMENT, [("S1", "S-vendor-eval"), ("S2", "S-practitioner-recall")])
    assert judges.judge_conflict(disputed, ["S-vendor-eval", "S-practitioner-recall"]).score == 1.0


def test_the_consensus_judge_requires_a_consensus_group_not_two_citations() -> None:
    """Two sources cited in the same section are not a statement that they
    agree, and the distinction is the point of the stance."""
    disputed, _ = report_with(Stance.DISAGREEMENT, [("S1", "S-ares"), ("S2", "S-human-eval")])
    assert judges.judge_consensus(disputed, ["S-ares", "S-human-eval"]).score == 0.0


def test_the_source_judge_fails_a_missing_source() -> None:
    report, _ = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    assert judges.judge_sources(report, ["S-a", "S-missing"]).score == 0.5


def test_the_diversity_judge_fails_a_monoculture() -> None:
    report, _ = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    assert judges.judge_diversity(report).score == 0.0
    report.bibliography[1] = ref("S2", "S-b", SourceKind.ACADEMIC)
    assert judges.judge_diversity(report).score == 1.0


def test_the_plan_judge_fails_a_missing_facet() -> None:
    report, _ = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    assert report.plan is not None
    assert judges.judge_plan_coverage(report.plan, ["cost"]).score == 1.0
    assert judges.judge_plan_coverage(report.plan, ["cost", "internal"]).score == 0.5


def test_the_gap_judge_fails_a_report_that_says_nothing_about_the_gap() -> None:
    report, _ = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    assert judges.judge_gap(report, "cost metric").score == 0.0
    report.open_questions = ["No source proposes a settled cost metric."]
    assert judges.judge_gap(report, "cost metric").score == 1.0


def test_a_clean_stop_is_distinguished_from_a_budget_stop() -> None:
    report, _ = report_with(Stance.CONSENSUS, [("S1", "S-a"), ("S2", "S-b")])
    assert judges.judge_stopped_cleanly(report).score == 1.0
    report.stop_reason = StopReason.MAX_FETCHES
    assert judges.judge_stopped_cleanly(report).score == 0.0


# -- the golden set ------------------------------------------------------------------ #


def test_the_golden_set_is_large_enough(settings: Settings) -> None:
    assert len(load_golden(settings)) >= 30


def test_the_golden_set_contains_the_cases_its_headline_metrics_need(settings: Settings) -> None:
    """Otherwise `conflict_recall` is an average over nothing and reads 1.000."""
    examples = load_golden(settings)
    assert sum(1 for e in examples if e.expect_conflict) >= 2
    assert sum(1 for e in examples if e.expect_consensus) >= 1
    assert sum(1 for e in examples if e.expect_gap) >= 3
    assert sum(1 for e in examples if e.expect_facets) >= 6
    assert {e.kind for e in examples} >= {"conflict", "consensus", "gap", "plan", "coverage"}


def test_golden_ids_are_unique(settings: Settings) -> None:
    ids = [e.id for e in load_golden(settings)]
    assert len(ids) == len(set(ids))


def test_the_harness_fails_a_deliberately_impossible_expectation(service: ResearchService) -> None:
    """The harness itself has to be able to report a failure."""
    impossible = Example(
        id="X00",
        question="What retrieval recall target should a production RAG system use?",
        expect_sources=["S-does-not-exist"],
    )
    result = run_eval(service, [impossible])
    assert not result.passed
    assert any("X00" in failure for failure in result.failures)


def test_a_known_gap_is_reported_but_does_not_fail_the_gate(service: ResearchService) -> None:
    gap = Example(
        id="X01",
        question="What retrieval recall target should a production RAG system use?",
        expect_sources=["S-does-not-exist"],
        known_gap="deliberately impossible, to prove known gaps are excluded from the headline",
    )
    result = run_eval(service, [gap])
    assert result.passed
    assert result.known_gaps
