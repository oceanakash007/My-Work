"""The golden set is the promotion gate; CI runs it here."""

from __future__ import annotations

import pytest

from docrag.eval.harness import check_thresholds, compare_to_baseline, load_baseline, load_golden, run_eval
from docrag.eval.judges import answer_relevancy, claim_support, extract_claims, faithfulness
from docrag.service import DocRagService
from docrag.settings import Settings


@pytest.fixture(scope="module")
def report(service: DocRagService, settings: Settings):  # type: ignore[no-untyped-def]
    return run_eval(service, settings)


def test_golden_set_is_large_and_mixed(settings: Settings) -> None:
    examples = load_golden(settings.resolved_path(settings.eval.golden_path))
    assert len(examples) >= 30
    kinds = {e.kind for e in examples}
    assert kinds >= {"single", "comparative", "enumeration", "filtered", "abstain"}
    assert sum(1 for e in examples if e.expect_cross_document) >= 8
    assert sum(1 for e in examples if e.must_abstain) >= 3
    assert len({e.id for e in examples}) == len(examples)


def test_gate_passes(report, settings: Settings) -> None:  # type: ignore[no-untyped-def]
    failures = check_thresholds(report, settings)
    assert not failures, failures + report.failures


def test_no_regression_against_committed_baseline(report, settings: Settings) -> None:  # type: ignore[no-untyped-def]
    baseline = load_baseline(settings.resolved_path(settings.eval.baseline_path))
    assert baseline, "eval_baseline.json must be committed"
    regressions = compare_to_baseline(report, baseline, settings.eval.regression_tolerance)
    assert not regressions, regressions


def test_the_pipeline_beats_the_vector_baseline_on_cross_document_questions(report) -> None:  # type: ignore[no-untyped-def]
    """If plain top-k did as well, the decomposition and diversity machinery
    would be decoration."""
    assert report.cross_document_rate >= report.baseline_cross_document_rate + 0.5


def test_dedup_collapse_is_measurable(report) -> None:  # type: ignore[no-untyped-def]
    assert report.dedup_distinct_passages_with_collapse > report.dedup_distinct_passages_without_collapse


def test_abstention_is_absolute(report) -> None:  # type: ignore[no-untyped-def]
    assert report.abstention_rate == 1.0


# -- the judges themselves ---------------------------------------------------- #


def test_a_wrong_figure_scores_zero_support() -> None:
    assert claim_support("The notice period is 90 days.", ["The notice period is 30 days."]) == 0.0
    assert claim_support("The notice period is 30 days.", ["The notice period is 30 days."]) == 1.0


def test_support_is_per_unit_not_concatenated() -> None:
    claim = "Acme pays 84,000 dollars and is governed by Texas law."
    units = ["Acme pays 84,000 dollars annually.", "The Granite agreement is governed by Texas law."]
    assert claim_support(claim, units) < 0.62


def test_refusals_are_not_unfaithful() -> None:
    assert faithfulness("I don't know based on the retrieved documents.", ["anything"])[0] == 1.0


def test_relevancy_ignores_question_framing() -> None:
    assert (
        answer_relevancy("How many days' notice does Acme require?", "Acme requires 90 days' notice.") == 1.0
    )


def test_claims_exclude_the_comparison_header_and_labels() -> None:
    text = (
        "9 of 9 documents address this question. Per-document findings follow.\n"
        "- **Master Services Agreement — Acme** — The notice period is 90 days. [vendor-acme § 4. Termination]\n"
        "- **Master Services Agreement — Iris** (weak match) — The term is 6 months. [vendor-iris § 2. Term]"
    )
    assert extract_claims(text) == ["The notice period is 90 days.", "The term is 6 months."]
