"""Testing the tests.

An evaluation that passes whatever it is pointed at is a green tick over an
unmeasured system. Each judge here is run against a deliberately wrong answer
and must reject it, and the gate is run against a deliberately bad metric set
and must fail.

The freshness-gain judge gets extra attention, because it is the metric that
justifies the entire decay function and it is the easiest one to make
accidentally vacuous: if the golden corpus contained no case where similarity
and freshness disagree, the metric would read 0/0 and the gate would pass on a
system with no freshness ranking at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from liverag.eval import harness
from liverag.eval.judges import (
    answer_relevancy,
    citation_coverage,
    citation_precision,
    correctness,
    document_of,
    faithfulness,
    leading_document,
    percentile,
    similarity_only_leader,
)
from liverag.ingest.chunking import chunk_document
from liverag.models import Answer, Claim, Passage
from liverag.service import LiveService
from liverag.settings import Settings
from tests.conftest import make_document


def chunk(doc_id: str, text: str, age_hours: float = 0.0):  # type: ignore[no-untyped-def]
    return chunk_document(make_document(doc_id, text, age_hours=age_hours))[0]


def answer_with(*claims: Claim, text: str = "", abstained: bool = False) -> Answer:
    return Answer(
        question="q",
        answer=text or " ".join(c.text for c in claims),
        claims=list(claims),
        abstained=abstained,
    )


# -- the golden set itself ------------------------------------------------------ #


def test_the_golden_set_is_large_enough_and_covers_every_category(settings: Settings) -> None:
    _corpus, examples = harness.load_golden(settings.resolved_path(settings.eval.golden_path))
    assert len(examples) >= 30, f"only {len(examples)} examples"
    assert {e.category for e in examples} >= {"freshness", "contradiction", "staleness", "retrieval", "adversarial"}


def test_the_golden_set_actually_exercises_the_decay_function(settings: Settings) -> None:
    """Without a freshness-sensitive example the gain metric reads 0/0 and the
    gate passes on a system that ignores time entirely."""
    _corpus, examples = harness.load_golden(settings.resolved_path(settings.eval.golden_path))
    assert sum(1 for e in examples if e.freshness_sensitive) >= 5


def test_the_golden_set_asserts_staleness_in_both_directions(settings: Settings) -> None:
    """A warning that fires on good answers is one users learn to skip, so
    "must not flag" is asserted as often as "must flag"."""
    _corpus, examples = harness.load_golden(settings.resolved_path(settings.eval.golden_path))
    assert any(e.expect_stale_flag for e in examples)
    assert any(not e.expect_stale_flag for e in examples)


def test_corpus_ages_are_relative_not_absolute(settings: Settings) -> None:
    """Pinned dates would make the whole corpus equally ancient tomorrow."""
    corpus, _examples = harness.load_golden(settings.resolved_path(settings.eval.golden_path))
    from liverag.models import now

    youngest = max(c.published_at for c in corpus)
    assert (now() - youngest).total_seconds() < 3600


def test_an_example_referencing_an_unknown_document_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text(
        "corpus:\n  - id: a\n    text: some text\nexamples:\n  - id: E1\n    question: q\n    expect_lead: nope\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not in the golden corpus"):
        harness.load_golden(path)


def test_an_unknown_field_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text(
        "corpus:\n  - id: a\n    text: t\nexamples:\n  - id: E1\n    question: q\n    must_contains: [x]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown field"):
        harness.load_golden(path)


def test_the_golden_set_loads_without_the_repository() -> None:
    """`lr eval` has to work inside the container, which has the wheel and not
    the source tree."""
    corpus, examples = harness.load_golden(Path("/nonexistent/golden.yaml"))
    assert corpus and len(examples) >= 30


# -- each judge rejects a wrong answer -------------------------------------------- #


def test_leading_document_reads_the_first_claim_only() -> None:
    claims = [
        Claim(text="An old fact.", locators=["wiki-old § Status"]),
        Claim(text="A new fact.", locators=["news-new#0"]),
    ]
    assert leading_document(answer_with(*claims)) == "wiki-old"
    assert leading_document(answer_with(*reversed(claims))) == "news-new"


def test_document_of_handles_both_locator_shapes() -> None:
    assert document_of("wiki-helios § Status") == "wiki-helios"
    assert document_of("news-resume#0") == "news-resume"


def test_the_similarity_only_counterfactual_ignores_recency() -> None:
    """This is what makes freshness gain a real comparison rather than a
    restatement of the system's own ranking."""
    old = Passage(
        chunk=chunk("old", "Some text about the rollout.", 72), similarity=0.9, recency_weight=0.1, final_score=0.09
    )
    new = Passage(
        chunk=chunk("new", "Some text about the rollout.", 0.1), similarity=0.5, recency_weight=1.0, final_score=0.5
    )
    assert similarity_only_leader([old, new]) == "old"


def test_faithfulness_rejects_a_claim_that_is_not_in_its_source() -> None:
    source = chunk("d", "Availability is at least 99.9 percent for the production service.")
    sources = {source.locator: source}
    invented = answer_with(Claim(text="Availability is at least 12 percent.", locators=[source.locator]))
    assert faithfulness(invented, sources) < 1.0
    honest = answer_with(Claim(text="Availability is at least 99.9 percent.", locators=[source.locator]))
    assert faithfulness(honest, sources) == 1.0


def test_faithfulness_rejects_an_uncited_answer_that_did_not_abstain() -> None:
    assert faithfulness(answer_with(text="Probably about 99 percent."), {}) == 0.0
    assert faithfulness(answer_with(text="I don't know.", abstained=True), {}) == 1.0


def test_answer_relevancy_rejects_an_answer_about_something_else() -> None:
    truth = "The rollout has resumed after the review."
    assert answer_relevancy(answer_with(text=truth), truth) == 1.0
    assert answer_relevancy(answer_with(text="Support is reachable by email."), truth) < 0.3


def test_citation_judges_reject_uncited_and_miscited_claims() -> None:
    assert citation_coverage(answer_with(Claim(text="A fact.", locators=[]))) == 0.0
    wrong = answer_with(Claim(text="A fact.", locators=["wiki-other § X"]))
    assert citation_precision(wrong, ["news-resume"]) == 0.0


def test_a_superseded_fact_in_the_answer_is_a_hard_failure() -> None:
    """On a live system, an answer containing both the old and the new position
    is not partially right — it is the specific wrong answer freshness ranking
    exists to prevent."""
    score, problems = correctness(answer_with(text="It has resumed, though it is paused."), ["resumed"], ["is paused"])
    assert score == 0.0
    assert problems


def test_correctness_is_insensitive_to_thousands_separators() -> None:
    score, _ = correctness(answer_with(text="Revenue was 4830000 dollars."), ["4,830,000"], [])
    assert score == 1.0


def test_the_percentile_is_nearest_rank_and_rounds_up() -> None:
    """An interpolated p95 understates tail lag, which is the number this
    metric exists to police."""
    values = [float(i) for i in range(1, 21)]
    assert percentile(values, 0.95) == 19.0
    assert percentile(values, 0.5) == 10.0
    assert percentile([], 0.95) == 0.0


# -- the gate ---------------------------------------------------------------------- #


def test_the_gate_fails_a_system_that_scores_badly(settings: Settings) -> None:
    broken = {
        "freshness_accuracy": 0.1,
        "freshness_gain": 0.0,
        "contradiction_recall": 0.0,
        "staleness_flagging": 0.1,
        "correctness": 0.1,
        "faithfulness": 0.1,
        "answer_relevancy": 0.1,
        "citation_coverage": 0.1,
        "p95_ingest_lag_seconds": 900.0,
    }
    failures = []
    for metric, setting, direction in harness.GATES:
        threshold = getattr(settings.eval, setting)
        value = broken[metric]
        if (direction == "min" and value < threshold) or (direction == "max" and value > threshold):
            failures.append(metric)
    assert len(failures) == len(harness.GATES), "a gate that nothing can fail is not a gate"


def test_every_gated_metric_is_actually_produced(settings: Settings, service: LiveService) -> None:
    report = harness.run(service, settings)
    for metric, setting, _ in harness.GATES:
        assert metric in report.metrics, metric
        assert hasattr(settings.eval, setting), setting


def test_a_regression_against_an_impossible_baseline_is_detected(settings: Settings, service: LiveService) -> None:
    report = harness.run(service, settings, {"metrics": dict.fromkeys(harness.TRACKED, 1.0)})
    assert report.regressions
    assert not report.passed


def test_the_committed_baseline_still_matches_the_system(settings: Settings, service: LiveService) -> None:
    """The gate CI runs, run here too, so a change that breaks it fails in the
    developer's own test run rather than on someone else's pull request."""
    baseline = harness.load_baseline(settings.resolved_path(settings.eval.baseline_path))
    assert baseline is not None, "eval_baseline.json is not committed"
    report = harness.run(service, settings, baseline)
    assert report.passed, f"failures={report.failures} regressions={report.regressions}"


def test_the_eval_measures_real_ingestion_lag(settings: Settings, service: LiveService) -> None:
    """`p95_ingest_lag_seconds` is gated, so it has to come from actually
    ingesting rather than from a constant."""
    corpus, _examples = harness.load_golden(settings.resolved_path(settings.eval.golden_path))
    lags = harness.ingest_corpus(service, corpus)
    assert len(lags) == len(corpus)
    assert all(lag >= 0 for lag in lags)
