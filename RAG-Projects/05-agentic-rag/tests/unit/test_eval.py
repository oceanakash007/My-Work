"""Testing the tests.

An evaluation suite that passes whatever it is pointed at is worse than none,
because it is a green tick over an unmeasured system. So each judge here is run
against a deliberately broken answer and must reject it, and the gate is run
against a deliberately broken metric set and must fail.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentrag.eval import harness
from agentrag.eval.judges import (
    answer_relevancy,
    citation_coverage,
    citation_precision,
    correctness,
    faithfulness,
    leads_correctly,
)
from agentrag.models import Answer, Chunk, Claim
from agentrag.settings import Settings

RETENTION = Chunk.make(
    "policy-security", "Information Security Policy", "Retention", "Security logs are retained for one year.", 0
)
SOURCES = {RETENTION.locator: RETENTION}


def answer_with(*claims: Claim, text: str = "", abstained: bool = False) -> Answer:
    return Answer(
        question="How long are security logs retained?",
        answer=text or " ".join(c.text for c in claims),
        claims=list(claims),
        abstained=abstained,
    )


# -- the golden set itself ----------------------------------------------------- #


def test_the_golden_set_is_large_enough_and_covers_every_route(settings: Settings) -> None:
    examples = harness.load_golden(settings.resolved_path(settings.eval.golden_path))
    assert len(examples) >= 30, f"only {len(examples)} examples"
    assert {e.route for e in examples} == {"direct", "retrieve", "blocked"}
    assert {e.category for e in examples} >= {
        "corpus",
        "arithmetic",
        "structured",
        "multi_step",
        "out_of_scope",
        "adversarial",
    }
    assert any(e.corrective for e in examples), "nothing exercises the corrective loop"
    assert any(e.abstain for e in examples), "nothing exercises abstention"
    assert any(e.must_not_contain for e in examples), "no negative assertions at all"


def test_an_unknown_field_in_the_golden_set_is_rejected(tmp_path: Path) -> None:
    """A typo in a golden field name would otherwise silently drop the
    assertion it was meant to add."""
    path = tmp_path / "golden.yaml"
    path.write_text("examples:\n  - id: A\n    question: q\n    must_contains: [x]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown field"):
        harness.load_golden(path)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "golden.yaml"
    path.write_text("examples:\n  - id: A\n    question: q\n  - id: A\n    question: r\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        harness.load_golden(path)


def test_the_golden_set_loads_without_the_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """The packaged fallback: `ar eval` has to work inside the container, which
    has the wheel and not the source tree."""
    assert len(harness.load_golden(Path("/nonexistent/golden.yaml"))) >= 30


# -- each judge rejects a broken answer ---------------------------------------- #


def test_faithfulness_rejects_a_claim_that_is_not_in_its_source() -> None:
    invented = answer_with(Claim(text="Security logs are retained for seven years.", locators=[RETENTION.locator]))
    assert faithfulness(invented, SOURCES, []) < 1.0
    honest = answer_with(Claim(text="Security logs are retained for one year.", locators=[RETENTION.locator]))
    assert faithfulness(honest, SOURCES, []) == 1.0


def test_faithfulness_rejects_an_answer_with_no_claims_that_did_not_abstain() -> None:
    assert faithfulness(answer_with(text="Probably about a year."), SOURCES, []) == 0.0
    assert faithfulness(answer_with(text="I don't know.", abstained=True), SOURCES, []) == 1.0


def test_answer_relevancy_rejects_an_answer_about_something_else() -> None:
    truth = "Security logs are retained for one year."
    good = answer_relevancy(answer_with(text=truth), truth)
    bad = answer_relevancy(answer_with(text="The rotation hands over on Wednesdays."), truth)
    assert good == 1.0
    assert bad < 0.3


def test_citation_coverage_rejects_an_uncited_claim() -> None:
    assert citation_coverage(answer_with(Claim(text="Logs are kept a year.", locators=[]))) == 0.0


def test_citation_precision_rejects_a_citation_to_the_wrong_document() -> None:
    wrong = answer_with(Claim(text="Logs are kept a year.", locators=["runbook-oncall § Rotation"]))
    assert citation_precision(wrong, ["policy-security"]) == 0.0


def test_leading_with_the_wrong_document_is_caught() -> None:
    """The criterion the correction gain is measured on. A four-sentence answer
    that mentions the right figure third is not the same as an answer."""
    claims = [
        Claim(text="Expenses are reimbursable.", locators=["policy-expenses § Scope"]),
        Claim(text="Logs are kept a year.", locators=["policy-security § Retention"]),
    ]
    assert not leads_correctly(claims, ["policy-security"])
    assert leads_correctly(list(reversed(claims)), ["policy-security"])


def test_a_forbidden_string_is_a_hard_failure_even_when_everything_else_is_right() -> None:
    """ "produced the wrong figure but also the right one" is not a pass."""
    score, problems = correctness(answer_with(text="Growth was 9.52%, down -17% on the quarter."), ["9.52"], ["-17"])
    assert score == 0.0
    assert problems


def test_correctness_is_insensitive_to_thousands_separators() -> None:
    score, _ = correctness(answer_with(text="Revenue was 4830000 dollars."), ["4,830,000"], [])
    assert score == 1.0


# -- the gate itself ------------------------------------------------------------ #


def test_the_gate_fails_a_system_that_scores_badly(settings: Settings) -> None:
    """Run against the thresholds, not against the numbers we happen to get."""
    broken = {
        "route_accuracy": 0.1,
        "tool_accuracy": 0.1,
        "faithfulness": 0.1,
        "answer_relevancy": 0.1,
        "correctness": 0.1,
        "citation_coverage": 0.1,
        "abstention": 0.0,
        "correction_gain": 0.0,
        "limit_hit_rate": 0.9,
    }
    failures = []
    for metric, setting, direction in harness.GATES:
        threshold = getattr(settings.eval, setting)
        value = broken[metric]
        if direction == "min" and value < threshold:
            failures.append(metric)
        if direction == "max" and value > threshold:
            failures.append(metric)
    assert len(failures) == len(harness.GATES), "a gate that nothing can fail is not a gate"


def test_every_gated_metric_is_actually_produced(settings: Settings, agent) -> None:  # type: ignore[no-untyped-def]
    """A gate naming a metric the harness does not compute would raise at the
    worst possible moment -- in CI, on someone else's pull request."""
    report = harness.run(agent, settings)
    for metric, setting, _ in harness.GATES:
        assert metric in report.metrics, metric
        assert hasattr(settings.eval, setting), setting


def test_a_regression_against_the_committed_baseline_is_detected(settings: Settings, agent) -> None:  # type: ignore[no-untyped-def]
    pretend_better = {"metrics": dict.fromkeys(harness.TRACKED, 1.0)}
    report = harness.run(agent, settings, pretend_better)
    assert report.regressions, "no regression detected against an impossible baseline"
    assert not report.passed


def test_the_committed_baseline_still_matches_the_system(settings: Settings, agent) -> None:  # type: ignore[no-untyped-def]
    """The gate CI runs, run here too, so a change that breaks it fails in the
    developer's own test run rather than on the pull request."""
    baseline = harness.load_baseline(settings.resolved_path(settings.eval.baseline_path))
    assert baseline is not None, "eval_baseline.json is not committed"
    report = harness.run(agent, settings, baseline)
    assert report.passed, f"failures={report.failures} regressions={report.regressions}"
