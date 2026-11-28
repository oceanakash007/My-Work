"""Break one property at a time, and check that the gate fails *and names the right metric*.

This file is the reason to believe the gate. A suite of passing tests says the code does what it
does; an ablation says the gate would notice if it stopped. Every entry here disables exactly one
mechanism the repository argues for and asserts which metric goes red — because a gate that fails
for the wrong reason will pass for the wrong reason later.

Most of the defects listed in `CHANGELOG.md` were found by writing one of these, not by reading the
code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from labelq import agreement as agreement_module
from labelq import quality as quality_module
from labelq.agreement import AgreementResult, Metric, krippendorff_alpha, raw_agreement
from labelq.eval.harness import off_threshold, run_eval
from labelq.models import Annotation, Item
from labelq.service import LabelService
from labelq.settings import AuthSettings, QualitySettings, Settings, SpamSettings, build_settings

pytestmark = pytest.mark.slow


@pytest.fixture
def service() -> LabelService:
    return LabelService(build_settings("test"))


def test_the_gate_passes_as_shipped(service: LabelService) -> None:
    """The control. Every ablation below is only meaningful against a green baseline."""
    result = run_eval(service)
    assert result.passed, result.render()
    assert result.cases >= 30, "the standard is at least thirty golden examples"
    assert not off_threshold(result)


def test_removing_the_chance_correction_is_caught(
    service: LabelService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replace alpha with raw agreement — the mistake the whole repository is about."""

    def uncorrected(
        units: Sequence[Mapping[Any, str]],
        metric: Metric = Metric.NOMINAL,
        label_order: Sequence[str] | None = None,
    ) -> AgreementResult:
        raw = raw_agreement(units)
        return AgreementResult(
            coefficient=raw,
            observed=raw,
            expected=0.0,
            units=len([unit for unit in units if len(unit) >= 2]),
            pairings=0,
            annotators=2,
            metric=metric,
            prevalence_index=0.0,
            bias_index=0.0,
        )

    monkeypatch.setattr(agreement_module, "krippendorff_alpha", uncorrected)
    monkeypatch.setattr("labelq.eval.harness.krippendorff_alpha", uncorrected)
    result = run_eval(service)
    assert not result.passed
    assert "coefficient_accuracy" in off_threshold(result)
    failures = " ".join(failure["case"] for failure in result.failures)
    assert "independent_coding_imbalanced_ninetyfive" in failures, (
        "the case that must catch this is the one where two annotators guess on lopsided data"
    )


def test_removing_the_interval_gate_is_caught_by_the_unit_suite_not_the_metrics(
    service: LabelService,
) -> None:
    """Honest bookkeeping: the golden set does *not* gate the interval, and this says so.

    The boundary regime — point estimate above the floor, interval's lower bound below — is
    inherently knife-edge for a random construction, so pinning a golden case to it would make the
    gate flaky. The behaviour is pinned deterministically in
    `tests/unit/test_pipeline_gates.py::test_a_small_batch_holds_on_the_interval_rather_than_shipping`
    instead, and `prod` refuses to start with the interval off.

    What this test asserts is that the arrangement is *deliberate*: turning the interval off must
    leave the gate green, so that nobody reads a green gate as evidence the interval is covered.
    """
    service.settings.quality.require_interval = False
    result = run_eval(service)
    assert result.passed, (
        "if this starts failing, a golden case has begun to depend on the interval. That is an "
        "improvement -- move the note in this test rather than deleting the case."
    )
    with pytest.raises(ValueError, match="require_interval is off"):
        Settings(
            env="prod",
            quality=QualitySettings(require_interval=False),
            auth=AuthSettings(jwt_secret="a-real-secret-not-the-default"),  # noqa: S106
        )


def test_making_the_annotator_score_circular_is_caught(
    service: LabelService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Score annotators against gold that includes their own vote."""
    from labelq.adjudicate import gold_labels

    def circular_gold(
        annotations: Sequence[Annotation],
        settings: QualitySettings,
        weights: Mapping[str, float] | None = None,
    ) -> dict[str, dict[str, Any]]:
        shared = gold_labels(annotations, settings, weights)
        return {annotator: dict(shared) for annotator in {annotation.annotator for annotation in annotations}}

    monkeypatch.setattr(quality_module, "leave_one_out_gold", circular_gold)
    result = run_eval(service)
    assert not result.passed
    off = off_threshold(result)
    assert "circularity_detection" in off, off
    assert "verdict_accuracy" in off, (
        "and batch verdicts move too, because the scores feed the suspension decisions that decide "
        "whose annotations are counted"
    )
    # Worth recording what this ablation does *not* break: a colluding pair outnumbered 3-2 is
    # still caught, because even their circular score is near zero. Collusion becomes invisible
    # only when the pair is a large enough share of the majority -- which is why
    # `colluding_half_the_pool` is in the golden set.


def test_removing_the_chance_correction_from_the_annotator_score_is_caught(
    service: LabelService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use raw agreement-with-consensus instead of the corrected coefficient.

    This is the annotator-level version of the repository's argument, and the case that catches it
    is the straight-liner: answering `question` for everything agrees with the consensus about 62%
    of the time on this mix, which passes a raw threshold and measures nothing.
    """

    def uncorrected(own: Sequence[str], consensus: Sequence[str]) -> float:
        return 0.0

    monkeypatch.setattr(quality_module, "chance_agreement", uncorrected)
    result = run_eval(service)
    assert not result.passed
    off = off_threshold(result)
    assert "circularity_detection" in off or "spam_detection" in off, off


def test_suspending_on_a_single_signal_is_caught(
    service: LabelService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Suspend anybody who is unusually fast. Catches the straight-liner, and the best annotator."""

    def single_signal(flags: Sequence[str]) -> bool:
        return "unusually_fast" in flags or "failed_honeypots" in flags

    monkeypatch.setattr(quality_module, "_should_suspend", single_signal)
    result = run_eval(service)
    assert not result.passed
    assert "false_suspension_rate" in off_threshold(result), (
        "`hal` is four times faster than the median and the most accurate annotator in the batch; "
        "the false-suspension metric exists to make removing them cost something"
    )


def test_suspending_the_annotator_who_disputes_the_consensus_is_caught(
    service: LabelService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ignore the honeypot record when corrected agreement is at or below chance.

    That rule catches every colluder — and also fires the one person who read the guideline
    properly on a batch where everybody else is wrong together.
    """
    original = quality_module._flags

    def without_the_dispute_escape(**kwargs: Any) -> tuple[str, ...]:
        flags = original(**kwargs)
        return tuple("no_signal" if flag == "consensus_disputed" else flag for flag in flags)

    monkeypatch.setattr(quality_module, "_flags", without_the_dispute_escape)
    result = run_eval(service)
    assert not result.passed
    off = off_threshold(result)
    assert "false_suspension_rate" in off, off
    failures = " ".join(failure["case"] for failure in result.failures)
    assert "disputes_a_wrong_consensus" in failures


def test_pooling_guideline_versions_is_caught(service: LabelService) -> None:
    """The refusal is what protects every coefficient in the system.

    Asserted against the committed corpus rather than the golden set, because the corpus is the one
    that actually contains two versions -- and the point of the refusal is that a real annotation
    log accumulates them without anybody deciding to.
    """
    from labelq.adjudicate import AdjudicationError

    annotations = service.log.for_task("triage", service.corpus)
    versions = {annotation.guideline for annotation in annotations}
    assert len(versions) > 1, "the corpus is supposed to contain a mid-project guideline edit"
    report, _ = service.pipeline.run(annotations, service.corpus.items, service.corpus.schema_for("triage"))
    assert report.verdict.value == "reject"
    assert report.reason.value == "guideline_mixed"
    from labelq.adjudicate import assert_one_guideline

    with pytest.raises(AdjudicationError, match="span guideline versions"):
        assert_one_guideline(annotations)


def test_letting_the_honeypot_answers_into_the_payload_is_caught(service: LabelService) -> None:
    service.settings.redaction.hide_honeypot_answers = False
    result = run_eval(service)
    assert not result.passed
    assert "redaction" in off_threshold(result)
    failures = " ".join(failure["case"] for failure in result.failures)
    assert "honeypot_answers_are_not_in_the_payload" in failures


def test_turning_off_pii_redaction_is_caught(service: LabelService, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("labelq.eval.harness.redact", lambda text: text)
    result = run_eval(service)
    assert not result.passed
    assert "redaction" in off_threshold(result)


def test_a_redactor_that_eats_every_digit_is_also_caught(
    service: LabelService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other direction, which a leak-only suite converges on.

    A redactor that deletes every number passes every `must_not_contain` assertion and leaves an
    item nobody can triage -- "invoice [n] was charged [n] times" is a paid annotation that
    produces noise.
    """
    import re

    monkeypatch.setattr("labelq.eval.harness.redact", lambda text: re.sub(r"\d", "#", text))
    result = run_eval(service)
    assert not result.passed
    failures = " ".join(failure["case"] for failure in result.failures)
    assert "ordinary_numbers_survive" in failures


def test_lowering_the_majority_threshold_resolves_pluralities_but_never_ties() -> None:
    """What the support threshold is worth, and what it cannot be talked into.

    Lowering `min_majority_support` towards a plurality makes a batch look *better*: fewer
    unresolved items, a higher resolved count, the same annotations. That is the direction the
    incentive points, which is why the number lives in a config file with a comment on it.

    A tie is the exception and stays unresolved at any threshold, because a tie-break is not
    evidence at any threshold. That is asserted here rather than left to be discovered: it is the
    one place where turning the dial down does not buy a nicer-looking dataset, and somebody will
    eventually try.
    """
    from labelq.adjudicate import adjudicate_item

    settings = build_settings("test")
    settings.quality.min_majority_support = 0.67  # the production value
    # Three of five: a real majority, and short of two thirds.
    plurality = [
        Annotation(item_id="i1", annotator=who, label="spam", guideline="v1")
        for who in ("ana", "ben", "cara")
    ] + [
        Annotation(item_id="i1", annotator="dev", label="question", guideline="v1"),
        Annotation(item_id="i1", annotator="eli", label="complaint", guideline="v1"),
    ]
    # Two each way plus a third opinion: tied at the top, whatever the threshold says.
    tie = [
        Annotation(item_id="i2", annotator="ana", label="spam", guideline="v1"),
        Annotation(item_id="i2", annotator="ben", label="spam", guideline="v1"),
        Annotation(item_id="i2", annotator="cara", label="question", guideline="v1"),
        Annotation(item_id="i2", annotator="dev", label="question", guideline="v1"),
        Annotation(item_id="i2", annotator="eli", label="complaint", guideline="v1"),
    ]
    assert adjudicate_item(plurality, settings.quality).label is None, "60% is below the 67% floor"
    assert adjudicate_item(tie, settings.quality).label is None

    settings.quality.min_majority_support = 0.51
    assert adjudicate_item(plurality, settings.quality).label == "spam", "the dial does move this"
    assert adjudicate_item(tie, settings.quality).label is None, "and it does not move this"


def test_a_straight_liner_left_in_inflates_the_coefficient(service: LabelService) -> None:
    """Why suspension happens before the coefficient is computed, measured on the real corpus."""
    annotations = [
        annotation
        for annotation in service.log.for_task("triage", service.corpus)
        if annotation.guideline == "v1"
    ]
    units_with = [{a.annotator: a.label for a in group} for group in _grouped(annotations).values()]
    kept = [a for a in annotations if a.annotator not in {"eli", "fay", "gus"}]
    units_without = [{a.annotator: a.label for a in group} for group in _grouped(kept).values()]
    with_spammers = raw_agreement(units_with)
    without_spammers = raw_agreement(units_without)
    assert with_spammers < without_spammers, "raw agreement does go down -- but look at the reason"
    alpha_with = krippendorff_alpha(units_with).coefficient
    alpha_without = krippendorff_alpha(units_without).coefficient
    assert alpha_without - alpha_with > 0.2, (
        "the corrected coefficient moves much further than the raw figure, because the spammers' "
        "labels were mostly the majority class and raw agreement counts those as agreement"
    )


def _grouped(annotations: Sequence[Annotation]) -> dict[str, list[Annotation]]:
    out: dict[str, list[Annotation]] = {}
    for annotation in annotations:
        out.setdefault(annotation.item_id, []).append(annotation)
    return out


def test_scoring_an_annotator_with_too_few_items_is_declined_rather_than_guessed() -> None:
    """A 40% honeypot score on five honeypots is one unlucky item from 60%."""
    settings = build_settings("test")
    items = {
        "i1": Item(item_id="i1", text="t", task="triage", honeypot="spam"),
        "i2": Item(item_id="i2", text="t", task="triage"),
    }
    annotations = [
        Annotation(item_id="i1", annotator="new", label="question", guideline="v1", seconds=1.0),
        Annotation(item_id="i1", annotator="ana", label="spam", guideline="v1", seconds=10.0),
        Annotation(item_id="i1", annotator="ben", label="spam", guideline="v1", seconds=10.0),
        Annotation(item_id="i2", annotator="new", label="question", guideline="v1", seconds=1.0),
        Annotation(item_id="i2", annotator="ana", label="question", guideline="v1", seconds=10.0),
        Annotation(item_id="i2", annotator="ben", label="question", guideline="v1", seconds=10.0),
    ]
    scores = {
        score.annotator: score
        for score in quality_module.score_annotators(annotations, items, settings.quality, SpamSettings())
    }
    assert scores["new"].flags == ("too_few_items_to_judge",)
    assert not scores["new"].suspended
