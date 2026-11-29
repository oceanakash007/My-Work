"""The batch decision: ship this dataset, hold it, or reject it.

The gates, in order, and the order is load-bearing — each one exists because the next cannot
be trusted before it has passed.

1. **One guideline version.** Annotations from two versions are answers to two different
   questions, and agreement across the edit measures the edit. Refused, not reported.
2. **Coverage.** A corpus where a third of items have one annotation has no measured agreement
   on that third, whatever the coefficient over the rest says.
3. **Suspended annotators.** Their annotations are removed *before* the coefficient is
   computed, not after the decision. A spammer inflates agreement whenever they happen to
   straight-line the majority class, which on imbalanced data is most of the time.
4. **Chance-corrected agreement, with an interval.** The floor applies to the interval's lower
   bound, because a point estimate of 0.71 whose interval is [0.52, 0.86] has not demonstrated
   0.667.
5. **Unresolved share.** A large share is the signal that the *guideline* is ambiguous. It is
   not zero-tolerance: forcing a label onto every contested item is the failure that
   `Resolution.UNRESOLVED` exists to prevent.

`REJECT` and `HOLD` are different verdicts on purpose. `HOLD` means "not enough evidence yet,
add items or annotations" — more work of the same kind fixes it. `REJECT` means "this batch is
not fixable by adding more of it": the annotators disagree beyond chance, or a honeypot
failure means somebody was not doing the task. A pipeline with one failure verdict sends both
cases to the same person, who then adds annotations to a batch whose guideline is broken.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence

from labelq.adjudicate import AdjudicationError, assert_one_guideline, gold_labels, group_by_item
from labelq.agreement import (
    AgreementError,
    AgreementResult,
    Metric,
    bootstrap_interval,
    krippendorff_alpha,
    raw_agreement,
)
from labelq.logging_setup import get_logger
from labelq.models import (
    Annotation,
    AnnotatorScore,
    BatchReport,
    GoldLabel,
    Item,
    LabelSchema,
    Reason,
    Verdict,
)
from labelq.quality import reliability_weights, score_annotators, unresolved_share
from labelq.settings import Settings
from labelq.telemetry import (
    ADJUDICATION_SECONDS,
    AGREEMENT,
    AGREEMENT_LOWER,
    BATCHES,
    GOLD_LABELS,
    SUSPENSIONS,
)

log = get_logger(__name__)

HIGH_BIAS_INDEX = 0.15
"""Above this, one annotator's label distribution is far enough from the pool that the
disagreement is systematic rather than noisy -- and the two need opposite responses. Healthy
batches in this repository's own fixtures sit near 0.02; a single annotator applying a different
reading of one rule takes it past 0.25."""


def _bias_hint(bias_index: float) -> str:
    """Point at the bias diagnosis when the numbers support it.

    Without this, the interval message reads "the remedy is more items" on a batch whose real
    problem is one annotator applying a different reading of one rule -- and the operator adds
    items for a week and the coefficient does not move.
    """
    if bias_index <= HIGH_BIAS_INDEX:
        return ""
    return (
        f" Before adding either, look at the bias index: {bias_index:.2f} against about 0.02 in a "
        "healthy batch means at least one annotator is systematically using the labels "
        "differently. `lq annotators` names them and `lq batch --exclude <name>` tests it. If it "
        "is one person applying a consistent reading, the guideline means two things and editing "
        "it is the fix -- more items and more training will not move this number."
    )


def to_units(annotations: Sequence[Annotation]) -> list[dict[str, str]]:
    """Annotations as agreement units: one dict per item, annotator -> label.

    The shape the coefficients take, and the reason they can express missing data: an item
    annotated by three people is a three-entry dict, an item annotated by one is a one-entry
    dict that the coefficient counts and excludes.
    """
    grouped = group_by_item(annotations)
    return [
        {annotation.annotator: annotation.label for annotation in item_annotations}
        for _, item_annotations in sorted(grouped.items())
    ]


class Pipeline:
    """Aggregation, scoring and the batch verdict, in one object.

    Every entry point — the CLI, the API, the eval harness, the tests — goes through this.
    Not tidiness: a harness that reassembles its own aggregation is a harness that can report
    a green gate while the served path is broken, and the failure is invisible because both
    halves were written by the same person on the same afternoon.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    # -- agreement ------------------------------------------------------------------ #

    def agreement(
        self, annotations: Sequence[Annotation], schema: LabelSchema
    ) -> tuple[AgreementResult, tuple[float, float] | None]:
        """Alpha, and its bootstrap interval when the batch can support one."""
        units = to_units(annotations)
        metric = Metric.ORDINAL if schema.ordinal else Metric.NOMINAL
        order = schema.labels if schema.ordinal else None
        result = krippendorff_alpha(units, metric, order)
        interval: tuple[float, float] | None = None
        if self.settings.quality.require_interval:
            try:
                interval = bootstrap_interval(
                    units,
                    metric,
                    order,
                    confidence=self.settings.quality.interval_confidence,
                    resamples=self.settings.quality.bootstrap_resamples,
                )
            except AgreementError as exc:
                # An interval that cannot be computed is reported as absent rather than as
                # (0, 1). A pipeline that substitutes a maximally wide interval here will hold
                # every batch and nobody will know why.
                log.warning("interval_unavailable", error=str(exc)[:200])
        return result, interval

    # -- the whole batch ------------------------------------------------------------ #

    def run(
        self,
        annotations: Sequence[Annotation],
        items: Mapping[str, Item],
        schema: LabelSchema,
        guideline: str | None = None,
        exclude: Sequence[str] = (),
    ) -> tuple[BatchReport, dict[str, GoldLabel]]:
        """Score a batch and decide. Returns the report and the gold labels it produced.

        `exclude` drops named annotators before anything is computed -- a what-if, and the most
        useful one there is: "is this one person the reason we are under the floor?" It is
        recorded on the report, because the same flag is also the easiest way to make a failing
        batch pass, and a shipped batch that had somebody removed by hand must say so.
        """
        started = time.perf_counter()
        quality = self.settings.quality
        excluded_by_hand = tuple(sorted(set(exclude)))
        if excluded_by_hand:
            annotations = [a for a in annotations if a.annotator not in set(excluded_by_hand)]
            log.warning("annotators_excluded_by_hand", annotators=list(excluded_by_hand))

        if not annotations:
            return (
                self._verdict(
                    Verdict.REJECT,
                    Reason.COVERAGE_TOO_LOW,
                    "no annotations in this batch",
                    schema=schema,
                    excluded_by_hand=excluded_by_hand,
                ),
                {},
            )

        try:
            version = assert_one_guideline(annotations)
        except AdjudicationError as exc:
            return (
                self._verdict(
                    Verdict.REJECT,
                    Reason.GUIDELINE_MIXED,
                    str(exc),
                    schema=schema,
                    excluded_by_hand=excluded_by_hand,
                ),
                {},
            )
        if guideline is not None and guideline != version:
            return (
                self._verdict(
                    Verdict.REJECT,
                    Reason.GUIDELINE_MIXED,
                    f"asked for guideline {guideline!r}, the annotations cite {version!r}",
                    schema=schema,
                    excluded_by_hand=excluded_by_hand,
                ),
                {},
            )

        scores = score_annotators(annotations, items, quality, self.settings.spam)
        suspended = tuple(score.annotator for score in scores if score.suspended)
        for score in scores:
            if score.suspended:
                for flag in score.flags:
                    SUSPENSIONS.labels(flag=flag).inc()

        # Suspended annotators are removed *before* the coefficient is computed. A spammer who
        # straight-lines the majority class agrees with everybody on an imbalanced corpus, so
        # leaving them in until after the decision means the number that passed the gate was
        # partly produced by the person who was not doing the task.
        kept = [a for a in annotations if a.annotator not in suspended]
        if not kept:
            return (
                self._verdict(
                    Verdict.REJECT,
                    Reason.ANNOTATOR_SUSPENDED,
                    f"every annotator was suspended: {list(suspended)}",
                    schema=schema,
                    scores=scores,
                    suspended=suspended,
                    excluded_by_hand=excluded_by_hand,
                ),
                {},
            )

        covered = sum(
            1 for unit in group_by_item(kept).values() if len(unit) >= quality.min_annotations_per_item
        )
        item_count = len(group_by_item(kept))
        coverage = 0.0 if item_count == 0 else covered / item_count

        weights = reliability_weights(scores) if quality.weighted_vote else None
        gold = gold_labels(kept, quality, weights)
        for label in gold.values():
            GOLD_LABELS.labels(resolution=label.resolution.value).inc()

        try:
            result, interval = self.agreement(kept, schema)
        except AgreementError as exc:
            reason = (
                Reason.SINGLE_CLASS
                if "one class" in str(exc) or "single label" in str(exc)
                else Reason.COVERAGE_TOO_LOW
            )
            return (
                self._verdict(
                    Verdict.REJECT,
                    reason,
                    str(exc),
                    schema=schema,
                    scores=scores,
                    suspended=suspended,
                    items=item_count,
                    annotations=len(kept),
                    coverage=coverage,
                    gold=gold,
                    excluded_by_hand=excluded_by_hand,
                ),
                gold,
            )

        AGREEMENT.labels(task=schema.name).set(result.coefficient)
        if interval is not None:
            AGREEMENT_LOWER.labels(task=schema.name).set(interval[0])
        ADJUDICATION_SECONDS.labels(task=schema.name).observe(time.perf_counter() - started)

        raw = raw_agreement(to_units(kept))

        def report(verdict: Verdict, reason: Reason, detail: str) -> BatchReport:
            """Every verdict below carries the same evidence, so it is bound once here.

            A dict splatted into `_verdict` would do the same thing and would let a typo in a
            key through, on the path where the evidence for a decision is assembled."""
            return self._verdict(
                verdict,
                reason,
                detail,
                schema=schema,
                scores=scores,
                suspended=suspended,
                items=item_count,
                annotations=len(kept),
                coverage=coverage,
                gold=gold,
                result=result,
                interval=interval,
                raw=raw,
                guideline=version,
                excluded_by_hand=excluded_by_hand,
            )

        if any("failed_honeypots" in score.flags for score in scores):
            # An absolute failure, so the batch is rejected rather than held: somebody was not
            # doing the task, and the remedy is re-annotation by somebody who is, not more
            # annotations from the same pool.
            return (
                report(
                    Verdict.REJECT,
                    Reason.HONEYPOT_FAILURES,
                    f"failed honeypots: {list(suspended)}. Their annotations were excluded, and a "
                    "batch that needed excluding is a batch to re-annotate rather than to ship.",
                ),
                gold,
            )

        if coverage < quality.min_coverage:
            return (
                report(
                    Verdict.HOLD,
                    Reason.COVERAGE_TOO_LOW,
                    f"{coverage:.1%} of items have {quality.min_annotations_per_item} or more "
                    f"annotations, below the required {quality.min_coverage:.1%}. Items with fewer "
                    "have no measured agreement, whatever the coefficient over the rest says.",
                ),
                gold,
            )

        if result.coefficient < quality.min_alpha:
            return (
                report(
                    Verdict.REJECT,
                    Reason.AGREEMENT_BELOW_FLOOR,
                    f"alpha {result.coefficient:.3f} is below the floor {quality.min_alpha:.3f} "
                    f"(raw agreement {raw:.1%}, prevalence index "
                    f"{result.prevalence_index:.2f}, bias index {result.bias_index:.2f}). "
                    "More annotations of the same kind will not fix this: either the guideline is "
                    "ambiguous or the annotators are not applying it the same way."
                    + _bias_hint(result.bias_index),
                ),
                gold,
            )

        if quality.require_interval and interval is not None and interval[0] < quality.min_alpha:
            return (
                report(
                    Verdict.HOLD,
                    Reason.INTERVAL_TOO_WIDE,
                    f"alpha {result.coefficient:.3f} clears the floor but its "
                    f"{quality.interval_confidence:.0%} interval is "
                    f"[{interval[0]:.3f}, {interval[1]:.3f}], whose lower bound does not. "
                    f"{result.units} items is not enough evidence for this claim -- the remedy is "
                    "more items, not better annotators." + _bias_hint(result.bias_index),
                ),
                gold,
            )

        share = unresolved_share(gold)
        if share > quality.max_unresolved_share:
            return (
                report(
                    Verdict.HOLD,
                    Reason.TOO_MANY_UNRESOLVED,
                    f"{share:.1%} of items could not be resolved, above the "
                    f"{quality.max_unresolved_share:.1%} allowed. Work `lq queue` in order: a "
                    "cluster of unresolved items is usually one ambiguous rule, not many hard "
                    "items.",
                ),
                gold,
            )

        return (
            report(
                Verdict.SHIP,
                Reason.OK,
                f"alpha {result.coefficient:.3f}"
                + ("" if interval is None else f" [{interval[0]:.3f}, {interval[1]:.3f}]")
                + f" over {result.units} items and {result.annotators} annotators; "
                f"{sum(1 for label in gold.values() if label.resolved)} of {len(gold)} items "
                f"resolved. Raw agreement was {raw:.1%} -- quoted next to the corrected "
                "figure, because the gap is the whole point.",
            ),
            gold,
        )

    # -- reporting ------------------------------------------------------------------ #

    def _verdict(
        self,
        verdict: Verdict,
        reason: Reason,
        detail: str,
        *,
        schema: LabelSchema,
        scores: Sequence[AnnotatorScore] = (),
        suspended: tuple[str, ...] = (),
        items: int = 0,
        annotations: int = 0,
        coverage: float = 0.0,
        gold: Mapping[str, GoldLabel] | None = None,
        result: AgreementResult | None = None,
        interval: tuple[float, float] | None = None,
        raw: float = 0.0,
        guideline: str = "",
        excluded_by_hand: tuple[str, ...] = (),
    ) -> BatchReport:
        gold = gold or {}
        resolved = sum(1 for label in gold.values() if label.resolved)
        BATCHES.labels(verdict=verdict.value, reason=reason.value).inc()
        report = BatchReport(
            verdict=verdict,
            reason=reason,
            detail=detail,
            task=schema.name,
            guideline=guideline,
            items=items,
            annotations=annotations,
            resolved=resolved,
            unresolved=len(gold) - resolved,
            coverage=coverage,
            agreement={} if result is None else result.dump(),
            interval=interval,
            raw_agreement=raw,
            scores=list(scores),
            suspended=suspended,
            excluded_by_hand=excluded_by_hand,
        )
        log.info(
            "batch_decided",
            verdict=verdict.value,
            reason=reason.value,
            task=schema.name,
            items=items,
            alpha=None if result is None else round(result.coefficient, 4),
        )
        return report
