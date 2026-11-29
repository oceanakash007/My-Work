"""Agreement, corrected for chance. This file is the reason the repository exists.

## The mistake

    agreement = matches / comparisons
    if agreement > 0.8: ship_the_dataset()

Raw percent agreement is the number every annotation tool reports and every dataset card
quotes, and on imbalanced data it is mostly a measurement of the imbalance.

Take a task where 95% of items are negative -- abuse detection, fraud review, adverse-event
extraction, almost any real labelling job. Two annotators who *ignore the item entirely* and
guess "negative" 95% of the time agree with each other about 90.5% of the time
(0.95 x 0.95 + 0.05 x 0.05). Both could be asleep. `scripts/prevalence_demo.py` measures it:
raw agreement 0.90, Krippendorff's alpha 0.00, and the naive rule ships the dataset.

## The correction

Chance-corrected coefficients subtract the agreement you would expect from the marginal
label frequencies alone:

    coefficient = (observed - expected) / (1 - expected)

Zero means "no better than coding at random with these label frequencies". One means
perfect. Negative means systematically worse than chance, which happens and usually means
two annotators read the guideline in opposite directions.

Three coefficients live here, and the differences between them matter:

* `cohen_kappa` -- exactly two annotators, both labelling every item. Expected agreement
  uses each annotator's *own* marginal distribution, so it charges an annotator for their
  personal bias.
* `scott_pi` -- two annotators, expected agreement from the *pooled* marginals. Differs
  from kappa exactly when the two annotators have different label distributions, and the
  difference is `bias_index`.
* `krippendorff_alpha` -- any number of annotators, **missing data allowed**, and any
  distance metric. This is the one to report. Real annotation is not a rectangle: three
  people label item 1, two label item 2, one quits halfway through. Kappa cannot express
  that, so a codebase built on kappa quietly drops the items that are not fully covered --
  which are exactly the hard ones.

## The paradoxes, stated rather than hidden

A chance-corrected coefficient is not a drop-in replacement for a percentage, and treating
it as one produces a different confident mistake.

**The prevalence paradox.** With 95% of items in one class, alpha punishes the imbalance so
hard that genuinely careful annotators score poorly. High agreement with a low coefficient
can mean "the annotators are guessing" or "the task is imbalanced and this coefficient has
little room to work with", and the two need different responses -- retrain the annotators,
or resample the pool. `prevalence_index` is reported alongside so the reader can tell which
they are looking at.

**The bias paradox.** Two annotators who disagree about where the threshold sits, but agree
about the ordering, can produce a low kappa and a high Scott's pi. `bias_index` is the
difference, and a large one is a guideline problem, not an annotator problem.

**A point estimate from fifty items is noise.** `bootstrap_interval` resamples *items* (not
annotations -- the annotations within an item are not independent) to put an interval around
the coefficient. A dataset shipped on `alpha = 0.71` whose 95% interval is [0.52, 0.86] was
shipped on a number that does not support the decision.

## Ordinal labels

`severity: none < mild < severe` is not three unrelated categories. Nominal alpha charges
"none vs severe" and "mild vs severe" the same, which understates agreement on ordered
scales and has sent more than one team into a pointless retraining cycle. Pass
`Metric.ORDINAL` and the distance between categories is the squared difference of their
ranks. It is a different question, so it is a different argument -- not a default.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from itertools import combinations
from typing import NamedTuple

Label = str
Unit = Mapping[str, Label]
"""One item's annotations: annotator id -> label. Absences are absences, not a class.

The key is `str` rather than `Hashable`. The generality was speculative and it cost something real:
`Mapping` is invariant in its key type, so a plain `dict[str, str]` -- which is what every caller
builds -- is not assignable to `Mapping[Hashable, str]`, and every call site needed a cast."""


class Metric(StrEnum):
    """How far apart two labels are.

    The choice changes the number, so it is recorded on every result rather than assumed.
    """

    NOMINAL = "nominal"
    """Different is different. The right default, and wrong for an ordered scale."""

    ORDINAL = "ordinal"
    """Squared rank distance. `none` vs `severe` costs more than `mild` vs `severe`."""


class AgreementResult(NamedTuple):
    """A coefficient and everything needed to argue with it."""

    coefficient: float
    observed: float
    expected: float
    units: int
    """Items with at least two annotations. Items with one cannot show agreement and are
    excluded from the coefficient -- and counted, because a corpus where most items have a
    single annotation has no measured agreement at all, whatever the number says."""
    pairings: int
    annotators: int
    metric: Metric
    prevalence_index: float
    bias_index: float

    def dump(self) -> dict[str, float | int | str]:
        return {
            "coefficient": round(self.coefficient, 6),
            "observed": round(self.observed, 6),
            "expected": round(self.expected, 6),
            "units": self.units,
            "pairings": self.pairings,
            "annotators": self.annotators,
            "metric": self.metric.value,
            "prevalence_index": round(self.prevalence_index, 6),
            "bias_index": round(self.bias_index, 6),
        }


class AgreementError(ValueError):
    """The data cannot support the coefficient that was asked for.

    Raised rather than returning 0.0 or NaN. A pipeline that returns a number for
    "everybody labelled everything the same way" will have that number read as agreement,
    and a single-class corpus is the case where every coefficient is undefined.
    """


def _ordinal_ranks(labels: Sequence[Label]) -> dict[Label, int]:
    return {label: index for index, label in enumerate(labels)}


def _distance(first: Label, second: Label, metric: Metric, ranks: Mapping[Label, int] | None) -> float:
    if metric is Metric.NOMINAL:
        return 0.0 if first == second else 1.0
    if ranks is None:
        raise AgreementError(
            "ordinal agreement needs the label order. Pass `label_order=(...)`: the order of "
            "an ordinal scale is a fact about the task, and inferring it from the data (say, "
            "alphabetically) would silently score `mild < none < severe`."
        )
    if first not in ranks or second not in ranks:
        unknown = first if first not in ranks else second
        raise AgreementError(
            f"{unknown!r} is not in the declared label order {tuple(ranks)}. A label outside "
            "the scale is a schema violation, not a distant category."
        )
    span = max(len(ranks) - 1, 1)
    return float((ranks[first] - ranks[second]) ** 2) / float(span**2)


def _usable_units(units: Iterable[Unit]) -> list[Unit]:
    return [unit for unit in units if len(unit) >= 2]


def krippendorff_alpha(
    units: Sequence[Unit],
    metric: Metric = Metric.NOMINAL,
    label_order: Sequence[Label] | None = None,
) -> AgreementResult:
    """Krippendorff's alpha. Any number of annotators, missing data allowed.

    Computed from the coincidence of *pairs within each item*, which is what makes missing
    data expressible: an item with three annotations contributes three pairs, an item with
    two contributes one, and an item with one contributes nothing and is counted separately.
    Every pair is weighted by 1/(m_u - 1) where m_u is that item's number of annotations, so
    a heavily annotated item does not quietly dominate the estimate.

    The implementation is the pairwise form rather than the coincidence-matrix form because
    the pairwise form makes the weighting visible, and the weighting is where a
    reimplementation goes wrong.
    """
    usable = _usable_units(units)
    if not usable:
        raise AgreementError(
            "no item has two or more annotations, so there is no agreement to measure. "
            "This is the state a pipeline is in before adjudication, and reporting 0.0 for "
            "it would be read as 'the annotators disagree'."
        )
    ranks = _ordinal_ranks(tuple(label_order)) if label_order is not None else None

    # Observed disagreement: the mean pairwise distance within items, with each item's
    # pairs weighted by 1/(m_u - 1).
    observed_numerator = 0.0
    total_weight = 0.0
    pairings = 0
    all_labels: Counter[Label] = Counter()
    annotators: set[str] = set()

    for unit in usable:
        values = list(unit.values())
        size = len(values)
        weight = 1.0 / (size - 1)
        annotators.update(unit.keys())
        for first, second in combinations(values, 2):
            observed_numerator += weight * _distance(first, second, metric, ranks)
            total_weight += weight
            pairings += 1
        for value in values:
            # Unweighted, deliberately, and this is the line a reimplementation gets wrong.
            # The marginals of the coincidence matrix work out to the *plain* label counts:
            # each unit contributes n_uc labels of class c through (m_u - 1) pairings each,
            # and the 1/(m_u - 1) weight cancels exactly. Applying the weight here as well
            # -- which looks symmetric with the observed term above -- shifts the expected
            # disagreement: it gave 0.695 on Krippendorff's worked example where the coincidence
            # matrix, computed by hand, gives 0.675. Small enough to survive review, large enough
            # to change a ship decision at a 0.667 floor. See the test that pins both numbers.
            all_labels[value] += 1

    observed = observed_numerator / total_weight

    # Expected disagreement: the mean distance between two labels drawn independently from
    # the pooled (weighted) marginal distribution, *without replacement* in the sense that
    # a label cannot be paired with itself. Getting that detail wrong inflates alpha on
    # small samples, which is exactly where alpha is most often quoted.
    mass = sum(all_labels.values())
    if mass <= 1:
        raise AgreementError("not enough annotations to estimate expected disagreement")
    expected_numerator = 0.0
    labels = sorted(all_labels)
    for first in labels:
        for second in labels:
            count_first = all_labels[first]
            count_second = all_labels[second] - (1.0 if first == second else 0.0)
            expected_numerator += count_first * count_second * _distance(first, second, metric, ranks)
    expected = expected_numerator / (mass * (mass - 1))

    if expected == 0.0:
        raise AgreementError(
            f"expected disagreement is zero: every annotation in this set is {labels[0]!r}. "
            "Alpha is undefined, and the honest report is 'one class only', not 'perfect "
            "agreement' -- two annotators who always say the same thing have demonstrated "
            "nothing about their ability to tell items apart."
        )

    alpha = 1.0 - observed / expected
    return AgreementResult(
        coefficient=alpha,
        observed=1.0 - observed,
        expected=1.0 - expected,
        units=len(usable),
        pairings=pairings,
        annotators=len(annotators),
        metric=metric,
        prevalence_index=_prevalence_index(all_labels),
        bias_index=_bias_index(usable),
    )


def cohen_kappa(units: Sequence[Unit], metric: Metric = Metric.NOMINAL) -> AgreementResult:
    """Cohen's kappa. Exactly two annotators, on the items both of them labelled.

    Kept because it is what reviewers ask for, and because the gap between it and Scott's pi
    is the annotator-bias diagnostic. Not the default: it cannot express missing data, and
    a pipeline that needs it will drop every partially annotated item -- which is a
    non-random subset, typically the ambiguous ones.

    `metric` is accepted for symmetry with the other coefficients and refuses `ORDINAL`:
    weighting needs the label order, this function has nowhere to take it, and inferring an
    order from the data would score `mild < none < severe` without saying so. The refusal
    names `krippendorff_alpha` instead -- a pointer is more use than a second, subtly
    different implementation of the same weighting.
    """
    usable = _usable_units(units)
    if not usable:
        raise AgreementError("no item has two annotations")
    coders = sorted({coder for unit in usable for coder in unit})
    if len(coders) != 2:
        raise AgreementError(
            f"Cohen's kappa is defined for exactly two annotators, got {len(coders)}. "
            "Use `krippendorff_alpha`, which is defined for any number and does not need "
            "every annotator to have seen every item."
        )
    first_coder, second_coder = coders
    paired = [
        (unit[first_coder], unit[second_coder])
        for unit in usable
        if first_coder in unit and second_coder in unit
    ]
    if not paired:
        raise AgreementError("the two annotators share no items")

    ranks = None
    if metric is Metric.ORDINAL:
        raise AgreementError(
            "weighted kappa needs the label order; call `krippendorff_alpha` with "
            "`metric=ORDINAL` and `label_order=(...)` instead of guessing it here."
        )

    observed = 1.0 - sum(_distance(left, right, metric, ranks) for left, right in paired) / len(paired)
    left_marginal = Counter(left for left, _ in paired)
    right_marginal = Counter(right for _, right in paired)
    total = len(paired)
    expected = 1.0 - sum(
        (left_marginal[left] / total)
        * (right_marginal[right] / total)
        * _distance(left, right, metric, ranks)
        for left in left_marginal
        for right in right_marginal
    )
    if expected >= 1.0:
        raise AgreementError(
            "expected agreement is 1.0: both annotators used a single label. Kappa is "
            "undefined here, and 0/0 is not 'no agreement'."
        )
    pooled = left_marginal + right_marginal
    return AgreementResult(
        coefficient=(observed - expected) / (1.0 - expected),
        observed=observed,
        expected=expected,
        units=total,
        pairings=total,
        annotators=2,
        metric=metric,
        prevalence_index=_prevalence_index(pooled),
        bias_index=_bias_index(usable),
    )


def scott_pi(units: Sequence[Unit]) -> AgreementResult:
    """Scott's pi: kappa's expected agreement from the *pooled* marginals.

    Reported next to kappa rather than instead of it. They differ exactly when the two
    annotators have different label distributions, and the size of the difference is the
    thing worth acting on -- see `bias_index`.
    """
    usable = _usable_units(units)
    if not usable:
        raise AgreementError("no item has two annotations")
    coders = sorted({coder for unit in usable for coder in unit})
    if len(coders) != 2:
        raise AgreementError(f"Scott's pi is defined for exactly two annotators, got {len(coders)}")
    first_coder, second_coder = coders
    paired = [
        (unit[first_coder], unit[second_coder])
        for unit in usable
        if first_coder in unit and second_coder in unit
    ]
    if not paired:
        raise AgreementError("the two annotators share no items")
    observed = sum(1 for left, right in paired if left == right) / len(paired)
    pooled = Counter[Label]()
    for left, right in paired:
        pooled[left] += 1
        pooled[right] += 1
    mass = sum(pooled.values())
    expected = sum((count / mass) ** 2 for count in pooled.values())
    if expected >= 1.0:
        raise AgreementError("expected agreement is 1.0: a single label was used throughout")
    return AgreementResult(
        coefficient=(observed - expected) / (1.0 - expected),
        observed=observed,
        expected=expected,
        units=len(paired),
        pairings=len(paired),
        annotators=2,
        metric=Metric.NOMINAL,
        prevalence_index=_prevalence_index(pooled),
        bias_index=_bias_index(usable),
    )


def raw_agreement(units: Sequence[Unit]) -> float:
    """Percent agreement over pairs. The number this repository argues against.

    Kept, exported and exercised, because the argument is a comparison: a demonstration
    that quotes a corrected coefficient without the uncorrected one next to it is asking to
    be believed rather than showing the difference.
    """
    usable = _usable_units(units)
    matches = comparisons = 0
    for unit in usable:
        for first, second in combinations(list(unit.values()), 2):
            comparisons += 1
            matches += int(first == second)
    return 0.0 if comparisons == 0 else matches / comparisons


def _prevalence_index(counts: Mapping[Label, float]) -> float:
    """How lopsided the label distribution is: 0.0 balanced, ~1.0 one class throughout.

    Reported with every coefficient because it is the only way a reader can tell a low alpha
    caused by careless annotators from a low alpha caused by a task where 97% of items are
    negative. The two look identical in the coefficient and need opposite responses.
    """
    mass = sum(counts.values())
    if mass <= 0:
        return 0.0
    shares = sorted((count / mass for count in counts.values()), reverse=True)
    if len(shares) < 2:
        return 1.0
    return float(shares[0] - shares[1])


def _bias_index(units: Sequence[Unit], min_items: int = 10) -> float:
    """How differently the *most divergent* annotator uses the labels, against the pool.

    Total-variation distance between one annotator's marginal distribution and the pooled one,
    maximised over annotators who labelled at least `min_items` items. For two annotators this
    is the classic bias index in a different normalisation; the generalisation matters because
    the two-annotator version returns 0.0 on any real corpus, and a field that always reads 0.0
    is a field nobody looks at.

    This is the diagnostic that separates the two reasons a coefficient is low, which need
    opposite responses:

    * **low agreement, low bias** -- the annotators are inconsistent. Retrain, or simplify the
      task.
    * **low agreement, high bias** -- one or more annotators are *systematically* applying a
      different reading of the guideline. Nobody is careless; the guideline means two things,
      and editing it is the fix. Retraining annotators here changes nothing and costs weeks.
    """
    per_annotator: dict[str, Counter[Label]] = {}
    pooled: Counter[Label] = Counter()
    for unit in units:
        for annotator, label in unit.items():
            per_annotator.setdefault(annotator, Counter())[label] += 1
            pooled[label] += 1
    pooled_total = sum(pooled.values())
    if pooled_total == 0 or len(per_annotator) < 2:
        return 0.0
    labels = set(pooled)
    worst = 0.0
    for counts in per_annotator.values():
        total = sum(counts.values())
        if total < min_items:
            # An annotator with a handful of items has a noisy marginal distribution, and
            # letting that noise set the bias index would put a number in every report that
            # means "somebody only labelled three things".
            continue
        distance = 0.5 * sum(abs(counts[label] / total - pooled[label] / pooled_total) for label in labels)
        worst = max(worst, distance)
    return worst


def bootstrap_interval(
    units: Sequence[Unit],
    metric: Metric = Metric.NOMINAL,
    label_order: Sequence[Label] | None = None,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 20260927,
) -> tuple[float, float]:
    """A percentile bootstrap interval for alpha, resampling **items**.

    Items, not annotations. The annotations within an item are the opposite of independent
    -- that is the entire thing being measured -- so resampling them individually produces
    an interval several times too narrow, which is worse than no interval because it looks
    like precision.

    Seeded, because an interval that moves between two runs of the same gate is a number
    nobody can act on. `resamples=1000` is enough for a two-decimal interval; the cost is
    linear and the gate's own runs use fewer.
    """
    usable = _usable_units(units)
    if len(usable) < 2:
        raise AgreementError("a bootstrap interval needs at least two items with agreement")
    generator = random.Random(seed)
    size = len(usable)
    estimates: list[float] = []
    for _ in range(resamples):
        sample = [usable[generator.randrange(size)] for _ in range(size)]
        try:
            estimates.append(krippendorff_alpha(sample, metric, label_order).coefficient)
        except AgreementError:
            # A resample can legitimately contain one class only, where alpha is undefined.
            # Dropping those resamples biases the interval slightly upward; treating them as
            # zero biases it downward and invents data. Dropping is the smaller lie, and it
            # is recorded here rather than hidden: a corpus where this happens often is a
            # corpus too small or too imbalanced for the interval to mean much.
            continue
    if len(estimates) < resamples // 2:
        raise AgreementError(
            f"only {len(estimates)} of {resamples} resamples had more than one class. This "
            "corpus is too small or too imbalanced for a bootstrap interval to say anything."
        )
    estimates.sort()
    tail = (1.0 - confidence) / 2.0
    low = estimates[max(0, math.floor(tail * len(estimates)))]
    high = estimates[min(len(estimates) - 1, math.ceil((1.0 - tail) * len(estimates)) - 1)]
    return low, high
