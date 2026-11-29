"""The agreement coefficients, against values that can be checked by hand.

Not against a recorded run. Where a closed form exists the test states it; where it does not, the
test states the hand-computed coincidence matrix. A test that asserts what the code currently
prints is a test that will keep passing after the code breaks.
"""

from __future__ import annotations

import random

import pytest

from labelq.agreement import (
    AgreementError,
    Metric,
    bootstrap_interval,
    cohen_kappa,
    krippendorff_alpha,
    raw_agreement,
    scott_pi,
)

# Krippendorff's own worked example: three observers, twelve units, missing data throughout.
#
# The expected value below is hand-computed from the coincidence matrix rather than quoted, because
# quoting a number from a paper tests transcription:
#
#   usable units (>= 2 annotations): 10, contributing 26 pairs, n = sum of m_u = 28
#   label counts: 1->5, 2->10, 3->8, 4->3, 5->2      (plain counts; the 1/(m_u - 1) weight cancels)
#   D_e = (28^2 - (25 + 100 + 64 + 9 + 4)) / (28 * 27) = 582 / 756 = 0.769841
#   disagreeing pairs: unit 2 twice, unit 6 three times, unit 8 twice, each weighted 1/(3-1)
#   D_o = 2 * (2 + 3 + 2) / 2 / 28 = 7 / 28 = 0.25
#   alpha = 1 - 0.25 / 0.769841 = 0.675258
OBSERVER_A = [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None]
OBSERVER_B = [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3]
OBSERVER_C = [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None]


def worked_example() -> list[dict[str, str]]:
    units = []
    for index in range(12):
        unit = {
            name: str(column[index])
            for name, column in (("A", OBSERVER_A), ("B", OBSERVER_B), ("C", OBSERVER_C))
            if column[index] is not None
        }
        units.append(unit)
    return units


def test_the_worked_example_matches_the_hand_computed_value() -> None:
    result = krippendorff_alpha(worked_example())
    assert result.coefficient == pytest.approx(0.675258, abs=1e-6)
    assert result.units == 10, "two units have a single annotation and cannot show agreement"
    assert result.pairings == 26
    assert result.annotators == 3


def test_the_marginals_are_unweighted() -> None:
    """The bug this exists to catch, stated as a test.

    Applying the 1/(m_u - 1) pair weight to the *label counts* as well looks symmetric with the
    observed term and is wrong: the coincidence matrix's marginals work out to the plain counts.
    The mistake moved this example from 0.675 to 0.695, which is small enough to survive review
    and large enough to change a ship decision at a 0.667 floor.
    """
    result = krippendorff_alpha(worked_example())
    assert result.coefficient != pytest.approx(0.6947, abs=1e-3)


def test_perfect_agreement_is_one_whatever_the_imbalance() -> None:
    for share in (0.5, 0.9, 0.99):
        generator = random.Random(int(share * 100))
        units = []
        for _ in range(500):
            label = "neg" if generator.random() < share else "pos"
            units.append({"a": label, "b": label})
        assert krippendorff_alpha(units).coefficient == pytest.approx(1.0)


def test_independent_coding_is_zero_while_raw_agreement_is_high() -> None:
    """The repository's central claim, as an assertion."""
    generator = random.Random(4)
    units = []
    for _ in range(4000):
        units.append(
            {
                "a": "neg" if generator.random() < 0.95 else "pos",
                "b": "neg" if generator.random() < 0.95 else "pos",
            }
        )
    assert raw_agreement(units) > 0.88
    assert abs(krippendorff_alpha(units).coefficient) < 0.03


def test_a_closed_form_case() -> None:
    """Po = a^2 + (1-a)^2, Pe = 0.5, alpha = (Po - 0.5) / 0.5 for a balanced binary task."""
    accuracy = 0.9
    generator = random.Random(11)
    units = []
    for _ in range(6000):
        truth = generator.choice(["neg", "pos"])
        unit = {}
        for who in ("a", "b"):
            unit[who] = truth if generator.random() < accuracy else ("pos" if truth == "neg" else "neg")
        units.append(unit)
    expected = (accuracy**2 + (1 - accuracy) ** 2 - 0.5) / 0.5
    assert krippendorff_alpha(units).coefficient == pytest.approx(expected, abs=0.02)


def test_alpha_agrees_with_kappa_on_complete_two_annotator_data() -> None:
    """They are different coefficients and converge here, which is the useful cross-check.

    Alpha's expected disagreement uses the pooled marginals and kappa's uses each annotator's own,
    so they differ by the annotator bias -- which is near zero when both annotators are drawn from
    the same process. A large gap on data like this means one of the two is wrong.
    """
    generator = random.Random(12)
    units = []
    for _ in range(3000):
        truth = generator.choice(["a", "b", "c"])
        unit = {}
        for who in ("x", "y"):
            unit[who] = truth if generator.random() < 0.85 else generator.choice(["a", "b", "c"])
        units.append(unit)
    alpha = krippendorff_alpha(units).coefficient
    kappa = cohen_kappa(units).coefficient
    pi = scott_pi(units).coefficient
    assert alpha == pytest.approx(kappa, abs=0.02)
    assert alpha == pytest.approx(pi, abs=0.02)


def test_kappa_and_pi_diverge_when_annotators_are_biased() -> None:
    """The gap between them *is* the bias index, and it is the diagnostic that matters."""
    units = [{"x": "pos", "y": "pos"} for _ in range(40)]
    units += [{"x": "pos", "y": "neg"} for _ in range(40)]
    units += [{"x": "neg", "y": "neg"} for _ in range(20)]
    kappa = cohen_kappa(units).coefficient
    pi = scott_pi(units).coefficient
    assert kappa != pytest.approx(pi, abs=1e-3)
    assert krippendorff_alpha(units).bias_index > 0.15


def test_a_single_class_is_refused_rather_than_called_perfect() -> None:
    units = [{"a": "neg", "b": "neg"} for _ in range(50)]
    with pytest.raises(AgreementError, match=r"one class only|every annotation"):
        krippendorff_alpha(units)


def test_items_with_one_annotation_are_counted_and_excluded() -> None:
    units: list[dict[str, str]] = [{"a": "x", "b": "x"} for _ in range(10)]
    units += [{"a": "y", "b": "y"} for _ in range(10)]
    units += [{"a": "x"} for _ in range(30)]
    result = krippendorff_alpha(units)
    assert result.units == 20, "the thirty single-annotation items cannot show agreement"
    assert result.coefficient == pytest.approx(1.0)


def test_no_usable_items_is_refused() -> None:
    with pytest.raises(AgreementError, match="no item has two or more annotations"):
        krippendorff_alpha([{"a": "x"}, {"b": "y"}])


def test_missing_data_does_not_need_a_rectangle() -> None:
    """Three annotators, ragged coverage. Kappa cannot express this; alpha can."""
    units = [
        {"a": "x", "b": "x", "c": "x"},
        {"a": "y", "b": "y"},
        {"b": "z", "c": "z"},
        {"a": "x", "c": "x"},
    ]
    assert krippendorff_alpha(units).coefficient == pytest.approx(1.0)
    with pytest.raises(AgreementError, match="exactly two annotators"):
        cohen_kappa(units)


def test_each_items_pairs_are_weighted_by_one_over_m_minus_one() -> None:
    """Hand-computed, because this weight is where a reimplementation goes wrong.

    Two items: one with four agreeing annotations, one with two that disagree.

        pairs:        item 1 contributes 6 pairs at weight 1/3, item 2 contributes 1 at weight 1
        observed:     D_o = 1 / (6/3 + 1) = 1/3
        marginals:    x->4, y->1, z->1, n = 6, sum of squares = 18
        expected:     D_e = (36 - 18) / (6 * 5) = 0.6
        alpha:        1 - (1/3) / 0.6 = 0.4444

    Weighting every pair equally instead -- the natural-looking implementation -- gives
    D_o = 1/7 and alpha = 0.762. The four agreeing annotations on one item would then outvote
    the item that disagrees, and a corpus whose contested items are the heavily annotated ones
    would report agreement driven by those items alone.
    """
    units = [{f"a{index}": "x" for index in range(4)}, {"a": "y", "b": "z"}]
    assert krippendorff_alpha(units).coefficient == pytest.approx(0.444444, abs=1e-5)


def test_ordinal_distance_needs_the_order() -> None:
    units = [{"a": "none", "b": "mild"} for _ in range(20)] + [
        {"a": "severe", "b": "severe"} for _ in range(20)
    ]
    with pytest.raises(AgreementError, match="needs the label order"):
        krippendorff_alpha(units, Metric.ORDINAL)


def test_an_out_of_scale_label_is_refused() -> None:
    units = [{"a": "none", "b": "catastrophic"} for _ in range(20)] + [
        {"a": "severe", "b": "severe"} for _ in range(20)
    ]
    with pytest.raises(AgreementError, match="not in the declared label order"):
        krippendorff_alpha(units, Metric.ORDINAL, ("none", "mild", "severe"))


def test_ordinal_scores_adjacent_confusions_higher_than_nominal() -> None:
    """The reason the schema declares ordered-ness rather than inheriting a default."""
    generator = random.Random(9)
    labels = ["none", "mild", "severe"]
    units = []
    for _ in range(2000):
        rank = generator.randrange(3)
        unit = {}
        for who in ("a", "b"):
            if generator.random() < 0.6:
                unit[who] = labels[rank]
            else:
                options = [labels[index] for index in (rank - 1, rank + 1) if 0 <= index < 3]
                unit[who] = generator.choice(options)
        units.append(unit)
    nominal = krippendorff_alpha(units, Metric.NOMINAL).coefficient
    ordinal = krippendorff_alpha(units, Metric.ORDINAL, tuple(labels)).coefficient
    assert ordinal > nominal + 0.1


def test_ordinal_and_nominal_agree_when_errors_are_not_adjacent() -> None:
    """A guard against the opposite mistake: ordinal is not a free upgrade.

    When the confusions are spread across the scale rather than landing next door, the weighted
    coefficient has nothing to forgive and the two agree. An ordinal metric reported as higher on
    *any* data would just be a coefficient with a bonus.
    """
    generator = random.Random(10)
    labels = ["none", "mild", "severe"]
    units = []
    for _ in range(2000):
        truth = generator.choice(labels)
        unit = {}
        for who in ("a", "b"):
            unit[who] = truth if generator.random() < 0.6 else generator.choice(labels)
        units.append(unit)
    nominal = krippendorff_alpha(units, Metric.NOMINAL).coefficient
    ordinal = krippendorff_alpha(units, Metric.ORDINAL, tuple(labels)).coefficient
    assert ordinal < nominal + 0.12


def test_the_prevalence_index_separates_two_low_coefficients() -> None:
    """The same coefficient from two causes that need opposite responses."""
    generator = random.Random(13)
    balanced = []
    for _ in range(2000):
        truth = generator.choice(["neg", "pos"])
        balanced.append(
            {
                "a": truth if generator.random() < 0.75 else ("pos" if truth == "neg" else "neg"),
                "b": truth if generator.random() < 0.75 else ("pos" if truth == "neg" else "neg"),
            }
        )
    lopsided = []
    for _ in range(2000):
        truth = "neg" if generator.random() < 0.95 else "pos"
        lopsided.append(
            {
                "a": truth if generator.random() < 0.95 else ("pos" if truth == "neg" else "neg"),
                "b": truth if generator.random() < 0.95 else ("pos" if truth == "neg" else "neg"),
            }
        )
    first, second = krippendorff_alpha(balanced), krippendorff_alpha(lopsided)
    assert abs(first.coefficient - second.coefficient) < 0.2, "similar coefficients"
    assert first.prevalence_index < 0.2
    assert second.prevalence_index > 0.75, "and wildly different reasons for them"


def test_the_bias_index_is_defined_for_many_annotators() -> None:
    """It returned 0.0 for anything but two annotators, which is every real corpus."""
    units = []
    for index in range(200):
        label = "x" if index % 2 == 0 else "y"
        units.append({"ana": label, "ben": label, "dev": "x"})
    result = krippendorff_alpha(units)
    assert result.annotators == 3
    assert result.bias_index > 0.2, "dev uses one label and the pool uses two"


def test_the_bias_index_ignores_annotators_with_a_handful_of_items() -> None:
    units = [{"ana": "x", "ben": "x"} for _ in range(100)]
    units += [{"ana": "y", "ben": "y"} for _ in range(100)]
    units[0] = {**units[0], "newcomer": "y"}
    units[1] = {**units[1], "newcomer": "y"}
    assert krippendorff_alpha(units).bias_index < 0.1


def test_the_bootstrap_interval_contains_the_estimate_and_narrows_with_items() -> None:
    generator = random.Random(14)

    def sample(count: int) -> list[dict[str, str]]:
        units = []
        for _ in range(count):
            truth = generator.choice(["a", "b", "c"])
            unit = {}
            for who in ("x", "y", "z"):
                unit[who] = truth if generator.random() < 0.85 else generator.choice(["a", "b", "c"])
            units.append(unit)
        return units

    small, large = sample(40), sample(1200)
    small_interval = bootstrap_interval(small, resamples=300)
    large_interval = bootstrap_interval(large, resamples=300)
    assert small_interval[0] <= krippendorff_alpha(small).coefficient <= small_interval[1]
    assert large_interval[0] <= krippendorff_alpha(large).coefficient <= large_interval[1]
    assert (small_interval[1] - small_interval[0]) > (large_interval[1] - large_interval[0]) * 2


def test_the_bootstrap_resamples_items_not_annotations() -> None:
    """Resampling annotations produces an interval several times too narrow.

    Asserted structurally: the interval on forty items has to be wide enough to be useless as a
    precision claim. An implementation that resampled the annotations inside each item would
    report a suspiciously tight interval, which looks like a better result.
    """
    generator = random.Random(15)
    units = []
    for _ in range(40):
        truth = generator.choice(["a", "b"])
        unit = {}
        for who in ("x", "y", "z"):
            unit[who] = truth if generator.random() < 0.8 else generator.choice(["a", "b"])
        units.append(unit)
    low, high = bootstrap_interval(units, resamples=400)
    assert high - low > 0.15


def test_the_interval_is_reproducible() -> None:
    generator = random.Random(16)
    units = []
    for _ in range(200):
        truth = generator.choice(["a", "b", "c"])
        units.append({"x": truth, "y": truth if generator.random() < 0.8 else "c"})
    first = bootstrap_interval(units, resamples=200)
    second = bootstrap_interval(units, resamples=200)
    assert first == second, "an interval that moves between runs is a number nobody can act on"


def test_an_interval_on_two_items_is_refused() -> None:
    with pytest.raises(AgreementError):
        bootstrap_interval([{"a": "x", "b": "x"}], resamples=50)


def test_raw_agreement_is_still_available_and_still_misleading() -> None:
    """Kept, exported and exercised: the argument is a comparison."""
    generator = random.Random(17)
    units = []
    for _ in range(2000):
        units.append(
            {
                "a": "neg" if generator.random() < 0.97 else "pos",
                "b": "neg" if generator.random() < 0.97 else "pos",
            }
        )
    assert raw_agreement(units) > 0.93
    assert krippendorff_alpha(units).coefficient < 0.05
