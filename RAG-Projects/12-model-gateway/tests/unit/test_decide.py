"""The decision rule, on synthetic outcomes.

The arithmetic here is checked against simulation rather than against a table of
expected values, because a formula transcribed wrongly produces a plausible number
and a simulation does not care what the formula says.
"""

from __future__ import annotations

import random

import pytest

from mgate.decide import (
    DecisionEngine,
    conservative_rate,
    naive_decide,
    normal_cdf,
    normal_quantile,
    percentile,
    pocock_boundary,
    required_sample_size,
    summarise,
    two_proportion_p_value,
    wilson_bounds,
)
from mgate.models import Observation, Reason, Role, Verdict
from mgate.settings import build_settings


def stream(
    baseline_rate: float,
    candidate_rate: float,
    count: int,
    seed: int = 1,
    candidate_latency: float = 10.0,
) -> list[Observation]:
    generator = random.Random(seed)
    out: list[Observation] = []
    for index in range(count):
        out.append(
            Observation(
                request_id=f"{index}-b",
                reference="b",
                role=Role.BASELINE,
                ok=generator.random() >= baseline_rate,
                latency_ms=10.0,
            )
        )
        out.append(
            Observation(
                request_id=f"{index}-c",
                reference="c",
                role=Role.CANARY,
                ok=generator.random() >= candidate_rate,
                latency_ms=candidate_latency,
            )
        )
    return out


# -- the arithmetic ------------------------------------------------------------------ #


def test_the_normal_quantile_is_right_where_it_matters() -> None:
    """Checked against values anybody can look up, at the alphas in use."""
    assert normal_quantile(0.975) == pytest.approx(1.959964, abs=1e-5)
    assert normal_quantile(0.95) == pytest.approx(1.644854, abs=1e-5)
    assert normal_quantile(0.99) == pytest.approx(2.326348, abs=1e-5)
    assert normal_quantile(0.5) == pytest.approx(0.0, abs=1e-9)
    # And in the far tail, which the branch structure handles separately.
    assert normal_quantile(1e-6) == pytest.approx(-4.753424, abs=1e-4)


def test_the_quantile_and_the_cdf_are_inverses() -> None:
    for probability in (0.001, 0.01, 0.1, 0.4, 0.6, 0.9, 0.99, 0.999):
        assert normal_cdf(normal_quantile(probability)) == pytest.approx(probability, abs=1e-6)


def test_a_probability_outside_the_open_interval_is_refused() -> None:
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly between"):
            normal_quantile(bad)


def test_the_pocock_boundary_actually_controls_the_error_rate() -> None:
    """Simulation, not a table.

    A boundary derived from a transcribed formula produces a plausible number whatever
    the formula says. This runs A/A trials and counts crossings, which is the property
    the boundary is *for*.
    """
    alpha, looks = 0.05, 20
    boundary = pocock_boundary(alpha, looks)
    assert 0.0 < boundary < alpha, "a correction must be tighter than the nominal alpha"

    generator = random.Random(11)
    rate = 0.05

    def crosses(threshold: float) -> bool:
        baseline_errors = baseline_n = candidate_errors = candidate_n = 0
        for _ in range(looks):
            for _ in range(100):
                baseline_n += 1
                baseline_errors += generator.random() < rate
                candidate_n += 1
                candidate_errors += generator.random() < rate
            if (
                two_proportion_p_value(baseline_errors, baseline_n, candidate_errors, candidate_n, 0.0)
                < threshold
            ):
                return True
        return False

    trials = 400
    corrected = sum(crosses(boundary) for _ in range(trials)) / trials
    naive = sum(crosses(alpha) for _ in range(trials)) / trials
    assert corrected <= alpha * 2.0, f"the corrected boundary let through {corrected:.1%}"
    assert naive > corrected * 2, (
        f"the naive boundary is supposed to be much worse ({naive:.1%} against {corrected:.1%}); "
        "if it is not, this test has stopped demonstrating why the correction exists"
    )


def test_more_looks_means_a_tighter_boundary() -> None:
    """Which is the cost of peeking, and it should be visible in the number."""
    assert pocock_boundary(0.05, 5) > pocock_boundary(0.05, 20) > pocock_boundary(0.05, 100)
    assert pocock_boundary(0.05, 1) == 0.05, "one look needs no correction"


def test_the_required_sample_grows_as_failures_get_rarer() -> None:
    """A fixed '1000 requests' is either wasteful or useless; this is why."""
    sizes = [required_sample_size(rate, 0.02, 0.05, 0.8) for rate in (0.001, 0.01, 0.05, 0.2)]
    assert sizes == sorted(sizes)
    assert sizes[-1] > sizes[0] * 5


def test_a_tighter_margin_costs_much_more_traffic() -> None:
    """Quadratically. Worth knowing before halving a margin in a meeting."""
    loose = required_sample_size(0.05, 0.04, 0.05, 0.8)
    tight = required_sample_size(0.05, 0.02, 0.05, 0.8)
    assert tight > loose * 3


def test_wilson_bounds_behave_at_zero() -> None:
    """Where the normal interval produces a negative lower bound and zero width."""
    lower, upper = wilson_bounds(0, 20)
    assert lower == 0.0
    assert 0.1 < upper < 0.25, "twenty clean requests do not establish a low rate"
    lower, upper = wilson_bounds(3, 20)
    assert lower < 0.10 < upper, "3 in 20 is consistent with a true rate under 10%"


def test_the_conservative_rate_is_above_the_observed_one() -> None:
    assert conservative_rate(0, 100) > 0.0
    assert conservative_rate(5, 100) > 0.05
    assert conservative_rate(5, 100_000) == pytest.approx(5 / 100_000, abs=2e-4)


def test_the_p_value_direction_is_the_one_documented() -> None:
    """Small p means *worse than the margin allows*, which means rollback.

    Getting this backwards produces a gateway that promotes exactly the regressions it
    was built to catch, so the direction gets its own test.
    """
    much_worse = two_proportion_p_value(20, 1000, 120, 1000, 0.02)
    much_better = two_proportion_p_value(120, 1000, 20, 1000, 0.02)
    assert much_worse < 0.001
    assert much_better > 0.9


def test_percentile_is_nearest_rank() -> None:
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([1, 2, 3, 4, 5], 0.99) == 5
    assert percentile([], 0.5) == 0.0


def test_summarise_counts_slow_requests_separately_from_the_p99() -> None:
    """Because a nearest-rank p99 over twenty samples *is* the maximum."""
    observations = [
        Observation(request_id=str(index), reference="c", role=Role.CANARY, ok=True, latency_ms=latency)
        for index, latency in enumerate([5.0] * 19 + [900.0])
    ]
    stats = summarise("c", observations, slow_above_ms=750.0)
    assert stats.latency_p99_ms == 900.0
    assert stats.slow_requests == 1


# -- the rule ------------------------------------------------------------------------ #


def engine(**overrides: object) -> DecisionEngine:
    settings = build_settings("test")
    for key, value in overrides.items():
        setattr(settings.decision, key, value)
    return DecisionEngine(settings.decision)


def test_a_catastrophic_candidate_is_stopped_by_the_guardrail() -> None:
    decision = engine().decide("b", "c", stream(0.02, 0.40, 100, seed=3))
    assert decision.verdict is Verdict.ROLLBACK
    assert decision.reason is Reason.GUARDRAIL_ERRORS
    assert decision.p_value is None, "the guardrail runs no test, so it reports no p-value"


def test_the_guardrail_does_not_fire_on_small_sample_noise() -> None:
    """Three errors in twenty requests is not a breach of a 10% limit.

    A variant with a true 5% rate produces that about one time in thirteen, and an
    observed-rate comparison would roll back every one of them. This was measured: it
    was the whole of an 11.7% false-rollback rate against a nominal 5% alpha.
    """
    observations = [
        Observation(request_id=f"{index}-b", reference="b", role=Role.BASELINE, ok=True, latency_ms=10.0)
        for index in range(20)
    ] + [
        Observation(
            request_id=f"{index}-c",
            reference="c",
            role=Role.CANARY,
            ok=index >= 3,
            latency_ms=10.0,
        )
        for index in range(20)
    ]
    decision = engine().decide("b", "c", observations)
    assert decision.verdict is not Verdict.ROLLBACK, decision.detail
    assert decision.candidate is not None
    assert decision.candidate.error_rate == pytest.approx(0.15)


def test_a_broken_baseline_does_not_licence_a_broken_candidate() -> None:
    """The guardrail is absolute, not a comparison.

    A guardrail that compared against the baseline would license any regression as long
    as production was already broken.
    """
    decision = engine().decide("b", "c", stream(0.40, 0.40, 200, seed=5))
    assert decision.verdict is Verdict.ROLLBACK
    assert decision.reason is Reason.GUARDRAIL_ERRORS


def test_one_slow_request_does_not_roll_back() -> None:
    observations = [
        Observation(request_id=f"{index}-c", reference="c", role=Role.CANARY, ok=True, latency_ms=latency)
        for index, latency in enumerate([10.0] * 49 + [5000.0])
    ]
    decision = engine().decide("b", "c", observations)
    assert decision.reason is not Reason.GUARDRAIL_LATENCY


def test_enough_slow_requests_do_roll_back() -> None:
    observations = [
        Observation(request_id=f"{index}-c", reference="c", role=Role.CANARY, ok=True, latency_ms=5000.0)
        for index in range(50)
    ]
    decision = engine().decide("b", "c", observations)
    assert decision.verdict is Verdict.ROLLBACK
    assert decision.reason is Reason.GUARDRAIL_LATENCY


def test_a_small_sample_holds_rather_than_guessing() -> None:
    decision = engine().decide("b", "c", stream(0.05, 0.05, 30, seed=7))
    assert decision.verdict is Verdict.HOLD
    assert decision.reason in {Reason.INSUFFICIENT_SAMPLE, Reason.INSUFFICIENT_EVENTS}
    assert decision.required_sample > 0, "the requirement is reported, not just applied"


def test_a_clean_candidate_with_no_events_is_not_promoted() -> None:
    """Sixty clean requests are consistent with a true rate of several per cent.

    And because a zero-error baseline *shrinks* the derived sample size, without the
    event floor the rule would reach its most confident conclusion from its least
    informative data.
    """
    observations = [
        Observation(
            request_id=f"{index}-{role}", reference=role, role=Role.BASELINE, ok=True, latency_ms=10.0
        )
        for index in range(60)
        for role in ("b", "c")
    ]
    decision = engine().decide("b", "c", observations)
    assert decision.verdict is Verdict.HOLD
    assert decision.reason is Reason.INSUFFICIENT_EVENTS


def test_a_real_regression_is_eventually_caught() -> None:
    made = engine(max_looks=20)
    observations: list[Observation] = []
    verdict = Verdict.HOLD
    for look in range(20):
        # 9%, deliberately *below* the 10% guardrail, so this exercises the
        # statistical path rather than the absolute one. At 12% the guardrail fires
        # first and the test would pass while proving nothing about the test.
        observations.extend(stream(0.04, 0.09, 200, seed=100 + look))
        decision = made.decide("b", "c", observations)
        if decision.verdict is not Verdict.HOLD:
            verdict = decision.verdict
            assert decision.reason is Reason.INFERIOR
            assert decision.boundary is not None
            assert decision.boundary < 0.05
            break
    assert verdict is Verdict.ROLLBACK


def test_a_within_margin_candidate_is_promoted_given_enough_traffic() -> None:
    made = engine(max_looks=30)
    observations: list[Observation] = []
    verdict = Verdict.HOLD
    for look in range(30):
        observations.extend(stream(0.05, 0.055, 800, seed=200 + look))
        decision = made.decide("b", "c", observations)
        if decision.verdict is not Verdict.HOLD:
            verdict = decision.verdict
            break
    assert verdict is Verdict.PROMOTE, "a margin nothing can satisfy is a margin that gets removed"


def test_shadow_observations_never_enter_the_comparison() -> None:
    """A shadow sees every request and a canary sees a slice.

    Pooling them compares two different populations and does it invisibly.
    """
    observations = stream(0.05, 0.05, 200, seed=9)
    observations += [
        Observation(request_id=f"s-{index}", reference="c", role=Role.SHADOW, ok=False, latency_ms=10.0)
        for index in range(500)
    ]
    decision = engine().decide("b", "c", observations)
    assert decision.candidate is not None
    assert decision.candidate.requests == 200, "the shadow's 500 observations must not be counted"


def test_looks_are_counted_per_candidate() -> None:
    """A rule that forgets how many times it has tested has no correction at all."""
    made = engine()
    observations = stream(0.05, 0.05, 2000, seed=13)
    made.decide("b", "c", observations)
    made.decide("b", "c", observations)
    assert made.looks["c"] == 2
    made.reset("c")
    assert "c" not in made.looks


# -- the rule this repository argues against ------------------------------------------ #


def test_the_naive_rule_concludes_on_identical_models() -> None:
    """The premise of the whole repository, asserted rather than described.

    If this ever stops being true, `scripts/aa_demo.py` has stopped demonstrating
    anything and the README's central claim is stale.
    """
    concluded = 0
    for seed in range(60):
        observations = stream(0.05, 0.05, 300, seed=seed)
        if naive_decide("b", "c", observations, min_sample=100).verdict is not Verdict.HOLD:
            concluded += 1
    assert concluded >= 55, f"the naive rule concluded in only {concluded}/60 A/A deployments"


def test_the_corrected_rule_mostly_holds_on_identical_models() -> None:
    rolled_back = 0
    for seed in range(60):
        made = engine()
        if made.decide("b", "c", stream(0.05, 0.05, 3000, seed=seed)).verdict is Verdict.ROLLBACK:
            rolled_back += 1
    assert rolled_back <= 6, f"{rolled_back}/60 false rollbacks, against a nominal 5%"
