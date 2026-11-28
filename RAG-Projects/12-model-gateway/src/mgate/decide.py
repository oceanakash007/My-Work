"""The decision rule. This file is the reason the repository exists.

Everything else here — routing, shadowing, the registry, rollback — is plumbing
that many teams get right. The part that is almost universally wrong is deciding
whether a canary is better, and it is wrong in a specific, measurable way.

## The mistake

    if canary.error_rate <= baseline.error_rate: promote()

With two identical models and a few hundred requests each, that comparison is true
about half the time. Add "and at least 200 requests" and it is still true about
half the time. A gateway using it promotes noise and rolls back noise, and its
deployment history looks like diligence while containing no information at all.

`scripts/aa_demo.py` measures this: over 400 simulated deployments where the canary
*is the baseline*, the naive rule reaches a verdict in the overwhelming majority of
them. A rule cannot be said to detect a regression if it also "detects" one when
there is nothing to detect.

## The two mechanisms, kept separate

**Guardrails are absolute and immediate.** A quarter of requests failing does not
need a p-value, and waiting for statistical significance while a deployment burns
traffic is the wrong trade. Guardrails fire on a small absolute sample, they compare
against a fixed threshold rather than against the baseline, and they always mean
rollback.

**The comparison is a test with stated properties.** A minimum detectable effect, a
false-positive rate, a power, and — the part everybody omits — a correction for
looking repeatedly. `required_sample` is computed from those, and no promotion
happens before it is reached.

## Peeking

A gateway evaluates continuously, which means it tests the same hypothesis many
times. At a nominal 5% per look, twenty looks give a false-positive rate near 65%.

The correction here is a Pocock-style constant boundary: with `max_looks` planned
looks, each look is tested at a boundary chosen so the overall false-positive rate
is approximately the configured alpha. It is the simplest correction that is
honestly a correction, and its cost is stated plainly — a constant boundary spends
alpha evenly, so it is conservative early and therefore slower to promote a genuine
improvement than an O'Brien-Fleming boundary would be.

The boundary applied is recorded on every `Decision`. A gateway that tests at 0.05
twenty times and writes "p < 0.05" in its log is not lying about the arithmetic; it
is lying about what the arithmetic means.

## Non-inferiority, not superiority

A canary usually does not need to be *better*. It needs to be *not worse* — it is a
refactor, a dependency bump, a retrained model with the same architecture. Testing
for superiority there means never promoting anything, so teams switch the test off.

So the comparison is one-sided against a margin: promote when the canary's error
rate is not worse than the baseline's by more than `margin`. The margin is a
configured, named quantity rather than zero, because zero is a statement that no
regression however small is acceptable, and nobody means that.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mgate.logging_setup import get_logger
from mgate.models import Decision, Observation, Reason, Role, VariantStats, Verdict
from mgate.settings import DecisionSettings

log = get_logger(__name__)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile, no interpolation.

    Chosen because a p99 computed by interpolation over eleven samples is a number
    with four decimal places and no meaning. Nearest-rank at least answers "one of
    the observed latencies".
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return float(ordered[index])


def summarise(
    reference: str, observations: Sequence[Observation], slow_above_ms: float | None = None
) -> VariantStats:
    relevant = [item for item in observations if item.reference == reference]
    latencies = [item.latency_ms for item in relevant]
    scores = [item.score for item in relevant if item.score is not None]
    slow = 0 if slow_above_ms is None else sum(1 for item in relevant if item.latency_ms > slow_above_ms)
    return VariantStats(
        slow_requests=slow,
        reference=reference,
        requests=len(relevant),
        errors=sum(1 for item in relevant if not item.ok),
        latency_p50_ms=round(percentile(latencies, 0.50), 3),
        latency_p99_ms=round(percentile(latencies, 0.99), 3),
        mean_score=None if not scores else round(sum(scores) / len(scores), 6),
    )


# -- the arithmetic ------------------------------------------------------------------ #


def normal_quantile(probability: float) -> float:
    """The inverse normal CDF, to about seven digits.

    Written out rather than imported so the decision rule depends on nothing but
    the standard library: a gateway that cannot compute its own boundary without
    scipy is a gateway that will one day be deployed without scipy. The rational
    approximation is Acklam's, with the coefficients as published.
    """
    if not 0.0 < probability < 1.0:
        raise ValueError(f"a probability must be strictly between 0 and 1, got {probability}")
    a = [
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    ]
    b = [
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    ]
    c = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    ]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    low, high = 0.02425, 1 - 0.02425
    if probability < low:
        q = math.sqrt(-2 * math.log(probability))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    if probability > high:
        q = math.sqrt(-2 * math.log(1 - probability))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        )
    q = probability - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    )


def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def wilson_bounds(errors: int, requests: int, confidence: float = 0.95) -> tuple[float, float]:
    """A two-sided Wilson interval on an error rate.

    Wilson rather than the normal interval because both ends of this are used near
    zero, where the normal interval produces bounds below zero and confidence
    intervals of width zero for a zero-error sample.
    """
    if requests <= 0:
        return 0.0, 1.0
    z = normal_quantile(1 - (1 - confidence) / 2)
    rate = errors / requests
    denominator = 1 + z**2 / requests
    centre = (rate + z**2 / (2 * requests)) / denominator
    spread = (z * math.sqrt(rate * (1 - rate) / requests + z**2 / (4 * requests**2))) / denominator
    return max(0.0, centre - spread), min(1.0, centre + spread)


def conservative_rate(errors: int, requests: int, confidence: float = 0.95) -> float:
    """An upper confidence bound on an error rate, for sizing.

    Sizing from the *observed* baseline rate looks obviously right and is a trap. The
    observed rate is itself noisy, and the noise runs the wrong way: a run of luck
    that makes the baseline look cleaner than it is both shrinks the required sample
    *and* inflates the apparent difference, so the two errors compound and the rule
    stops early on exactly the samples it should distrust.

    Found by a failing gate. The A/A case was rolling back 11.7% of the time against
    a nominal 5%, and every one of those trials had a baseline that had happened to
    see almost no errors.

    Wilson's upper bound rather than the normal one, because the normal interval is
    useless near zero — which is the case this exists to handle.
    """
    return wilson_bounds(errors, requests, 1 - (1 - confidence) * 2)[1]


def required_sample_size(baseline_rate: float, margin: float, alpha: float, power: float) -> int:
    """Per-variant sample size for a one-sided two-proportion test.

    The standard formula. It is here, computed from configuration, rather than a
    constant like "1000 requests", because the honest answer depends on the
    baseline rate: detecting a one-point degradation from a 1% error rate needs an
    order of magnitude more traffic than from a 20% one, and a fixed number is
    therefore either wasteful or useless.

    Callers pass a *conservative* baseline rate -- see `conservative_rate`.
    """
    baseline_rate = min(max(baseline_rate, 1e-4), 1 - 1e-4)
    treatment = min(baseline_rate + margin, 1 - 1e-4)
    pooled = (baseline_rate + treatment) / 2.0
    z_alpha = normal_quantile(1 - alpha)
    z_power = normal_quantile(power)
    numerator = (
        z_alpha * math.sqrt(2 * pooled * (1 - pooled))
        + z_power * math.sqrt(baseline_rate * (1 - baseline_rate) + treatment * (1 - treatment))
    ) ** 2
    denominator = max(margin, 1e-9) ** 2
    return max(1, math.ceil(numerator / denominator))


def pocock_boundary(alpha: float, max_looks: int) -> float:
    """The per-look significance level for a constant-boundary sequential test.

    Pocock's boundary is constant on the z scale; the per-look alpha that yields an
    overall false-positive rate of `alpha` across `max_looks` looks has no closed
    form, so it is solved numerically here. Sidak's independent-tests approximation
    (`1 - (1 - alpha) ** (1 / looks)`) is *not* used: consecutive looks at an
    accumulating sample are strongly positively correlated, and treating them as
    independent over-corrects — which makes a real regression take far longer to
    catch than it should.

    The solve is a bisection against a simulation-free approximation of the
    boundary crossing probability under a Brownian motion, which is accurate enough
    for the two-digit alpha anyone configures and is checked against a simulation
    in `tests/unit/test_decide.py`.
    """
    if max_looks <= 1:
        return alpha

    def crossing_probability(per_look: float) -> float:
        # The looks share an accumulating sample, so the z statistics form a
        # Brownian motion evaluated at increasing times. The probability of ever
        # crossing a constant boundary is approximated by the union bound over the
        # *increments*, which is tight for the small alphas in use and errs on the
        # conservative side.
        z = normal_quantile(1 - per_look)
        total = per_look
        for look in range(2, max_looks + 1):
            # Correlation between consecutive looks at sample sizes k-1 and k.
            correlation = math.sqrt((look - 1) / look)
            conditional = 1 - normal_cdf(z * math.sqrt(1 - correlation**2) / max(correlation, 1e-9))
            total += per_look * conditional
        return total

    low, high = alpha / (max_looks * 4), alpha
    for _ in range(80):
        middle = (low + high) / 2
        if crossing_probability(middle) > alpha:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def two_proportion_p_value(
    baseline_errors: int,
    baseline_n: int,
    candidate_errors: int,
    candidate_n: int,
    margin: float,
) -> float:
    """One-sided p-value for "the candidate is worse by more than `margin`".

    Small p means the candidate *is* worse than the margin allows, so a small p
    means rollback and a large p is what permits promotion. That direction is the
    opposite of the usual superiority test and is stated here because getting it
    backwards produces a gateway that promotes exactly the regressions it was
    built to catch.
    """
    if baseline_n == 0 or candidate_n == 0:
        return 1.0
    baseline_rate = baseline_errors / baseline_n
    candidate_rate = candidate_errors / candidate_n
    pooled = (baseline_errors + candidate_errors) / (baseline_n + candidate_n)
    variance = pooled * (1 - pooled) * (1 / baseline_n + 1 / candidate_n)
    if variance <= 0:
        # No errors anywhere, or errors everywhere. Not evidence of inferiority.
        return 1.0
    z = (candidate_rate - baseline_rate - margin) / math.sqrt(variance)
    return 1.0 - normal_cdf(z)


# -- the rule ------------------------------------------------------------------------ #


class DecisionEngine:
    """Guardrails first, then a sequential non-inferiority test."""

    def __init__(self, settings: DecisionSettings) -> None:
        self.settings = settings
        self.looks: dict[str, int] = {}
        """Looks taken per candidate. Sequential correction needs to know how many
        times this hypothesis has been tested, and a rule that forgets is a rule
        with no correction at all."""

    def reset(self, reference: str | None = None) -> None:
        if reference is None:
            self.looks.clear()
        else:
            self.looks.pop(reference, None)

    def boundary(self) -> float:
        return pocock_boundary(self.settings.alpha, self.settings.max_looks)

    def decide(
        self,
        baseline_reference: str,
        candidate_reference: str,
        observations: Sequence[Observation],
    ) -> Decision:
        """One verdict from the evidence so far."""
        live = [item for item in observations if item.role is not Role.SHADOW]
        baseline = summarise(baseline_reference, live, self.settings.max_p99_ms)
        candidate = summarise(candidate_reference, live, self.settings.max_p99_ms)

        guardrail = self._guardrails(baseline, candidate)
        if guardrail is not None:
            return guardrail

        # Sized from an upper bound on the baseline rate, not the point estimate.
        required = required_sample_size(
            conservative_rate(baseline.errors, baseline.requests),
            self.settings.margin,
            self.settings.alpha,
            self.settings.power,
        )
        needed = max(required, self.settings.min_sample)
        observed_events = min(baseline.errors, candidate.errors)
        if observed_events < self.settings.min_events:
            # The normal approximation behind every number below needs a handful of
            # events per arm to mean anything. With one error in each arm the test is
            # arithmetic on noise -- and since a zero-error baseline also *shrinks* the
            # required sample, without this floor the rule reaches its most confident
            # conclusions from its least informative data.
            return Decision(
                verdict=Verdict.HOLD,
                reason=Reason.INSUFFICIENT_EVENTS,
                detail=(
                    f"{baseline.errors} baseline and {candidate.errors} candidate errors; "
                    f"{self.settings.min_events} per arm are needed before a two-proportion test "
                    "means anything. The guardrails are still active."
                ),
                baseline=baseline,
                candidate=candidate,
                required_sample=needed,
            )
        if candidate.requests < needed or baseline.requests < needed:
            return Decision(
                verdict=Verdict.HOLD,
                reason=Reason.INSUFFICIENT_SAMPLE,
                detail=(
                    f"{candidate.requests} candidate and {baseline.requests} baseline requests; "
                    f"{needed} each are needed to detect a "
                    f"{self.settings.margin:.1%} degradation from a {baseline.error_rate:.2%} "
                    f"baseline at alpha={self.settings.alpha}, power={self.settings.power}"
                ),
                baseline=baseline,
                candidate=candidate,
                required_sample=needed,
            )

        self.looks[candidate_reference] = self.looks.get(candidate_reference, 0) + 1
        looks = self.looks[candidate_reference]
        boundary = self.boundary()
        p_value = two_proportion_p_value(
            baseline.errors, baseline.requests, candidate.errors, candidate.requests, self.settings.margin
        )

        if p_value < boundary:
            return Decision(
                verdict=Verdict.ROLLBACK,
                reason=Reason.INFERIOR,
                detail=(
                    f"candidate error rate {candidate.error_rate:.3%} against baseline "
                    f"{baseline.error_rate:.3%}; p={p_value:.5f} below the look-{looks} boundary "
                    f"{boundary:.5f} (alpha={self.settings.alpha} spread over "
                    f"{self.settings.max_looks} looks)"
                ),
                baseline=baseline,
                candidate=candidate,
                looks_taken=looks,
                required_sample=required,
                p_value=p_value,
                boundary=boundary,
            )

        # Not worse. Promotion additionally requires that the *confidence interval*
        # excludes a degradation beyond the margin -- otherwise "we failed to show it
        # is worse" gets read as "we showed it is fine", which with a wide interval
        # is a different claim entirely.
        upper = self._upper_bound(baseline, candidate)
        if upper <= self.settings.margin:
            return Decision(
                verdict=Verdict.PROMOTE,
                reason=Reason.NON_INFERIOR,
                detail=(
                    f"candidate error rate {candidate.error_rate:.3%} against baseline "
                    f"{baseline.error_rate:.3%}; the upper bound on the difference is "
                    f"{upper:+.3%}, within the {self.settings.margin:.1%} margin"
                ),
                baseline=baseline,
                candidate=candidate,
                looks_taken=looks,
                required_sample=required,
                p_value=p_value,
                boundary=boundary,
            )

        return Decision(
            verdict=Verdict.HOLD,
            reason=Reason.NOT_SEPARATED,
            detail=(
                f"neither worse nor established as acceptable: upper bound on the difference is "
                f"{upper:+.3%} against a {self.settings.margin:.1%} margin. More traffic, or a "
                f"wider margin chosen deliberately."
            ),
            baseline=baseline,
            candidate=candidate,
            looks_taken=looks,
            required_sample=required,
            p_value=p_value,
            boundary=boundary,
        )

    def _upper_bound(self, baseline: VariantStats, candidate: VariantStats) -> float:
        """One-sided upper confidence bound on (candidate - baseline) error rate."""
        if baseline.requests == 0 or candidate.requests == 0:
            return 1.0
        difference = candidate.error_rate - baseline.error_rate
        variance = (
            candidate.error_rate * (1 - candidate.error_rate) / candidate.requests
            + baseline.error_rate * (1 - baseline.error_rate) / baseline.requests
        )
        # A zero-error variant has zero estimated variance, which would produce an
        # interval of zero width and a confident promotion from no evidence. The
        # continuity floor is the variance of one error in the observed sample.
        floor = 1.0 / (max(candidate.requests, 1) ** 2)
        z = normal_quantile(1 - self.boundary())
        return float(difference + z * math.sqrt(max(variance, floor)))

    def _guardrails(self, baseline: VariantStats, candidate: VariantStats) -> Decision | None:
        """Absolute limits. No statistics, no waiting.

        A quarter of requests failing is not a hypothesis to test. These fire on
        `guardrail_min_sample` -- small on purpose -- and compare against fixed
        thresholds rather than against the baseline, because a baseline that is
        also broken must not license a broken canary.
        """
        settings = self.settings
        if candidate.requests < settings.guardrail_min_sample:
            return None

        # An absolute threshold is still a statistic. Comparing the *observed* rate
        # against the limit fires on three errors in twenty requests, which a variant
        # with a true 5% rate produces about one time in thirteen -- and that was
        # measured, not imagined: it was the whole of a 12% false rollback rate against
        # a nominal 5% alpha, arriving through the guardrail rather than the test.
        #
        # So the guardrail fires when the *lower* bound on the rate clears the limit:
        # when the traffic seen is enough to say the true rate is over the line. It is
        # still absolute (no comparison with the baseline) and still fast (a 25% rate
        # clears a 10% limit within a few tens of requests), and it no longer confuses
        # noise for a breach.
        lower, _ = wilson_bounds(candidate.errors, candidate.requests)
        if lower > settings.max_error_rate:
            return Decision(
                verdict=Verdict.ROLLBACK,
                reason=Reason.GUARDRAIL_ERRORS,
                detail=(
                    f"candidate error rate {candidate.error_rate:.1%} over {candidate.requests} "
                    f"requests, with a lower bound of {lower:.1%}, clears the absolute limit of "
                    f"{settings.max_error_rate:.1%}. No comparison with the baseline and no waiting "
                    f"for the full test: a rate this high does not need one."
                ),
                baseline=baseline,
                candidate=candidate,
            )

        # The same problem in the latency guardrail, with a different shape. A
        # nearest-rank p99 over twenty samples *is* the maximum, so one slow request
        # trips it. Requiring a minimum count of breaching requests -- and at least the
        # one per cent the p99 is supposed to represent -- keeps a single outlier from
        # rolling back a deployment.
        breaches = candidate.slow_requests
        needed = max(settings.guardrail_min_breaches, math.ceil(0.01 * candidate.requests))
        if candidate.latency_p99_ms > settings.max_p99_ms and breaches >= needed:
            return Decision(
                verdict=Verdict.ROLLBACK,
                reason=Reason.GUARDRAIL_LATENCY,
                detail=(
                    f"candidate p99 latency {candidate.latency_p99_ms:.0f}ms exceeds the absolute "
                    f"limit of {settings.max_p99_ms:.0f}ms, with {breaches} of {candidate.requests} "
                    f"requests over it ({needed} needed, so a single outlier cannot do this)"
                ),
                baseline=baseline,
                candidate=candidate,
            )
        return None


def naive_decide(
    baseline_reference: str,
    candidate_reference: str,
    observations: Sequence[Observation],
    min_sample: int = 200,
) -> Decision:
    """The rule this repository exists to argue against. Kept, and exercised.

    `promote if the canary's error rate is no higher than the baseline's, once
    there are enough requests`. It is short, it is what gets written first, and
    `scripts/aa_demo.py` shows it reaching a verdict in the large majority of
    deployments where the two models are *identical*.

    Never called from the gateway. It exists so the comparison in the demo is
    between two rules over one pipeline rather than between two pipelines.
    """
    live = [item for item in observations if item.role is not Role.SHADOW]
    baseline = summarise(baseline_reference, live)
    candidate = summarise(candidate_reference, live)
    if candidate.requests < min_sample or baseline.requests < min_sample:
        return Decision(
            verdict=Verdict.HOLD,
            reason=Reason.INSUFFICIENT_SAMPLE,
            detail="not enough requests yet",
            baseline=baseline,
            candidate=candidate,
        )
    if candidate.error_rate <= baseline.error_rate:
        return Decision(
            verdict=Verdict.PROMOTE,
            reason=Reason.NON_INFERIOR,
            detail=f"{candidate.error_rate:.3%} <= {baseline.error_rate:.3%}",
            baseline=baseline,
            candidate=candidate,
        )
    return Decision(
        verdict=Verdict.ROLLBACK,
        reason=Reason.INFERIOR,
        detail=f"{candidate.error_rate:.3%} > {baseline.error_rate:.3%}",
        baseline=baseline,
        candidate=candidate,
    )
