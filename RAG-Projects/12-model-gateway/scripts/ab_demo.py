#!/usr/bin/env python3
"""The other half of the argument: the corrected rule still catches a bad model.

`scripts/aa_demo.py` shows the naive rule concluding something in every deployment
where the canary is byte-identical to the baseline. On its own that is an incomplete
argument, because a rule that returns "hold" unconditionally would pass it. So this
script runs the cases where there *is* something to find, and reports how often each
rule finds it and how much traffic a bad model serves before it is stopped.

Three scenarios, each with a known right answer:

* **catastrophic** — a quarter of requests fail. The right answer is "stop now", and
  no statistics are required to know it. This is what the guardrail is for, and it is
  why a statistical rule being deliberately slow is acceptable.
* **genuinely worse** — the error rate roughly doubles, from 5% to 11%. Beyond the
  2% non-inferiority margin, so the right answer is rollback, and the interesting
  number is how much traffic it costs to be sure. It is thousands, not tens: 11% is
  only just over the 10% absolute limit, so the guardrail has to accumulate evidence
  before its lower bound clears the threshold, and the statistical test cannot run at
  all until the derived sample has arrived.
* **within the margin** — 5% to 6%, inside the declared margin. The right answer is
  promote: the margin is a statement that a degradation this small is acceptable, and
  a rule that rolls back here is a rule that never ships anything.

The last scenario is the one that makes the margin real. Without it a reader could
reasonably conclude that the safest margin is zero — and a gateway with a zero margin
rejects every candidate, gets switched off, and is replaced by somebody promoting by
hand on a Friday.

    python scripts/ab_demo.py
    python scripts/ab_demo.py --json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import mgate.predictors  # noqa: E402, F401 - registers the allow-listed implementations
from mgate.decide import DecisionEngine, naive_decide  # noqa: E402
from mgate.logging_setup import configure_logging  # noqa: E402
from mgate.models import Observation, Role, Verdict  # noqa: E402
from mgate.settings import build_settings  # noqa: E402

BASELINE = "fraud:v2"
CANDIDATE = "fraud:v3"


# Each scenario carries its own traffic budget, and the differences are the point.
#
# `per_look` is how many candidate requests arrive between evaluations, so it sets
# how *finely* the rule can react. Ten is enough for the guardrail to fire at its
# minimum sample of ten while the statistical test is still waiting for sixty —
# which is the separation between the two mechanisms, and it is invisible at a
# coarser granularity.
#
# `within_margin` gets an order of magnitude more traffic because promoting is
# genuinely harder than rolling back: concluding "this is not worse than the margin
# allows" requires the confidence interval to fit inside the margin, and that needs
# roughly (z * SE / slack)² requests. The asymmetry is a feature, not an accident —
# see the note this script prints.
@dataclass(frozen=True)
class Scenario:
    """One deployment shape with a known right answer.

    A dataclass rather than a dict of `object`, because the alternative -- and this is
    what was here first -- is a `dict[str, object]` whose every read needs a `float(...)`
    or an `int(...)` to get past the type checker. Those casts silence the checker without
    telling the reader anything, and one of them being wrong (an `int()` around a rate) is
    exactly the kind of mistake a type checker exists to catch.
    """

    baseline: float
    candidate: float
    expect: Verdict
    per_look: int
    """Candidate requests between evaluations: how *finely* the rule can react.

    Ten is enough for the guardrail to fire at its minimum sample of ten while the
    statistical test is still waiting for sixty -- which is the separation between the two
    mechanisms, and it is invisible at a coarser granularity."""
    looks: int


SCENARIOS: dict[str, Scenario] = {
    "catastrophic": Scenario(baseline=0.05, candidate=0.25, expect=Verdict.ROLLBACK, per_look=10, looks=60),
    # 2,100 requests of budget, and it needs them. The sample gate asks for 1,743 per arm
    # at a 5% baseline and a 2% margin -- derived, not chosen -- so a rule that concluded
    # here in "tens of requests" would be a rule that had skipped the gate. An earlier
    # version of this script gave the scenario 600 requests, which meant the statistical
    # test never ran and the only rollbacks came from the guardrail. The demonstration
    # looked fine and was measuring the guardrail twice.
    "genuinely_worse": Scenario(
        baseline=0.05, candidate=0.11, expect=Verdict.ROLLBACK, per_look=30, looks=70
    ),
    # An order of magnitude more traffic, because promoting is genuinely harder than
    # rolling back: "not worse than the margin allows" requires the confidence interval to
    # fit inside the margin, which needs roughly (z * SE / slack)** 2 requests. The
    # asymmetry is a feature -- see the note this script prints.
    "within_margin": Scenario(baseline=0.05, candidate=0.06, expect=Verdict.PROMOTE, per_look=400, looks=20),
}


@dataclass
class TrialOutcome:
    """What each rule concluded, and how much traffic it took to get there."""

    naive_verdict: Verdict = Verdict.HOLD
    naive_requests: int | None = None
    corrected_verdict: Verdict = Verdict.HOLD
    corrected_requests: int | None = None
    corrected_reason: str | None = None


@dataclass
class Summary:
    """One scenario over many trials. The row printed, and the JSON emitted."""

    scenario: str
    baseline_error_rate: float
    candidate_error_rate: float
    expected: str
    traffic_budget: int
    naive_correct: float
    corrected_correct: float
    median_candidate_requests_to_decide: int | None
    reasons: dict[str, int] = field(default_factory=dict)

    def dump(self) -> dict[str, object]:
        return asdict(self)


def run_trial(
    seed: int,
    baseline_rate: float,
    candidate_rate: float,
    per_look: int,
    looks: int,
) -> TrialOutcome:
    """One deployment, judged by both rules, on the same traffic.

    Returns each rule's verdict and the number of *candidate* requests served before
    it reached one. That second number is the cost of a slow rule: every request in
    it was served by a model somebody has since decided to remove.
    """
    generator = random.Random(seed)
    settings = build_settings("test")
    settings.decision.max_looks = looks
    engine = DecisionEngine(settings.decision)

    seen: list[Observation] = []
    outcome = TrialOutcome()
    candidate_requests = 0

    for look in range(looks):
        for index in range(per_look):
            seen.append(
                Observation(
                    request_id=f"{look}-{index}-b",
                    reference=BASELINE,
                    role=Role.BASELINE,
                    ok=generator.random() >= baseline_rate,
                    latency_ms=8.0 + generator.random() * 4,
                )
            )
            seen.append(
                Observation(
                    request_id=f"{look}-{index}-c",
                    reference=CANDIDATE,
                    role=Role.CANARY,
                    ok=generator.random() >= candidate_rate,
                    latency_ms=8.0 + generator.random() * 4,
                )
            )
            candidate_requests += 1

        if outcome.naive_verdict is Verdict.HOLD:
            naive = naive_decide(BASELINE, CANDIDATE, seen, min_sample=settings.decision.min_sample)
            if naive.verdict is not Verdict.HOLD:
                outcome.naive_verdict = naive.verdict
                outcome.naive_requests = candidate_requests
        if outcome.corrected_verdict is Verdict.HOLD:
            corrected = engine.decide(BASELINE, CANDIDATE, seen)
            if corrected.verdict is not Verdict.HOLD:
                outcome.corrected_verdict = corrected.verdict
                outcome.corrected_requests = candidate_requests
                outcome.corrected_reason = corrected.reason.value
        if outcome.naive_verdict is not Verdict.HOLD and outcome.corrected_verdict is not Verdict.HOLD:
            break
    return outcome


def summarise(scenario: str, trials: int) -> Summary:
    spec = SCENARIOS[scenario]
    naive_right = corrected_right = 0
    corrected_costs: list[int] = []
    reasons: dict[str, int] = {}

    for trial in range(trials):
        outcome = run_trial(
            seed=4000 + trial,
            baseline_rate=spec.baseline,
            candidate_rate=spec.candidate,
            per_look=spec.per_look,
            looks=spec.looks,
        )
        if outcome.naive_verdict is spec.expect:
            naive_right += 1
        if outcome.corrected_verdict is spec.expect:
            corrected_right += 1
            if outcome.corrected_requests is not None:
                corrected_costs.append(outcome.corrected_requests)
        if outcome.corrected_reason:
            reasons[outcome.corrected_reason] = reasons.get(outcome.corrected_reason, 0) + 1

    return Summary(
        scenario=scenario,
        baseline_error_rate=spec.baseline,
        candidate_error_rate=spec.candidate,
        expected=spec.expect.value,
        traffic_budget=spec.per_look * spec.looks,
        naive_correct=round(naive_right / trials, 4),
        corrected_correct=round(corrected_right / trials, 4),
        median_candidate_requests_to_decide=(
            None if not corrected_costs else sorted(corrected_costs)[len(corrected_costs) // 2]
        ),
        reasons=reasons,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=120)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    configure_logging("ERROR")
    results = [summarise(name, args.trials) for name in SCENARIOS]

    if args.json:
        print(json.dumps({"trials": args.trials, "scenarios": [r.dump() for r in results]}, indent=2))
    else:
        print()
        print(f"  {args.trials} deployments per scenario. 'correct' means the rule reached the")
        print("  verdict the scenario was built to deserve.")
        print()
        print(f"  {'scenario':18}{'rates':>12}{'expected':>10}{'naive':>8}{'corrected':>11}{'requests':>10}")
        for result in results:
            rates = f"{result.baseline_error_rate:.0%}→{result.candidate_error_rate:.0%}"
            cost = result.median_candidate_requests_to_decide
            print(
                f"  {result.scenario:18}{rates:>12}{result.expected:>10}"
                f"{result.naive_correct:8.0%}{result.corrected_correct:11.0%}"
                f"{('—' if cost is None else f'{cost:,}'):>10}"
            )
        print()
        print("  'requests' is the median number of candidate requests before the corrected")
        print("  rule concluded. Read the three of them together, because the asymmetry is")
        print("  the design:")
        print()
        print("  * A catastrophic candidate is stopped in tens of requests, by a guardrail")
        print("    that compares against an absolute threshold and runs no test at all. A")
        print("    quarter of requests failing is not a hypothesis.")
        print("  * A real but moderate regression costs two orders of magnitude more,")
        print("    because it has to be *measured*: the sample gate asks for the number of")
        print("    requests the margin actually requires, and 11% is close enough to the")
        print("    10% absolute limit that the guardrail is not confident either.")
        print("  * *Promoting* a candidate costs thousands, because concluding 'not worse")
        print("    than the margin allows' needs the confidence interval to fit inside the")
        print("    margin — a far stronger claim than 'looks fine so far'.")
        print()
        print("  Rolling back is cheap and promoting is expensive. That is the right risk")
        print("  posture for a system that changes what production does, and it is the")
        print("  opposite of the naive rule, which does both instantly and neither")
        print("  reliably.")
        print()
        print("  The 'within_margin' row is what makes the margin real: a 1-point")
        print("  degradation is inside the declared 2-point margin, so promotion is correct.")
        print("  Set the margin to zero and this row becomes a rollback — a gateway that")
        print("  ships nothing, gets switched off, and is replaced by somebody promoting by")
        print("  hand on a Friday.")
        print()

    # CI checks these. The naive rule is not required to be wrong everywhere — on a
    # catastrophic regression it is right, and pretending otherwise would be
    # overstating the case.
    by_name = {result.scenario: result for result in results}
    if by_name["genuinely_worse"].corrected_correct < 0.80:
        print(
            f"FAILED: the corrected rule caught a genuine regression only "
            f"{by_name['genuinely_worse'].corrected_correct:.0%} of the time",
            file=sys.stderr,
        )
        return 1
    if by_name["catastrophic"].corrected_correct < 0.99:
        print("FAILED: the guardrail did not stop a catastrophic candidate", file=sys.stderr)
        return 1
    catastrophic_cost = by_name["catastrophic"].median_candidate_requests_to_decide
    worse_cost = by_name["genuinely_worse"].median_candidate_requests_to_decide
    if catastrophic_cost is None or worse_cost is None or catastrophic_cost >= worse_cost:
        # The guardrail must remain strictly cheaper than the statistical test. If it
        # stops being so, the two mechanisms have collapsed into one and the reason
        # for separating them has gone.
        print(
            "FAILED: the guardrail is no longer faster than the statistical test, so the "
            "separation between them has stopped mattering",
            file=sys.stderr,
        )
        return 1
    if by_name["within_margin"].corrected_correct < 0.70:
        print(
            f"FAILED: the corrected rule promoted a within-margin candidate only "
            f"{by_name['within_margin'].corrected_correct:.0%} of the time, so the margin "
            "is not doing anything",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
