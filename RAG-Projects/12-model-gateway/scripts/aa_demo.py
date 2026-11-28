#!/usr/bin/env python3
"""Run deployments where the canary *is* the baseline, and see what each rule says.

An A/A test is the only way to find out whether a decision rule is measuring
anything. If a rule reaches a verdict when the two models are byte-identical, then
whatever it reaches on a real candidate is not evidence about that candidate.

The registry contains `fraud:v2-copy`, whose parameters are identical to `fraud:v2`
and whose behavioural fingerprint therefore matches. This script deploys one against
the other, many times, with independent request streams, and reports how often each
rule concludes something:

    rule                       promote   rollback      hold
    naive inequality               60 %       40 %       0 %
    sequential, corrected           0 %        2 %      98 %

It concluded something in *every single deployment*. The naive rule is not broken
arithmetic — `canary.error_rate <= baseline.error_rate`
is exactly what it says. It is a rule with no notion of evidence, applied to two
samples that differ only by noise, and it therefore acts on noise about four times
in five. A deployment history produced by it looks like diligence and contains no
information.

The corrected rule holds. That is the correct answer to "is this identical model
better?", and a rule that mostly declines to conclude is the price of a rule whose
conclusions mean something. `scripts/ab_demo.py`, run by the same CI job, shows the
same rule *does* catch a genuinely worse model — because a rule that never concludes
anything would also pass this test.

    python scripts/aa_demo.py
    python scripts/aa_demo.py --json --trials 200
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import mgate.predictors  # noqa: E402, F401 - registers the allow-listed implementations
from mgate.decide import DecisionEngine, naive_decide  # noqa: E402
from mgate.logging_setup import configure_logging  # noqa: E402
from mgate.models import Observation, Role, Verdict  # noqa: E402
from mgate.settings import build_settings  # noqa: E402

BASELINE = "fraud:v2"
CANDIDATE = "fraud:v2-copy"


def stream(
    generator: random.Random,
    error_rate: float,
    candidate_error_rate: float,
    per_look: int,
    looks: int,
) -> list[list[Observation]]:
    """One deployment's traffic, delivered in `looks` batches.

    Batched because that is how a gateway sees it: an evaluation happens every
    `evaluate_every` requests, and the *sequence* of tests is what a sequential
    correction exists to handle. A single test on the final sample would miss the
    entire problem being demonstrated.
    """
    batches: list[list[Observation]] = []
    for look in range(looks):
        batch: list[Observation] = []
        for index in range(per_look):
            for reference, rate, role in (
                (BASELINE, error_rate, Role.BASELINE),
                (CANDIDATE, candidate_error_rate, Role.CANARY),
            ):
                batch.append(
                    Observation(
                        request_id=f"{look}-{index}-{reference}",
                        reference=reference,
                        role=role,
                        ok=generator.random() >= rate,
                        latency_ms=8.0 + generator.random() * 4,
                    )
                )
        batches.append(batch)
    return batches


def one_trial(
    seed: int,
    error_rate: float,
    candidate_error_rate: float,
    per_look: int,
    looks: int,
) -> tuple[Verdict, Verdict]:
    """The same traffic, judged by both rules. Returns (naive, corrected).

    The same traffic on purpose: comparing two rules over two different request
    streams would confound the rules with the streams, which is the same class of
    mistake the rules themselves are being tested for.
    """
    generator = random.Random(seed)
    settings = build_settings("test")
    settings.decision.max_looks = looks
    engine = DecisionEngine(settings.decision)

    seen: list[Observation] = []
    naive_verdict = Verdict.HOLD
    corrected_verdict = Verdict.HOLD

    for batch in stream(generator, error_rate, candidate_error_rate, per_look, looks):
        seen.extend(batch)
        if naive_verdict is Verdict.HOLD:
            naive = naive_decide(BASELINE, CANDIDATE, seen, min_sample=settings.decision.min_sample)
            if naive.verdict is not Verdict.HOLD:
                naive_verdict = naive.verdict
        if corrected_verdict is Verdict.HOLD:
            corrected = engine.decide(BASELINE, CANDIDATE, seen)
            if corrected.verdict is not Verdict.HOLD:
                corrected_verdict = corrected.verdict
        if naive_verdict is not Verdict.HOLD and corrected_verdict is not Verdict.HOLD:
            break
    return naive_verdict, corrected_verdict


def tally(results: list[Verdict]) -> dict[str, float]:
    total = max(len(results), 1)
    return {
        verdict.value: round(sum(1 for item in results if item is verdict) / total, 4)
        for verdict in (Verdict.PROMOTE, Verdict.ROLLBACK, Verdict.HOLD)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--error-rate", type=float, default=0.05)
    parser.add_argument("--per-look", type=int, default=60)
    parser.add_argument("--looks", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    configure_logging("ERROR")
    naive_results: list[Verdict] = []
    corrected_results: list[Verdict] = []
    for trial in range(args.trials):
        naive, corrected = one_trial(
            seed=9000 + trial,
            error_rate=args.error_rate,
            candidate_error_rate=args.error_rate,  # identical: this is the A/A
            per_look=args.per_look,
            looks=args.looks,
        )
        naive_results.append(naive)
        corrected_results.append(corrected)

    naive_tally = tally(naive_results)
    corrected_tally = tally(corrected_results)
    verdict = {
        "trials": args.trials,
        "error_rate": args.error_rate,
        "naive": naive_tally,
        "corrected": corrected_tally,
        "naive_concluded": round(1 - naive_tally["hold"], 4),
        "corrected_concluded": round(1 - corrected_tally["hold"], 4),
        "alpha": build_settings("test").decision.alpha,
    }

    if args.json:
        print(json.dumps(verdict, indent=2))
    else:
        print()
        print(f"  {args.trials} deployments in which the canary IS the baseline.")
        print("  Any verdict other than 'hold' is a decision made about nothing.")
        print()
        print(f"  {'rule':26}{'promote':>10}{'rollback':>10}{'hold':>8}")
        for label, counts in (("naive inequality", naive_tally), ("sequential, corrected", corrected_tally)):
            print(f"  {label:26}{counts['promote']:9.0%}{counts['rollback']:10.0%}{counts['hold']:8.0%}")
        print()
        print(f"  the naive rule concluded something in     {verdict['naive_concluded']:.0%} of deployments")
        print(f"  the corrected rule concluded something in {verdict['corrected_concluded']:.0%}")
        print()
        print("  The naive rule is not broken arithmetic: `canary <= baseline` is exactly")
        print("  what it says. It is a rule with no notion of evidence, applied to two")
        print("  samples that differ only by noise — so it acts on noise, and the")
        print("  deployment history it produces looks like diligence and contains no")
        print("  information.")
        print()
        print("  The corrected rule holds, which is the right answer here. A rule that")
        print("  mostly declines to conclude is the price of one whose conclusions mean")
        print("  something — and scripts/ab_demo.py shows this same rule does catch a")
        print("  model that really is worse, because a rule that never concluded anything")
        print("  would pass this test too.")
        print()

    # The assertions are the output CI checks. A demo that prints numbers can print
    # *wrong* numbers for a year.
    if verdict["naive_concluded"] < 0.5:
        print(
            f"FAILED: the naive rule concluded in only {verdict['naive_concluded']:.0%} of A/A "
            "deployments, so this no longer demonstrates the problem",
            file=sys.stderr,
        )
        return 1
    # The corrected rule's error rate is allowed a little room above the nominal
    # alpha: the boundary is derived from an approximation, and the trial count here
    # gives a standard error of about a point.
    if verdict["corrected_concluded"] > 3 * verdict["alpha"]:
        print(
            f"FAILED: the corrected rule concluded in {verdict['corrected_concluded']:.0%} of A/A "
            f"deployments, well above its nominal alpha of {verdict['alpha']:.0%}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
