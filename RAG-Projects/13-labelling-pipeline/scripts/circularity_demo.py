#!/usr/bin/env python3
"""Scoring an annotator against a gold label their own vote helped create.

    python scripts/circularity_demo.py
    python scripts/circularity_demo.py --json

Every annotation platform reports "agreement with gold" per annotator, and in most of them the
gold label is the majority vote of the same annotations. That makes the measurement circular: an
annotator's own label is inside the majority they are being compared against, so voting is
rewarded and the effect is largest for the annotators who deserve it least.

Four populations with known properties, each scored both ways:

* **circular** -- gold from every annotation, including the annotator being scored;
* **leave-one-out** -- gold from everybody else, which is the only honest basis.

The numbers are corrected for chance in both cases, so the gap is the circularity alone and not
the prevalence effect that `scripts/prevalence_demo.py` is about.

Read the `colluding pair` row. Two annotators submitting the same item-independent label look like
the two most reliable people in the project under a circular score, and exactly as informative as
a coin under an honest one.

CI runs this and fails if the inflation stops appearing.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from labelq.eval.harness import _circular_kappa, build_population
from labelq.quality import score_annotators
from labelq.service import LabelService
from labelq.settings import build_settings

CASES = [
    ("three_careful", "ana", "a careful annotator"),
    ("three_careless", "ana", "a careless annotator"),
    ("colluders_without_honeypots", "fay", "a colluder, outnumbered 3-2"),
    ("colluding_half_the_pool", "fay", "a colluder, half the pool"),
    ("colluding_half_the_pool", "ana", "a careful annotator, in that same batch"),
    ("disputed_consensus", "ana", "one of three wrong together"),
    ("disputed_consensus", "kit", "the one who is right, alone"),
]


@dataclass
class Row:
    population: str
    annotator: str
    description: str
    circular_kappa: float
    leave_one_out_kappa: float
    inflation: float
    honeypot_accuracy: float | None
    suspended: bool
    flags: list[str]

    def dump(self) -> dict[str, object]:
        return asdict(self)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    settings = build_settings("test")
    LabelService(settings)  # loads the corpus, so a broken checkout fails here with a clear message
    rows: list[Row] = []
    for population, annotator, description in CASES:
        annotations, items, _ = build_population(population, f"circularity|{population}")
        scores = {
            score.annotator: score
            for score in score_annotators(annotations, items, settings.quality, settings.spam)
        }
        score = scores[annotator]
        circular = _circular_kappa(annotations, settings, annotator)
        rows.append(
            Row(
                population=population,
                annotator=annotator,
                description=description,
                circular_kappa=round(circular, 4),
                leave_one_out_kappa=round(score.leave_one_out_kappa, 4),
                inflation=round(circular - score.leave_one_out_kappa, 4),
                honeypot_accuracy=score.honeypot_accuracy,
                suspended=score.suspended,
                flags=list(score.flags),
            )
        )

    if args.json:
        print(json.dumps([row.dump() for row in rows], indent=2))
    else:
        print()
        print("  Chance-corrected agreement with the gold label, computed two ways.")
        print()
        print(f"  {'who':44}{'circular':>10}{'honest':>9}{'inflated by':>13}")
        for row in rows:
            print(
                f"  {row.description:44}{row.circular_kappa:>10.3f}{row.leave_one_out_kappa:>9.3f}"
                f"{row.inflation:>13.3f}"
            )
        print()
        print("  The inflation is not a constant offset, and that is what makes a circular score")
        print("  dangerous rather than merely wrong. It is near zero for the careful annotator, who")
        print("  agrees with the consensus either way, and largest for the annotators whose own vote")
        print("  is a big share of the noise it is being compared against.")
        print()
        print("  The colluding pair is the case to look at twice. When they are half the pool, the")
        print("  majority they would be scored against IS them: a circular score reports 1.000, the")
        print("  highest in the project, for two people who never read an item. Leaving them out")
        print("  reports what they actually know, which is nothing.")
        print()
        print("  And the row below it is the cost of that batch existing at all. A careful annotator")
        print("  in a pool half made of colluders also scores near zero honestly, because their")
        print("  'independent consensus' is two colluders and one colleague. The pipeline suspends")
        print("  everybody and rejects the batch. That is the right failure -- loud, and not a")
        print("  quietly shipped dataset of the colluders' labels -- but it is a failure, and")
        print("  docs/ARCHITECTURE.md says so under 'where this stops working'.")
        print()
        print("  The last two rows are the case that keeps the rule from firing the wrong person.")
        print("  Three annotators share one misreading and agree with each other; `kit` is right and")
        print("  agrees with nobody, scoring worse than chance. The honeypots are the only")
        print("  measurement that does not depend on the consensus, and `kit` passes all of them --")
        print("  so the flag raised is `consensus_disputed` and nobody is suspended.")
        print()

    by_key = {(row.population, row.annotator): row for row in rows}

    careful = by_key[("three_careful", "ana")]
    if careful.inflation > 0.05:
        print(
            f"FAILED: a careful annotator was inflated by {careful.inflation:.3f}. The claim is that "
            "circularity flatters the bad annotators specifically, and a uniform offset would be a "
            "different and much less interesting claim.",
            file=sys.stderr,
        )
        return 1

    colluder = by_key[("colluding_half_the_pool", "fay")]
    if colluder.inflation < 0.5:
        print(
            f"FAILED: a colluder who is half the pool was inflated by only {colluder.inflation:.3f}. "
            "Either the construction has stopped being circular-friendly, or the leave-one-out "
            "score has stopped leaving anything out.",
            file=sys.stderr,
        )
        return 1
    if colluder.leave_one_out_kappa > 0.2:
        print(
            f"FAILED: the honest score for a colluder was {colluder.leave_one_out_kappa:.3f}, which is "
            "not 'carries no information'",
            file=sys.stderr,
        )
        return 1

    careless = by_key[("three_careless", "ana")]
    if careless.inflation < 0.15:
        print(
            f"FAILED: a careless annotator was inflated by only {careless.inflation:.3f}",
            file=sys.stderr,
        )
        return 1

    disputer = by_key[("disputed_consensus", "kit")]
    if disputer.suspended or "consensus_disputed" not in disputer.flags:
        print(
            f"FAILED: the annotator who is right and alone was suspended={disputer.suspended} with "
            f"flags {disputer.flags}. Firing them is the failure mode this rule exists to prevent.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
