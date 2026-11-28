#!/usr/bin/env python3
"""Two annotators who are not reading the items, and the number that says they are.

    python scripts/prevalence_demo.py
    python scripts/prevalence_demo.py --json

This is the argument of the repository in one table. Two simulated annotators ignore the item
entirely and guess the majority class with the class's own frequency. They know nothing about the
data, about each other, or about the guideline. Then:

* **raw percent agreement** -- the number annotation tools report and dataset cards quote -- rises
  with the imbalance, reaching 90% on a task that is 95% one class;
* **Krippendorff's alpha** stays at zero, which is the truth.

A team with a "ship at 80% agreement" rule ships this. The rule is not unusual; it is close to
industry default, and it is satisfied by a pool of annotators who are asleep.

The second half is the necessary other side: the same measurements on annotators who *are* doing
the work, so the reader can see that the corrected coefficient is not simply pessimistic. A
coefficient that always said zero would pass the first half of this argument too.

CI runs this and fails if either half stops holding.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from labelq.agreement import (
    bootstrap_interval,
    cohen_kappa,
    krippendorff_alpha,
    raw_agreement,
    scott_pi,
)

ITEMS = 2000


@dataclass
class Row:
    """One majority-class share, measured five ways."""

    majority_share: float
    reading_the_items: bool
    raw_agreement: float
    alpha: float
    kappa: float
    pi: float
    prevalence_index: float
    interval: tuple[float, float]

    def dump(self) -> dict[str, object]:
        return asdict(self)


def measure(majority_share: float, accuracy: float | None, seed: int) -> Row:
    """Simulate two annotators on a two-class task.

    `accuracy is None` means they ignore the item and draw from the class distribution: the
    construction where the right answer is known in advance to be "no reliability at all". An
    `accuracy` means they read the item and get it right that often.
    """
    generator = random.Random(seed)
    mix = [majority_share, 1.0 - majority_share]
    labels = ["neg", "pos"]
    units: list[dict[str, str]] = []
    for _ in range(ITEMS):
        truth = generator.choices(labels, weights=mix, k=1)[0]
        unit: dict[str, str] = {}
        for who in ("a", "b"):
            if accuracy is None:
                unit[who] = generator.choices(labels, weights=mix, k=1)[0]
            elif generator.random() < accuracy:
                unit[who] = truth
            else:
                unit[who] = "pos" if truth == "neg" else "neg"
        units.append(unit)
    result = krippendorff_alpha(units)
    return Row(
        majority_share=majority_share,
        reading_the_items=accuracy is not None,
        raw_agreement=round(raw_agreement(units), 4),
        alpha=round(result.coefficient, 4),
        kappa=round(cohen_kappa(units).coefficient, 4),
        pi=round(scott_pi(units).coefficient, 4),
        prevalence_index=round(result.prevalence_index, 4),
        interval=tuple(round(value, 4) for value in bootstrap_interval(units, resamples=300)),  # type: ignore[arg-type]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    guessing = [
        measure(share, None, seed=700 + index) for index, share in enumerate((0.5, 0.7, 0.9, 0.95, 0.99))
    ]
    working = [measure(share, 0.95, seed=800 + index) for index, share in enumerate((0.5, 0.9, 0.95))]

    if args.json:
        payload = {
            "guessing": [row.dump() for row in guessing],
            "working": [row.dump() for row in working],
        }
        print(json.dumps(payload, indent=2))
    else:
        print()
        print(f"  {ITEMS} items, two annotators, two classes.")
        print()
        print("  NOT READING THE ITEMS — each one guesses with the class frequencies.")
        print(f"  {'majority class':>16}{'raw agreement':>16}{'alpha':>10}{'kappa':>9}{'Scott pi':>10}")
        for row in guessing:
            print(
                f"  {row.majority_share:>15.0%}{row.raw_agreement:>16.1%}{row.alpha:>10.3f}"
                f"{row.kappa:>9.3f}{row.pi:>10.3f}"
            )
        print()
        print("  Raw agreement climbs to 90% and past it. The corrected coefficients stay at zero,")
        print("  because zero is the amount of information these annotators have produced.")
        print()
        print("  READING THE ITEMS — 95% accurate each.")
        print(f"  {'majority class':>16}{'raw agreement':>16}{'alpha':>10}{'kappa':>9}{'Scott pi':>10}")
        for row in working:
            print(
                f"  {row.majority_share:>15.0%}{row.raw_agreement:>16.1%}{row.alpha:>10.3f}"
                f"{row.kappa:>9.3f}{row.pi:>10.3f}"
            )
        print()
        print("  The corrected coefficient is not merely pessimistic: it rises when there is")
        print("  something to measure — 0.82 on the balanced task. But read down the column, because")
        print("  the same 95%-accurate annotators score 0.64 when the task is 90% one class and 0.44")
        print("  when it is 95%. Both are below the 0.667 floor this pipeline ships at, and nobody")
        print("  got worse at their job between the rows.")
        print()
        print("  That is the prevalence paradox, and it is not a bug in the coefficient. On a task")
        print("  where almost everything is one class, being right 95% of the time is close to what")
        print("  answering 'neg' always would achieve, so the evidence that these annotators can")
        print("  tell the classes apart is genuinely thin. The responses that work are resampling")
        print("  the pool towards the rare class, or measuring on the subset where the decision is")
        print("  actually made. The response that does not work is lowering the floor.")
        print()
        print("  `prevalence_index` is reported next to every coefficient for exactly this reason:")
        print("  a low alpha with a high prevalence index is a different problem from a low alpha")
        print("  with a balanced corpus, and they need opposite fixes.")
        print()

    # CI checks these. They are the claims the README makes.
    lopsided = next(row for row in guessing if row.majority_share == 0.95)
    if lopsided.raw_agreement < 0.85:
        print(
            f"FAILED: raw agreement on the 95% task was {lopsided.raw_agreement:.1%}, and the whole "
            "argument is that this number looks like success",
            file=sys.stderr,
        )
        return 1
    if abs(lopsided.alpha) > 0.05:
        print(
            f"FAILED: alpha on random labelling was {lopsided.alpha:.3f}, not ~0. The correction is "
            "not correcting.",
            file=sys.stderr,
        )
        return 1
    balanced_working = next(row for row in working if row.majority_share == 0.5)
    if balanced_working.alpha < 0.8:
        print(
            f"FAILED: annotators who are 95% accurate on a balanced task scored "
            f"{balanced_working.alpha:.3f}. A coefficient that never rises would pass the first "
            "half of this demonstration, so this half is what keeps it honest.",
            file=sys.stderr,
        )
        return 1
    if not all(row.interval[0] <= row.alpha <= row.interval[1] for row in guessing + working):
        print("FAILED: a bootstrap interval does not contain its own point estimate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
