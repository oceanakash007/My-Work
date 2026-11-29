#!/usr/bin/env python3
"""Build the synthetic dataset in `data/`. Deterministic, and full of traps.

Every row here is invented. There is no real customer, merchant or transaction,
and the generator is committed so the data can be reviewed as *code* rather than
as three parquet files nobody can inspect.

The traps are the point. A feature store that is only tested on well-behaved
data passes every test and leaks in production, so this dataset contains, each
for a stated reason:

1.  **A late-arriving risk score.** `merchant_risk` rows have `event_time` on the
    day they describe and `created_at` three days later, because that is when the
    batch job that computes them runs. Any training row dated inside that gap
    must not see the score. This is the trap: the score is *strongly* predictive
    of the label, so a join that ignores `created_at` produces a beautiful model
    and a worthless one.

2.  **A profile change exactly on a label timestamp.** `customer_profile` has a
    row whose `event_time` equals a label's `as_of` to the second, which forces
    the boundary question to be answered deliberately: `<=`, because the value
    was true at that instant.

3.  **A customer whose last transaction is long past the TTL.** Reading a 7-day
    transaction count for them must give *nothing*, not the count from 2025.

4.  **A customer with no feature rows at all**, and **a merchant whose pipeline
    is forty days behind**. Both must produce nulls in the training set, and the
    null rate must say so rather than a default quietly standing in for them.

5.  **Two rows for the same entity at the same second.** Without a deterministic
    tie-break the join result depends on file order, which means a training set
    that cannot be reproduced. The tie-break is `created_at`, then the source
    row index.

6.  **A merchant whose score was corrected.** Two rows with the same
    `event_time` and different `created_at`: the first estimate, and a
    restatement six days later. A read at an instant between them must see the
    first; a read after both must see the second. This is the case that tells a
    bitemporal store from a store that merely has two timestamp columns.

    python scripts/make_dataset.py           # writes data/
    python scripts/make_dataset.py --check   # exits 1 if data/ is out of date
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"

# A fixed clock. "now" in a dataset makes every expected value in the golden set
# expire silently, and a golden set that rots is a golden set people delete.
EPOCH = datetime(2026, 3, 1, tzinfo=UTC)
SEED = 20260301

CUSTOMERS = [f"c{index:03d}" for index in range(1, 41)]
MERCHANTS = [f"m{index:02d}" for index in range(1, 13)]

# The customer with no features at all (trap 4) and the one who went quiet
# (trap 3). Named so the golden set can refer to them by name.
SILENT_CUSTOMER = "c040"
DORMANT_CUSTOMER = "c039"
BOUNDARY_CUSTOMER = "c001"
TIED_CUSTOMER = "c002"
RESTATED_MERCHANT = "m01"
LATE_MERCHANT = "m02"


def _day(offset: int, hour: int = 0, minute: int = 0) -> datetime:
    return EPOCH + timedelta(days=offset, hours=hour, minutes=minute)


def customer_profile() -> pd.DataFrame:
    """Slowly-changing attributes. Computed in-stream, so created == event."""
    rows: list[dict[str, object]] = []
    generator = np.random.default_rng(SEED)
    for index, customer in enumerate(CUSTOMERS):
        if customer == SILENT_CUSTOMER:
            continue  # trap 4: no rows at all, anywhere.
        signup = _day(-400 + index * 3)
        rows.append(
            {
                "customer_id": customer,
                "event_time": signup,
                "created_at": signup,
                "tenure_days": 0,
                "plan": "standard" if index % 3 else "premium",
                "home_region": ["EMEA", "NA", "APAC"][index % 3],
            }
        )
        # An upgrade partway through the window.
        upgrade = _day(-40 + (index % 17))
        rows.append(
            {
                "customer_id": customer,
                "event_time": upgrade,
                "created_at": upgrade,
                "tenure_days": (upgrade - signup).days,
                "plan": "premium" if index % 3 else "standard",
                "home_region": ["EMEA", "NA", "APAC"][index % 3],
            }
        )

    # Trap 2: an event exactly on a label timestamp (labels are at 12:00).
    boundary = _day(10, hour=12)
    rows.append(
        {
            "customer_id": BOUNDARY_CUSTOMER,
            "event_time": boundary,
            "created_at": boundary,
            "tenure_days": 430,
            "plan": "enterprise",
            "home_region": "EMEA",
        }
    )
    # Trap 5: two rows at the same second, different created_at. The later
    # `created_at` is the winner for any read that can see both.
    tie = _day(12, hour=9)
    rows.append(
        {
            "customer_id": TIED_CUSTOMER,
            "event_time": tie,
            "created_at": tie,
            "tenure_days": 111,
            "plan": "standard",
            "home_region": "NA",
        }
    )
    rows.append(
        {
            "customer_id": TIED_CUSTOMER,
            "event_time": tie,
            "created_at": tie + timedelta(minutes=5),
            "tenure_days": 111,
            "plan": "premium",
            "home_region": "NA",
        }
    )
    frame = pd.DataFrame(rows)
    _ = generator  # the profile table is fully determined; the rng is for the others
    return frame.sort_values(["customer_id", "event_time", "created_at"]).reset_index(drop=True)


def customer_txn_7d() -> pd.DataFrame:
    """A rolling 7-day aggregate, recomputed nightly.

    `created_at` is the following 02:00: the job runs after midnight, so a
    feature describing the 14th is not knowable until the 15th. Five and a half
    hours of every day are a window in which a naive join invents information.
    """
    generator = np.random.default_rng(SEED + 1)
    rows: list[dict[str, object]] = []
    for index, customer in enumerate(CUSTOMERS):
        if customer == SILENT_CUSTOMER:
            continue
        last_day = 3 if customer == DORMANT_CUSTOMER else 30  # trap 3: goes quiet early
        base = 2 + (index % 5)
        for day in range(0, last_day):
            event = _day(day, hour=23, minute=59)
            rows.append(
                {
                    "customer_id": customer,
                    "event_time": event,
                    "created_at": event + timedelta(hours=2, minutes=1),
                    "txn_count_7d": int(base + generator.integers(0, 4)),
                    "txn_amount_7d": round(float(base * 37.5 + generator.uniform(0, 80)), 2),
                }
            )
    return pd.DataFrame(rows).sort_values(["customer_id", "event_time"]).reset_index(drop=True)


def merchant_risk() -> pd.DataFrame:
    """The trap that the whole repository exists to catch.

    A merchant risk score *about* day N, computed by a job that runs on day N+3.
    It is deliberately the strongest signal in the dataset, so that a join which
    ignores `created_at` produces a visibly better model — which is exactly what
    makes this failure mode survive code review.
    """
    generator = np.random.default_rng(SEED + 2)
    rows: list[dict[str, object]] = []
    for index, merchant in enumerate(MERCHANTS):
        # Mean-reverting, not a constant with noise and not a free random walk.
        # This choice is load-bearing for the demonstration in
        # `scripts/leakage_demo.py`:
        #
        #   * constant per merchant → last week's score predicts this week's
        #     label as well as today's does, the correct join scores as highly as
        #     the leaking one, and the leak is invisible;
        #   * free random walk → the level persists, merchant identity carries
        #     the signal, and the leak is again mostly invisible.
        #
        # An AR(1) with φ = 0.35 decays to 0.04 over the three days of pipeline
        # latency: today's score is largely unknowable in advance, last week's is
        # weakly useful. That is the real shape of a risk feature, and it makes
        # the gap between the two joins something you can see rather than
        # something you have to be told.
        # Squashed through a logistic rather than clipped into range. Clipping put
        # a fifth of all scores exactly on the 0.02 floor, which is not what a risk
        # score looks like and would have made a chunk of the dataset's rows
        # indistinguishable from each other -- including, by coincidence, two
        # merchants in the worked example, which is how the bug was noticed.
        shock = generator.normal(0.0, 1.10)
        level = -0.95 + 0.16 * (index % 5)
        for day in range(-6, 31):
            # A stall, and it is what makes trap 6 observable at all. With a row
            # every day, the restatement of the 7th can never be the *latest*
            # knowable row: by the time the correction lands on the 16th, the rows
            # for the 12th and 13th have already arrived and superseded it. So this
            # merchant's pipeline stops for eight days -- which is what a stalled
            # job looks like -- leaving the 7th as the newest event on record while
            # the correction to it arrives.
            if merchant == RESTATED_MERCHANT and 8 <= day <= 15:
                continue
            event = _day(day)
            # trap 1: three days of latency on every row -- except for the one
            # merchant whose pipeline is simply broken (below).
            latency = timedelta(days=40) if merchant == LATE_MERCHANT else timedelta(days=3, hours=4)
            shock = 0.35 * shock + generator.normal(0.0, 1.10)
            score = float(1.0 / (1.0 + np.exp(-(level + shock))))
            rows.append(
                {
                    "merchant_id": merchant,
                    "event_time": event,
                    "created_at": event + latency,
                    "risk_score": round(score, 4),
                    "chargeback_rate_30d": round(score * 0.4, 4),
                }
            )

    # Trap 6: a restatement. The walk already produced a row for this event_time
    # -- that is the first estimate -- and this is the correction, landing six
    # days after it. One event_time, two `created_at` values, two different
    # answers depending on *when you ask*. A store that merely has two timestamp
    # columns gets this wrong; a bitemporal one gets the first estimate before the
    # 16th and 0.66 after it.
    #
    # Note what is deliberately *not* done here: the first estimate is not
    # overwritten. An overwrite would make the earlier training rows
    # unreproducible, which is the thing a versioned store exists to prevent.
    # The last event before the stall, so that it stays the newest row on record
    # while its correction arrives.
    event = _day(7)
    first = next(
        row for row in rows if row["merchant_id"] == RESTATED_MERCHANT and row["event_time"] == event
    )
    rows.append(
        {
            "merchant_id": RESTATED_MERCHANT,
            "event_time": event,
            "created_at": event + timedelta(days=9, hours=4),
            "risk_score": 0.6600,
            "chargeback_rate_30d": 0.2640,
        }
    )
    assert first["created_at"] == event + timedelta(days=3, hours=4), (
        "the restatement must land after the first estimate, or the trap is not a trap"
    )
    return pd.DataFrame(rows).sort_values(["merchant_id", "event_time", "created_at"]).reset_index(drop=True)


def labels() -> pd.DataFrame:
    """The spine: one row per decision, with the instant the decision was made.

    The label depends on the merchant's *true* risk — which the score reveals
    only after the fact. That is what makes the leaked training set score better:
    it is shown the answer.
    """
    generator = np.random.default_rng(SEED + 3)
    risk = merchant_risk()
    # The label has two drivers, and the difference between them is the lesson.
    #
    #   * The merchant's risk *on the day of the decision* — real, and exactly
    #     the number that does not exist yet. A join filtering only on
    #     `event_time <= as_of` hands the model this number.
    #   * The customer's recent transaction count — also real, and knowable two
    #     hours after midnight.
    #
    # So the honest model is weaker than the leaking one but not useless, which
    # is the truthful version of this story. A dataset where the correct join
    # predicts nothing would make the leak look like the only way to build
    # anything.
    same_day: dict[tuple[str, pd.Timestamp], float] = {
        (str(merchant), pd.Timestamp(event).normalize()): float(score)
        for merchant, event, score in zip(
            risk["merchant_id"], risk["event_time"], risk["risk_score"], strict=True
        )
    }
    txn = customer_txn_7d()
    counts: dict[tuple[str, pd.Timestamp], int] = {
        (str(customer), pd.Timestamp(event).normalize()): int(count)
        for customer, event, count in zip(
            txn["customer_id"], txn["event_time"], txn["txn_count_7d"], strict=True
        )
    }
    rows: list[dict[str, object]] = []
    for day in range(0, 30):
        for index in range(12):
            customer = CUSTOMERS[(day * 7 + index * 3) % len(CUSTOMERS)]
            merchant = MERCHANTS[(day * 5 + index) % len(MERCHANTS)]
            today = pd.Timestamp(_day(day)).normalize()
            yesterday = pd.Timestamp(_day(day - 1)).normalize()
            score = same_day.get((merchant, today), 0.30)
            recent = counts.get((customer, yesterday), 3)
            probability = float(np.clip(0.70 * score + 0.075 * (recent - 3), 0.02, 0.95))
            rows.append(
                {
                    "customer_id": customer,
                    "merchant_id": merchant,
                    "as_of": _day(day, hour=12),
                    "is_fraud": int(generator.uniform() < probability),
                }
            )
    return pd.DataFrame(rows)


TABLES = {
    "customer_profile.parquet": customer_profile,
    "customer_txn_7d.parquet": customer_txn_7d,
    "merchant_risk.parquet": merchant_risk,
    "labels.parquet": labels,
}


def build(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for filename, builder in TABLES.items():
        frame = builder()
        frame.to_parquet(root / filename, index=False)


def fingerprint(root: Path) -> dict[str, str]:
    """Hash the *contents*, not the bytes.

    Parquet is not byte-reproducible across library versions — page layout and
    metadata move — so comparing files would report a difference on every pyarrow
    upgrade. Comparing a canonical CSV rendering compares what the data says.
    """
    out: dict[str, str] = {}
    for filename in TABLES:
        frame = pd.read_parquet(root / filename)
        canonical = frame.sort_values(list(frame.columns)).to_csv(index=False)
        out[filename] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="build or verify the synthetic dataset")
    parser.add_argument("--check", action="store_true", help="verify data/ matches this script")
    parser.add_argument("--root", type=Path, default=DATA)
    args = parser.parse_args()

    if not args.check:
        build(args.root)
        for filename in TABLES:
            frame = pd.read_parquet(args.root / filename)
            print(f"wrote {filename:28} {len(frame):5d} rows")
        return 0

    missing = [name for name in TABLES if not (args.root / name).exists()]
    if missing:
        print(f"missing: {missing}; run scripts/make_dataset.py", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as directory:
        expected_root = Path(directory) / "data"
        build(expected_root)
        expected, actual = fingerprint(expected_root), fingerprint(args.root)
    differences = [name for name in TABLES if expected[name] != actual[name]]
    if differences:
        for name in differences:
            print(f"{name} differs from what this script builds", file=sys.stderr)
        print("run scripts/make_dataset.py to rebuild", file=sys.stderr)
        return 1
    print(f"data/ matches this script ({len(TABLES)} tables)")
    _ = shutil  # kept for the copy path used when regenerating into a temp root
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
