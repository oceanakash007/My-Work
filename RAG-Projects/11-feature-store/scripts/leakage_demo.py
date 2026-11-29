#!/usr/bin/env python3
"""Train twice — once on a leaking join, once on a correct one — and compare.

This script exists because "use a point-in-time join" is advice nobody acts on
until they have seen the alternative succeed. The leaking join does not look like
a bug. It looks like a better model:

                          reported   with real features
    naive join                 0.697                0.619
    point-in-time join         0.631                0.631

All three numbers score the same rows; only the features differ. "Reported" is the
leaking pipeline's own measurement — its model on the features it trained on.
"With real features" is that same model on the same rows, with features as the
online store has them, which is all serving can ever provide.

So the leaking pipeline reports +0.066 against the honest one and delivers -0.012.
Its own number overstates what it can do by **0.078**, measured on identical rows.

Be precise about what that does and does not mean. The leak does not make the model
much worse: both pipelines share the features that carry the real signal, and the
leaked column mostly adds a misweighted one. What the leak destroys is the
*measurement*. An offline number eight points above what the model can achieve is a
number no decision can be based on — and the point-in-time pipeline's two figures
are identical by construction, because it trained on what serving will have.

There is no machine learning library here on purpose. The model is a logistic
regression fitted by gradient descent in about twenty lines of numpy, seeded and
deterministic, because the point being demonstrated is a property of the *join*
and a reader should not have to trust a dependency to see it.

    python scripts/leakage_demo.py
    python scripts/leakage_demo.py --json     # for CI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from fstore.logging_setup import configure_logging  # noqa: E402
from fstore.offline.training import TrainingBuilder  # noqa: E402
from fstore.registry import Registry  # noqa: E402
from fstore.settings import build_settings  # noqa: E402

FEATURES = ["customer_txn_7d:txn_count_7d", "customer_txn_7d:txn_amount_7d", "merchant_risk:risk_score"]
# The split instant. Everything before it trains, everything at or after it is
# the "future" the model will meet. A random split would let a row from the 20th
# train a model evaluated on the 12th, which is the same mistake as the leaking
# join wearing different clothes.
SPLIT = pd.Timestamp("2026-03-21T00:00:00Z")


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC, ties handled by average rank.

    Written out rather than imported so that the comparison at the heart of this
    script depends on nothing but numpy. Ties matter here: a model that predicts
    one constant should score 0.5, and an implementation that sorts without
    averaging tied ranks reports 1.0 for it.
    """
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ranks = np.empty(len(scores), dtype=float)
    index = 0
    while index < len(scores):
        end = index
        while end + 1 < len(scores) and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        ranks[index : end + 1] = (index + end) / 2.0 + 1.0
        index = end + 1
    positives = sorted_labels.sum()
    negatives = len(sorted_labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    return float(
        (ranks[sorted_labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    )


def fit(design: np.ndarray, labels: np.ndarray, *, steps: int = 4000, rate: float = 0.08) -> np.ndarray:
    """Logistic regression by plain gradient descent. Deterministic, no library.

    Standardised inside, because a feature measured in hundreds and one measured
    in single digits make a single learning rate wrong for both -- and the
    resulting difference would be read as a difference between the two joins.
    """
    mean = design.mean(axis=0)
    spread = design.std(axis=0)
    spread[spread == 0] = 1.0
    scaled = np.column_stack([np.ones(len(design)), (design - mean) / spread])
    weights = np.zeros(scaled.shape[1])
    for _ in range(steps):
        prediction = 1.0 / (1.0 + np.exp(-scaled @ weights))
        weights -= rate * (scaled.T @ (prediction - labels)) / len(labels)
    return np.concatenate([weights, mean, spread])


def score(model: np.ndarray, design: np.ndarray) -> np.ndarray:
    width = design.shape[1]
    weights, mean, spread = model[: width + 1], model[width + 1 : 2 * width + 1], model[2 * width + 1 :]
    scaled = np.column_stack([np.ones(len(design)), (design - mean) / spread])
    out: np.ndarray = 1.0 / (1.0 + np.exp(-scaled @ weights))
    return out


def design_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Features to a matrix, with missing values *marked* rather than guessed.

    A null here means "this was not knowable yet", and mean-imputing it silently
    replaces that fact with an average. Each column therefore gets a companion
    indicator, so the model can learn from the absence — which in this dataset is
    itself informative, and pretending otherwise would flatter the correct join.
    """
    columns: list[np.ndarray] = []
    for name in FEATURES:
        values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        missing = np.isnan(values)
        filled = np.where(missing, np.nanmean(values) if (~missing).any() else 0.0, values)
        columns.extend([filled, missing.astype(float)])
    return np.column_stack(columns)


def _split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    as_of = pd.to_datetime(frame["as_of"], utc=True)
    return frame[as_of < SPLIT], frame[as_of >= SPLIT]


def experiment(builder: TrainingBuilder, spine: pd.DataFrame) -> dict[str, float]:
    """Two models, and the asymmetry that makes this worth writing down.

    The subtlety — and the first version of this script got it wrong — is *which
    features each model is scored with*. Evaluating the leaking model on leaking
    features shows it winning everywhere, which is not a demonstration of
    anything: it is the same mistake repeated at evaluation time.

    Production does not leak. At serving time the features come from the online
    store, which contains only what has arrived. So both models are scored on the
    point-in-time features, and the leaking model's *offline* number — the one its
    author would report — is the only place the leaked column appears.
    """
    leaking_frame, _ = builder.build(spine, FEATURES, naive=True)
    correct_frame, _ = builder.build(spine, FEATURES, naive=False)

    leaking_train, _ = _split(leaking_frame)
    correct_train, correct_future = _split(correct_frame)

    labels_train = correct_train["is_fraud"].to_numpy(dtype=float)
    labels_future = correct_future["is_fraud"].to_numpy(dtype=float)

    leaking_model = fit(design_matrix(leaking_train), labels_train)
    correct_model = fit(design_matrix(correct_train), labels_train)

    return {
        "train_rows": float(len(correct_train)),
        "future_rows": float(len(correct_future)),
        # What the author of the leaking pipeline reports: trained and scored on the
        # same leaking features.
        "leaking_offline_auc": auc(
            labels_train.astype(int), score(leaking_model, design_matrix(leaking_train))
        ),
        # The same model, the same rows, features as the online store has them. Same
        # rows on purpose: comparing a training-period number with a later-period one
        # measures the leak *plus* however much easier or harder that period happened
        # to be, and the second term can be larger than the first. An earlier version
        # of this script did exactly that, and its headline number moved by a tenth
        # of an AUC point when the dataset's label weights were re-tuned.
        "leaking_realistic_auc": auc(
            labels_train.astype(int), score(leaking_model, design_matrix(correct_train))
        ),
        "correct_offline_auc": auc(
            labels_train.astype(int), score(correct_model, design_matrix(correct_train))
        ),
        # The held-out period, for both models, on real features. Secondary: it says
        # the conclusion survives out of sample, and it is not where the headline
        # comes from.
        "leaking_production_auc": auc(
            labels_future.astype(int), score(leaking_model, design_matrix(correct_future))
        ),
        "correct_production_auc": auc(
            labels_future.astype(int), score(correct_model, design_matrix(correct_future))
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args()

    configure_logging("WARNING")
    settings = build_settings("test")
    # The naive join is a leaking join by construction, so the audit that
    # normally refuses one has to be off for this script and only this script.
    settings.offline.refuse_leakage = False
    registry = Registry.load(REPO / "src" / "fstore" / "features.yaml")
    builder = TrainingBuilder(settings, registry)
    spine = pd.read_parquet(REPO / "data" / "labels.parquet")

    result = experiment(builder, spine)
    verdict = {
        **result,
        "offline_advantage_of_leaking": round(
            result["leaking_offline_auc"] - result["correct_offline_auc"], 4
        ),
        "production_advantage_of_leaking": round(
            result["leaking_production_auc"] - result["correct_production_auc"], 4
        ),
        # The headline, and the reason it is measured on identical rows: this is how
        # much the leaking pipeline's own offline number overstates what that model
        # can actually do. Nothing here varies with the difficulty of a later period.
        "leaking_offline_overstatement": round(
            result["leaking_offline_auc"] - result["leaking_realistic_auc"], 4
        ),
        "realistic_advantage_of_leaking": round(
            result["leaking_realistic_auc"] - result["correct_offline_auc"], 4
        ),
    }

    if args.json:
        print(json.dumps(verdict, indent=2))
    else:
        print()
        print("  All three columns score the SAME rows. Only the features differ.")
        print()
        print("                          reported   with real features   held-out period")
        print(
            f"  naive join            {result['leaking_offline_auc']:10.3f} "
            f"{result['leaking_realistic_auc']:20.3f} {result['leaking_production_auc']:17.3f}"
        )
        print(
            f"  point-in-time join    {result['correct_offline_auc']:10.3f} "
            f"{result['correct_offline_auc']:20.3f} {result['correct_production_auc']:17.3f}"
        )
        print()
        print(
            f"  the leaking pipeline reports    {verdict['offline_advantage_of_leaking']:+.3f} "
            "against the honest one"
        )
        print(f"  with real features it is        {verdict['realistic_advantage_of_leaking']:+.3f}")
        print(
            f"  so its own number overstates it by {verdict['leaking_offline_overstatement']:.3f} "
            "— on identical rows"
        )
        print()
        print("  'Reported' is what the leaking pipeline's author measures: the model")
        print("  scored on the same features it trained on. 'With real features' is that")
        print("  same model on the same rows, with features as the online store has them —")
        print("  which is all serving can ever provide. The merchant risk score for the day")
        print("  of the decision arrives three days later.")
        print()
        print("  The point-in-time pipeline's first two numbers are identical by")
        print("  construction: it trained on what serving will have. That is the whole")
        print("  benefit, and it is worth being precise about what it is *not*. The leak")
        print("  does not make the model much worse — both pipelines share the features")
        print("  that carry the real signal, and the leaked column mostly adds a")
        print("  misweighted one. What the leak destroys is the measurement: an offline")
        print("  number eight points above what the model can do is a number no decision")
        print("  can be based on, so nobody can tell whether the next change helped.")
        print()

    # The assertions are the script's actual output, and CI runs them. A demo that
    # merely prints numbers can print *wrong* numbers for a year.
    if not verdict["offline_advantage_of_leaking"] > 0:
        print("FAILED: the leaking pipeline no longer looks better offline", file=sys.stderr)
        return 1
    if not verdict["production_advantage_of_leaking"] < 0:
        print("FAILED: the leaking pipeline no longer loses in production", file=sys.stderr)
        return 1
    # Not "the leaking model is much worse" -- it is not, and asserting that would
    # be asserting something this dataset does not support. The claim is that the
    # leak buys *nothing real*, and that its own number says otherwise.
    if not verdict["realistic_advantage_of_leaking"] < 0.01:
        print(
            "FAILED: with real features the leaking pipeline now shows a real advantage",
            file=sys.stderr,
        )
        return 1
    if not verdict["leaking_offline_overstatement"] > 0.05:
        print(
            f"FAILED: the leaking pipeline's own number no longer overstates it "
            f"({verdict['leaking_offline_overstatement']:.3f})",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
