"""Variance components and a regression-to-the-mean benchmark for repeated institutional scores."""
from __future__ import annotations

import numpy as np
import pandas as pd


def variance_components(y: pd.Series, unit: pd.Series) -> dict:
    """One-way random effects (unbalanced ANOVA estimator) on a series already centred by period."""
    k = unit.map(unit.value_counts())
    keep = k >= 2
    y, unit = y[keep], unit[keep]
    g = y.groupby(unit)
    n_i = g.size()
    means = g.mean()
    N, G = len(y), len(n_i)
    within = float(((y - unit.map(means)) ** 2).sum() / (N - G))
    n0 = (N - (n_i ** 2).sum() / N) / (G - 1)
    msb = float((n_i * (means - y.mean()) ** 2).sum() / (G - 1))
    between = max((msb - within) / n0, 0.0)
    return {"between": between, "within": within, "icc": between / (between + within)}


def rtm_pairs(d: pd.DataFrame, unit: str, period: str, y: str) -> pd.DataFrame:
    """Unit-period means and the next observed period's mean for each unit."""
    m = d.groupby([unit, period]).agg(mean=(y, "mean"), n=(y, "size")).reset_index().sort_values([unit, period])
    m["next_mean"] = m.groupby(unit)["mean"].shift(-1)
    m[f"next_{period}"] = m.groupby(unit)[period].shift(-1)
    return m.dropna(subset=["next_mean"])


def rtm_prediction(pairs: pd.DataFrame, period_means: pd.Series, between: float, within: float, period: str) -> pd.Series:
    """Expected next-period mean if each unit's true level were unchanged: next period's overall mean plus the
    current deviation shrunk by its reliability, between / (between + within / n)."""
    rel = between / (between + within / pairs["n"])
    return pairs["next_" + period].map(period_means) + rel * (pairs["mean"] - pairs[period].map(period_means))
