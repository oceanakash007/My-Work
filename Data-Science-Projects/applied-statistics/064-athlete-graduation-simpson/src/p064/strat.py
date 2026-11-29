"""Stratified comparisons of proportions: standardisation and Mantel-Haenszel risk difference."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cell_table(d: pd.DataFrame, exposure: str, stratum: str, outcome: str) -> pd.DataFrame:
    return d.groupby([stratum, exposure])[outcome].agg(["sum", "size"]).rename(columns={"sum": "events", "size": "n"})


def standardised_rd(t: pd.DataFrame, exp1, exp0, weights: pd.Series) -> float:
    """Risk difference standardised to the stratum weights given (sum to 1)."""
    r = t.events / t.n
    return float(sum(weights[s] * (r[(s, exp1)] - r[(s, exp0)]) for s in weights.index))


def mh_rd(t: pd.DataFrame, exp1, exp0) -> tuple[float, float]:
    """Mantel-Haenszel risk difference with the Sato (1989) variance."""
    num = den = var_num = 0.0
    for s in t.index.get_level_values(0).unique():
        a, n1 = t.loc[(s, exp1)]
        c, n0 = t.loc[(s, exp0)]
        N = n1 + n0
        w = n1 * n0 / N
        num += (a * n0 - c * n1) / N
        den += w
        p1, p0 = a / n1, c / n0
        var_num += w ** 2 * (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return num / den, np.sqrt(var_num) / den
