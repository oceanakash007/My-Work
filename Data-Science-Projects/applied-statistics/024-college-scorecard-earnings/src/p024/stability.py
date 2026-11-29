"""Variance components, reliability and empirical-Bayes shrinkage for institution-level outcomes measured with noise."""
from __future__ import annotations

import numpy as np
import pandas as pd


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.dropna(subset=["earnings_med", "count_working", "count_not_working"]).copy()
    d = d[(d.earnings_med > 0) & (d.count_working > 0)]
    d["lnearn"] = np.log(d.earnings_med)
    d["n"] = d.count_working + d.count_not_working
    d["emp"] = d.count_working / d.n
    # institution type can change across years; use each institution's most recent classification
    latest = d.sort_values("year").groupby("unitid").pred_degree_awarded_ipeds.last()
    d["level_changed"] = d.unitid.map(d.groupby("unitid").pred_degree_awarded_ipeds.nunique() > 1)
    d["level"] = d.unitid.map(latest).map({1: "Less than two-year", 2: "Two-year", 3: "Four-year"})
    return d.reset_index(drop=True)


def variance_components(d: pd.DataFrame, y: str = "lnearn") -> dict:
    """One-way random-effects decomposition after removing year means (ANOVA / method of moments, unbalanced)."""
    z = d[y] - d.groupby("year")[y].transform("mean")
    g = z.groupby(d.unitid)
    k = g.size()
    k = k[k >= 2]
    z = z[d.unitid.isin(k.index)]
    ids = d.unitid[d.unitid.isin(k.index)]
    means = z.groupby(ids).mean()
    within = ((z - ids.map(means)) ** 2).sum() / (len(z) - len(k))
    n0 = (k.sum() - (k ** 2).sum() / k.sum()) / (len(k) - 1)
    msb = (k * (means - z.mean()) ** 2).sum() / (len(k) - 1)
    between = max((msb - within) / n0, 0.0)
    return {"between": float(between), "within": float(within), "icc": float(between / (between + within)), "n_inst": int(len(k))}


def noise_model(d: pd.DataFrame, y: str = "lnearn") -> tuple[float, float]:
    """Within-institution squared deviations regressed on 1 / cohort size: E[dev^2] = a + b / n.
    'b / n' is sampling noise; 'a' is genuine year-to-year change."""
    z = d[y] - d.groupby("year")[y].transform("mean")
    dev = z - z.groupby(d.unitid).transform("mean")
    k = d.groupby("unitid").unitid.transform("size")
    ok = k >= 3
    corr = (k / (k - 1))[ok]
    yy = (dev[ok] ** 2) * corr
    X = np.column_stack([np.ones(ok.sum()), 1 / d.n[ok]])
    a, b = np.linalg.lstsq(X, yy, rcond=None)[0]
    return float(max(a, 0)), float(max(b, 0))


def eb_predict(train: pd.DataFrame, a: float, b: float, tau2, prior_mean: pd.Series | None = None, y: str = "lnearn") -> pd.DataFrame:
    """Empirical-Bayes posterior mean of each institution's persistent level from several noisy years.

    Each year's value = level + year shock (var a) + sampling noise (var b / n). Precision-weighted mean of years,
    then shrunk towards the group mean with between-institution variance tau2."""
    z = train[y] - train.groupby("year")[y].transform("mean")
    v = a + b / train.n
    w = 1 / v
    g = pd.DataFrame({"unitid": train.unitid, "wz": w * z, "w": w, "level": train.level})
    s = g.groupby("unitid").agg(wz=("wz", "sum"), w=("w", "sum"), level=("level", "first"))
    s["ybar"] = s.wz / s.w
    s["var"] = 1 / s.w
    mu = s.groupby("level").ybar.transform("mean") if prior_mean is None else s.index.map(prior_mean)
    t2 = s.level.map(tau2) if isinstance(tau2, dict) else tau2
    s["shrink"] = t2 / (t2 + s["var"])
    s["eb"] = mu + s.shrink * (s.ybar - mu)
    return s
