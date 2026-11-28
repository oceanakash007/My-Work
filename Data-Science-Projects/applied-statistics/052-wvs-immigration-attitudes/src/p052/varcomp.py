"""Variance components for nested grouping by method of moments, and random-effects meta-analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd


def one_way(y: np.ndarray, g: np.ndarray) -> dict:
    """Unbalanced one-way random-effects ANOVA: between-group and within-group variance, ICC."""
    df = pd.DataFrame({"y": y, "g": g})
    grp = df.groupby("g").y
    n_i, m_i = grp.size().to_numpy(), grp.mean().to_numpy()
    N, k = len(df), len(n_i)
    ssw = float(((df.y - grp.transform("mean")) ** 2).sum())
    ssb = float((n_i * (m_i - df.y.mean()) ** 2).sum())
    msw, msb = ssw / (N - k), ssb / (k - 1)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    sb = max(0.0, (msb - msw) / n0)
    return {"between": sb, "within": msw, "icc": sb / (sb + msw)}


def nested(y: np.ndarray, country: np.ndarray, cw: np.ndarray) -> dict:
    """Three-level decomposition: country, country-wave within country, individual.

    Uses one-way estimators at each level: total between-country-wave variance from individuals,
    and country variance from the country-wave means (correcting for their sampling variance).
    """
    lvl1 = one_way(y, cw)
    df = pd.DataFrame({"y": y, "c": country, "cw": cw})
    cwm = df.groupby(["c", "cw"]).y.agg(["mean", "size"]).reset_index()
    # variance of country-wave means within and between countries (unweighted means; sampling noise is tiny)
    noise = lvl1["within"] / cwm["size"]
    o = one_way(cwm["mean"].to_numpy(), cwm["c"].to_numpy())
    within_c = max(0.0, o["within"] - float(noise.mean()))
    total_between = lvl1["between"]
    country = max(0.0, min(total_between, total_between - within_c))
    return {"country": country, "wave_in_country": total_between - country, "individual": lvl1["within"]}


def dersimonian_laird(est: np.ndarray, se: np.ndarray) -> dict:
    w = 1 / se ** 2
    fixed = np.sum(w * est) / np.sum(w)
    q = np.sum(w * (est - fixed) ** 2)
    k = len(est)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c)
    wr = 1 / (se ** 2 + tau2)
    mu = np.sum(wr * est) / np.sum(wr)
    se_mu = np.sqrt(1 / np.sum(wr))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    return {"mu": mu, "se": se_mu, "tau": np.sqrt(tau2), "i2": i2, "q": q}
