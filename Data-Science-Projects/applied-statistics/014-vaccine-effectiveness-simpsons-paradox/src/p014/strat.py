"""Stratified analysis of a 2 x 2 x K table: risks, risk ratios, Mantel-Haenszel, standardisation, decomposition."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

Z = stats.norm.ppf(0.975)


def table(d: pd.DataFrame, stratum: str, exposure: str, outcome: str, exposed, event) -> pd.DataFrame:
    """Per stratum: events and totals in exposed (a, n1) and unexposed (c, n0)."""
    rows = []
    for k, g in d.groupby(stratum, sort=True):
        e = g[exposure] == exposed
        y = g[outcome] == event
        rows.append({"stratum": k, "a": int((e & y).sum()), "n1": int(e.sum()), "c": int((~e & y).sum()), "n0": int((~e).sum())})
    return pd.DataFrame(rows)


def rr(a, n1, c, n0) -> tuple[float, float, float]:
    """Risk ratio with Katz log-scale confidence interval."""
    r = (a / n1) / (c / n0)
    se = np.sqrt(1 / a - 1 / n1 + 1 / c - 1 / n0)
    return float(r), float(r * np.exp(-Z * se)), float(r * np.exp(Z * se))


def mantel_haenszel_rr(T: pd.DataFrame) -> tuple[float, float, float]:
    """Mantel-Haenszel common risk ratio with the Greenland-Robins (1985) variance."""
    N = T.n1 + T.n0
    R = (T.a * T.n0 / N).sum()
    S_ = (T.c * T.n1 / N).sum()
    P = ((T.n1 * T.n0 * (T.a + T.c) - T.a * T.c * N) / N ** 2).sum()
    est = R / S_
    se = np.sqrt(P / (R * S_))
    return float(est), float(est * np.exp(-Z * se)), float(est * np.exp(Z * se))


def homogeneity(T: pd.DataFrame) -> tuple[float, float]:
    """Cochran Q test that stratum-specific log risk ratios are equal (inverse-variance weights)."""
    lr = np.log((T.a / T.n1) / (T.c / T.n0))
    v = 1 / T.a - 1 / T.n1 + 1 / T.c - 1 / T.n0
    w = 1 / v
    pooled = (w * lr).sum() / w.sum()
    q = float((w * (lr - pooled) ** 2).sum())
    return q, float(stats.chi2.sf(q, len(T) - 1))


def standardised(T: pd.DataFrame, weights: np.ndarray) -> dict:
    """Directly standardised risks in exposed and unexposed, their ratio and a delta-method interval."""
    w = np.asarray(weights, float) / np.sum(weights)
    p1, p0 = T.a / T.n1, T.c / T.n0
    s1, s0 = float((w * p1).sum()), float((w * p0).sum())
    v1 = float((w ** 2 * p1 * (1 - p1) / T.n1).sum())
    v0 = float((w ** 2 * p0 * (1 - p0) / T.n0).sum())
    se = np.sqrt(v1 / s1 ** 2 + v0 / s0 ** 2)
    r = s1 / s0
    return {"risk_exposed": s1, "risk_unexposed": s0, "rr": r, "lo": r * np.exp(-Z * se), "hi": r * np.exp(Z * se)}


def kitagawa(T: pd.DataFrame) -> dict:
    """Split the crude risk difference (exposed - unexposed) into a within-stratum rate component and a composition component."""
    p1, p0 = T.a / T.n1, T.c / T.n0
    c1, c0 = T.n1 / T.n1.sum(), T.n0 / T.n0.sum()
    rate = float(((p1 - p0) * (c1 + c0) / 2).sum())
    comp = float(((c1 - c0) * (p1 + p0) / 2).sum())
    crude = float(T.a.sum() / T.n1.sum() - T.c.sum() / T.n0.sum())
    return {"crude": crude, "rate": rate, "composition": comp}


def age_shift_adjusted(rr_obs: float, shift_years: float, slope: float) -> float:
    """Risk ratio after removing residual confounding when exposed cases are on average `shift_years` older
    and log risk rises linearly with age at `slope` per year."""
    return rr_obs / np.exp(slope * shift_years)


def evalue(rr_obs: float) -> float:
    """VanderWeele-Ding E-value for a risk ratio (protective ratios are inverted)."""
    r = 1 / rr_obs if rr_obs < 1 else rr_obs
    return float(r + np.sqrt(r * (r - 1)))


def simulate_paradox(rng, n=200_000, p_old=(0.02, 0.23), risk_young=0.0003, risk_old=0.06, rr_true=0.3):
    """One synthetic population with a protective effect inside every stratum; returns crude and stratified RRs."""
    vax = rng.random(n) < 0.44
    old = rng.random(n) < np.where(vax, p_old[1], p_old[0])
    base = np.where(old, risk_old, risk_young)
    death = rng.random(n) < base * np.where(vax, rr_true, 1.0)
    crude = death[vax].mean() / death[~vax].mean()
    s_old = death[vax & old].mean() / death[~vax & old].mean()
    s_young = death[vax & ~old].mean() / death[~vax & ~old].mean()
    return crude, s_old, s_young
