"""Incident construction, segmented negative binomial regression and concentration measures."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def incidents(d: pd.DataFrame) -> pd.DataFrame:
    """Collapse force actions (rows) to incidents sharing a response time and location."""
    key = ["response_datetime", "precinct", "neighborhood"]
    g = d.groupby(key, dropna=False)
    out = g.agg(n_actions=("force_type", "size"), race=("race", "first"),
                taser=("force_type", lambda s: (s == "Taser").any()),
                chemical=("force_type", lambda s: (s == "Chemical Irritant").any())).reset_index()
    out["time"] = pd.to_datetime(out.response_datetime)
    return out


def segmented_nb(monthly: pd.DataFrame, break_month: str):
    """NB2 regression of monthly counts: linear trend, calendar month, level and slope change at the break."""
    m = monthly.copy()
    m["t"] = np.arange(len(m)) / 12.0
    b = pd.Timestamp(break_month)
    m["post"] = (m.month >= b).astype(int)
    m["t_post"] = np.where(m.post == 1, (m.month - b).dt.days / 365.25, 0.0)
    m["moy"] = m.month.dt.month
    pois = smf.glm("count ~ t + C(moy) + post + t_post", m, family=sm.families.Poisson()).fit()
    alpha = max(1e-6, float(np.mean(((m["count"] - pois.mu) ** 2 - pois.mu) / pois.mu ** 2)))
    fit = smf.glm("count ~ t + C(moy) + post + t_post", m, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
    cf = m.assign(post=0, t_post=0.0)
    return fit, m, fit.predict(cf), alpha


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def two_break_nb(monthly: pd.DataFrame, b1: str, b2: str):
    """NB2 regression with a pre-trend, calendar month and level shifts for the periods [b1, b2) and [b2, end)."""
    m = monthly.copy()
    m["t"] = np.arange(len(m)) / 12.0
    m["p1"] = ((m.month >= pd.Timestamp(b1)) & (m.month < pd.Timestamp(b2))).astype(int)
    m["p2"] = (m.month >= pd.Timestamp(b2)).astype(int)
    m["moy"] = m.month.dt.month
    f = "count ~ t + C(moy) + p1 + p2"
    pois = smf.glm(f, m, family=sm.families.Poisson()).fit()
    alpha = max(1e-6, float(np.mean(((m["count"] - pois.mu) ** 2 - pois.mu) / pois.mu ** 2)))
    fit = smf.glm(f, m, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
    return fit, m, fit.predict(m.assign(p1=0, p2=0)), alpha
