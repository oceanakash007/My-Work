"""Interrupted time series across states for vaccine introduction.

Model (negative binomial, state fixed effects, exposure = population x weeks reported / 52):
    log E[cases_st] = alpha_s + b1 * (t - T0) + b2 * post_t + b3 * (t - T0) * post_t + log exposure
with post_t = 1 from T0 + phase-in onwards and the phase-in years excluded from fitting.
b2 is the immediate level change and b3 the change in slope. Standard errors are clustered by state.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

DISEASE_NAMES = {"measles": "Measles", "polio": "Polio", "pertussis": "Pertussis"}


def prepare(raw: pd.DataFrame, disease: str, start: int, end: int, min_weeks: int) -> pd.DataFrame:
    d = raw[(raw["disease"] == DISEASE_NAMES[disease]) & raw["year"].between(start, end)].copy()
    d = d[(d["weeks_reporting"] >= min_weeks) & d["population"].notna() & (d["population"] > 0)]
    d["exposure"] = d["population"] * d["weeks_reporting"] / 52
    d["rate"] = d["count"] / d["exposure"] * 1e5
    return d.reset_index(drop=True)


def design(d: pd.DataFrame, t0: int, phase: int, post_override: int | None = None, degree: int = 1) -> pd.DataFrame:
    t = (d["year"] - t0) / 10                              # decades from intervention
    post = (d["year"] >= t0 + phase).astype(float) if post_override is None else pd.Series(float(post_override), index=d.index)
    X = pd.DataFrame({"time": t, "post": post, "time_post": t * post}, index=d.index)
    if degree == 2:
        X["time_sq"] = t ** 2                              # curvature in the underlying trend
    X = pd.concat([X, pd.get_dummies(d["state"], prefix="st", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X, has_constant="add")


def fit(d: pd.DataFrame, t0: int, phase: int, degree: int = 1, window: int | None = None):
    """Fit on all years except the phase-in window (optionally only within +/- ``window`` years of T0)."""
    keep = ~d["year"].between(t0, t0 + phase - 1)
    if window is not None:
        keep &= d["year"].between(t0 - window, t0 + phase + window - 1)
    df = d[keep].reset_index(drop=True)
    X = design(df, t0, phase, degree=degree)
    m = sm.NegativeBinomial(df["count"], X, exposure=df["exposure"], loglike_method="nb2")
    res = m.fit(disp=0, maxiter=500, method="bfgs", cov_type="cluster", cov_kwds={"groups": pd.factorize(df["state"])[0]})
    return res, df


def predict(res, d: pd.DataFrame, t0: int, phase: int, counterfactual: bool, degree: int = 1) -> np.ndarray:
    """Expected counts, either as fitted (post as observed) or with post = 0 (no vaccine)."""
    X = design(d, t0, phase, post_override=0 if counterfactual else None, degree=degree).reindex(columns=res.params.index.drop("alpha"), fill_value=0.0)
    beta = res.params.drop("alpha")
    return np.exp(X.to_numpy() @ beta.to_numpy()) * d["exposure"].to_numpy()


def effect_at(res, years_after: float) -> tuple[float, float, float]:
    """Rate ratio (post vs counterfactual) at a given number of years after T0: exp(b2 + b3 * years/10)."""
    g = np.array([1.0, years_after / 10])
    b = res.params[["post", "time_post"]].to_numpy()
    V = res.cov_params().loc[["post", "time_post"], ["post", "time_post"]].to_numpy()
    est, se = g @ b, np.sqrt(g @ V @ g)
    return float(np.exp(est)), float(np.exp(est - 1.96 * se)), float(np.exp(est + 1.96 * se))
