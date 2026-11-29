"""Engel curve estimation: Working-Leser and quadratic forms, partially linear model, elasticities and Engel equivalence scales."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.dropna(subset=["sex"]).copy()
    d = d[(d.totexp > 0) & (d.wfood > 0) & (d.wfood < 1)]
    d["lnx"] = np.log(d.totexp)
    d["lnx_c"] = d.lnx - d.lnx.median()
    d["lnsize"] = np.log(d["size"])
    d["woman"] = (d.sex == "woman").astype(float)
    return d.reset_index(drop=True)


def demog(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"lnsize": d.lnsize, "age_10": (d.age - 50) / 10, "woman": d.woman}, index=d.index)
    for t in (2, 3, 4, 5):
        X[f"town{t}"] = (d.town == t).astype(float)
    return X


def working_leser(d: pd.DataFrame, quadratic: bool = False):
    X = pd.DataFrame({"const": 1.0, "lnx": d.lnx_c}, index=d.index)
    if quadratic:
        X["lnx2"] = d.lnx_c ** 2
    X = pd.concat([X, demog(d)], axis=1)
    return sm.OLS(d.wfood, X).fit(cov_type="HC1")


def elasticity(w: np.ndarray, dw_dlnx: np.ndarray) -> np.ndarray:
    """Expenditure elasticity of food spending: 1 + (dw / d ln x) / w."""
    return 1 + dw_dlnx / w


def robinson(d: pd.DataFrame, frac: float):
    """Robinson (1988) partially linear model w = g(ln x) + z'b + e: double residual regression with LOWESS."""
    Z = demog(d)
    x = d.lnx_c.to_numpy()
    def resid(v):
        fit = lowess(v, x, frac=frac, return_sorted=False, it=0)
        return v - fit
    ew = resid(d.wfood.to_numpy())
    EZ = np.column_stack([resid(Z[c].to_numpy()) for c in Z.columns])
    b = sm.OLS(ew, EZ).fit(cov_type="HC1")
    g_part = d.wfood.to_numpy() - Z.to_numpy() @ b.params
    g = lowess(g_part, x, frac=frac, return_sorted=True, it=0)
    return b, pd.Series(b.params, index=Z.columns), g


def engel_scale(beta_lnx: float, beta_lnsize: float, n: float, ref: float) -> float:
    """Engel equivalence scale from a Working-Leser model: the expenditure ratio at which a household of size n
    has the same food share as one of size `ref`:  ln S = -(beta_lnsize / beta_lnx) * (ln n - ln ref)."""
    return float(np.exp(-(beta_lnsize / beta_lnx) * (np.log(n) - np.log(ref))))
