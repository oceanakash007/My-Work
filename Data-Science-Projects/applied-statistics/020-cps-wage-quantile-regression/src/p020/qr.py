"""Mincer quantile regressions, bootstrap of coefficient differences and a Machado-Mata decomposition."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

REGIONS = ["midwest", "south", "west"]


def design(d: pd.DataFrame, ethnicity: bool = True) -> pd.DataFrame:
    X = pd.DataFrame({"const": 1.0, "education": d["education"].astype(float),
                      "experience": d["experience"].astype(float), "experience2": d["experience"].astype(float) ** 2 / 100}, index=d.index)
    if ethnicity:
        X["afam"] = (d["ethnicity"] == "afam").astype(float)
    X["smsa"] = (d["smsa"] == "yes").astype(float)
    X["parttime"] = (d["parttime"] == "yes").astype(float)
    for r in REGIONS:
        X[r] = (d["region"] == r).astype(float)
    return X


def fit_qr(y, X, q, max_iter=5000):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return QuantReg(y, X).fit(q=q, max_iter=max_iter, p_tol=1e-6)


def boot_coef(y, X, qs, coef, n_boot, seed):
    """Bootstrap draws (pairs) of one coefficient at several quantiles; returns array n_boot x len(qs)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    yv, Xv = np.asarray(y), X.to_numpy()
    out = np.empty((n_boot, len(qs)))
    j = list(X.columns).index(coef)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, q in enumerate(qs):
            out[b, k] = fit_qr(yv[idx], Xv[idx], q).params[j]
    return out


def machado_mata(y_a, X_a, y_b, X_b, grid, draws, rng):
    """Counterfactual log-wage distribution of group b's characteristics paid with group a's quantile coefficients.

    Coefficients are estimated on an equally spaced quantile grid; each draw picks a random quantile and a random
    covariate row (Machado and Mata 2005). Returns samples of: a's own, b's own, and the counterfactual.
    """
    def coefs(y, X):
        return np.array([fit_qr(y, X, q).params for q in grid])

    Ba, Bb = coefs(y_a, X_a), coefs(y_b, X_b)
    def sample(B, X):
        qi = rng.integers(0, len(grid), draws)
        ri = rng.integers(0, X.shape[0], draws)
        return np.einsum("ij,ij->i", X[ri], B[qi])
    Xa, Xb = np.asarray(X_a), np.asarray(X_b)
    return sample(Ba, Xa), sample(Bb, Xb), sample(Ba, Xb)
