"""Frequency-severity GLMs, Tweedie boosting, and ranking metrics for insurance pricing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d = d[d.exposure > 0].reset_index(drop=True)
    d["veh_value_c"] = d.veh_value.clip(upper=d.veh_value.quantile(0.995))
    d["veh_value_band"] = pd.cut(d.veh_value, [-0.01, 0.0001, 1, 1.5, 2, 2.5, 3.5, 100], labels=["0", "<1", "1-1.5", "1.5-2", "2-2.5", "2.5-3.5", "3.5+"]).astype(str)
    big = d.veh_body.value_counts()
    d["veh_body_g"] = d.veh_body.where(d.veh_body.map(big) >= 500, "OTHER")
    return d


def glm_design(d: pd.DataFrame, levels: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """One-hot design with reference levels fixed from training data."""
    cats = {"veh_value_band": "1-1.5", "veh_body_g": "SEDAN", "veh_age": 2, "gender": "F", "area": "C", "agecat": 3}
    if levels is None:
        levels = {c: sorted(d[c].astype(str).unique()) for c in cats}
    X = pd.DataFrame({"const": 1.0}, index=d.index)
    for c, ref in cats.items():
        for lv in levels[c]:
            if lv != str(ref):
                X[f"{c}={lv}"] = (d[c].astype(str) == lv).astype(float)
    return X, levels


def fit_frequency(d, X):
    return sm.GLM(d.numclaims, X, family=sm.families.Poisson(), offset=np.log(d.exposure)).fit()


def fit_severity(d, X):
    s = d.claimcst0 > 0
    w = d.numclaims[s]
    return sm.GLM(d.claimcst0[s] / w, X[s], family=sm.families.Gamma(sm.families.links.Log()), var_weights=w).fit(scale="X2")


def gini(y, pred, w):
    """Normalised Gini from the ordered Lorenz curve (losses vs exposure ordered by predicted loss cost)."""
    o = np.argsort(pred)
    y, w = np.asarray(y)[o], np.asarray(w)[o]
    cw = np.cumsum(w) / w.sum()
    cl = np.cumsum(y) / y.sum()
    auc = np.trapezoid(np.r_[0, cl], np.r_[0, cw])
    return float(1 - 2 * auc)


def lift_table(y, pred, w, n=10):
    """Observed and predicted loss cost by decile of predicted risk (exposure-weighted)."""
    df = pd.DataFrame({"y": y, "p": pred * w, "w": w, "r": pred})
    df = df.sort_values("r")
    df["bin"] = np.minimum((np.cumsum(df.w) / df.w.sum() * n).astype(int), n - 1)
    g = df.groupby("bin").agg(obs=("y", "sum"), pred=("p", "sum"), exp=("w", "sum"))
    g["Observed loss cost"] = g.obs / g.exp
    g["Predicted loss cost"] = g.pred / g.exp
    return g
