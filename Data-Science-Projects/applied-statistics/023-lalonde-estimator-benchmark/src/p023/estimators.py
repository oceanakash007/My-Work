"""ATT estimators for a treated sample compared with an observational control sample."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize

BASIC = ["age", "educ", "black", "hisp", "marr", "nodegree", "re74", "re75"]


def features(d: pd.DataFrame, spec: str) -> pd.DataFrame:
    """'basic': LaLonde covariates; 'dw': Dehejia-Wahba additions (squares, zero-earnings indicators, interaction)."""
    X = d[BASIC].astype(float).copy()
    X["re74"] /= 1000
    X["re75"] /= 1000
    if spec == "dw":
        X["age2"] = X.age ** 2 / 100
        X["educ2"] = X.educ ** 2 / 10
        X["u74"] = (d.re74 == 0).astype(float)
        X["u75"] = (d.re75 == 0).astype(float)
        X["re74_2"] = X.re74 ** 2 / 10
        X["re75_2"] = X.re75 ** 2 / 10
        X["educ_re74"] = X.educ * X.re74 / 10
    return X


def pscore(X, t, clip):
    m = sm.Logit(t, sm.add_constant(X, has_constant="add")).fit(disp=0, maxiter=500, method="bfgs")
    return np.clip(m.predict(sm.add_constant(X, has_constant="add")), clip, 1 - clip)


def naive(y, t):
    return float(y[t == 1].mean() - y[t == 0].mean())


def ols(y, t, X):
    Z = sm.add_constant(np.column_stack([t, X]), has_constant="add")
    return float(sm.OLS(y, Z).fit().params[1])


def ipw_att(y, t, e):
    w = e / (1 - e)
    return float(y[t == 1].mean() - np.sum(w[t == 0] * y[t == 0]) / np.sum(w[t == 0]))


def aipw_att(y, t, X, e):
    """Doubly robust ATT (Moodie-type): outcome model fitted on controls, odds weights for residuals."""
    Z = sm.add_constant(X, has_constant="add")
    m0 = sm.OLS(y[t == 0], Z[t == 0]).fit().predict(Z)
    w = e / (1 - e)
    r0 = y[t == 0] - m0[t == 0]
    return float(np.mean(y[t == 1] - m0[t == 1]) - np.sum(w[t == 0] * r0) / np.sum(w[t == 0]))


def nn_match_att(y, t, e, caliper=None):
    """1:1 nearest-neighbour matching on the logit propensity score, with replacement; returns (att, matched share)."""
    lg = np.log(e / (1 - e))
    lt, lc = lg[t == 1], lg[t == 0]
    order = np.argsort(lc)
    lcs = lc[order]
    pos = np.clip(np.searchsorted(lcs, lt), 1, len(lcs) - 1)
    left, right = lcs[pos - 1], lcs[pos]
    pick = np.where(np.abs(lt - left) <= np.abs(lt - right), pos - 1, pos)
    dist = np.abs(lt - lcs[pick])
    ok = np.ones(len(lt), bool) if caliper is None else dist <= caliper
    yc = y[t == 0][order][pick]
    return float(np.mean(y[t == 1][ok] - yc[ok])), float(ok.mean())


def entropy_att(y, t, X):
    """Reweight controls so their covariate means equal the treated means (Hainmueller 2012)."""
    Xc, target = X[t == 0], X[t == 1].mean(0)
    sd = Xc.std(0)
    sd[sd == 0] = 1
    Z = (Xc - target) / sd

    def f(l):
        e = np.exp(Z @ l - (Z @ l).max())
        return np.log(e.sum()) + (Z @ l).max(), (Z * e[:, None]).sum(0) / e.sum()

    r = optimize.minimize(lambda l: f(l)[0], np.zeros(Z.shape[1]), jac=lambda l: f(l)[1], method="BFGS", options={"maxiter": 2000})
    w = np.exp(Z @ r.x - (Z @ r.x).max())
    w /= w.sum()
    return float(y[t == 1].mean() - np.sum(w * y[t == 0])), float((np.abs(w @ Xc - target) / sd).max())
