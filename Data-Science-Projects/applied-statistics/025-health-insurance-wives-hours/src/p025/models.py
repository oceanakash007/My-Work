"""Design, Tobit maximum likelihood and control-function Tobit for wives' weekly hours."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.tools.numdiff import approx_hess

EDU = ["9-11years", "12years", "13-15years", "16years", ">16years"]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    yes = lambda s: (s == "yes").astype(float)
    d = pd.DataFrame({"hours": raw.whrswk.astype(float), "hhi": yes(raw.hhi), "whi": yes(raw.whi), "hhi2": yes(raw.hhi2),
                      "hispanic": yes(raw.hispanic), "black": (raw.race == "black").astype(float), "other_race": (raw.race == "other").astype(float),
                      "exper": raw.experience.astype(float), "kidslt6": raw.kidslt6.astype(float), "kids618": raw.kids618.astype(float),
                      "husby": raw.husby.astype(float), "weight": raw.wght.astype(float)})
    for e in EDU:
        d[f"edu_{e}"] = (raw.education == e).astype(float)
    for r in ["northcentral", "south", "west"]:
        d[f"reg_{r}"] = (raw.region == r).astype(float)
    d["works"] = (d.hours > 0).astype(float)
    return d


def controls(d: pd.DataFrame) -> pd.DataFrame:
    X = d[["hispanic", "black", "other_race", "exper", "kidslt6", "kids618"] + [f"edu_{e}" for e in EDU]
          + ["reg_northcentral", "reg_south", "reg_west"]].copy()
    X["exper2"] = X.exper ** 2 / 100
    X["husby_10k"] = d.husby / 10
    X.insert(0, "const", 1.0)
    return X


def tobit_negll(p, X, y):
    beta, ls = p[:-1], p[-1]
    s = np.exp(ls)
    xb = X @ beta
    cens = y <= 0
    ll = np.where(cens, stats.norm.logcdf(-xb / s), stats.norm.logpdf((y - xb) / s) - ls)
    return -ll.sum()


def tobit(X: pd.DataFrame, y: np.ndarray) -> dict:
    """Tobit (left-censored at zero) by maximum likelihood; returns coefficients, SEs and sigma."""
    Xv = X.to_numpy(float)
    b0 = np.linalg.lstsq(Xv, y, rcond=None)[0]
    p0 = np.r_[b0, np.log(y.std())]
    r = optimize.minimize(tobit_negll, p0, args=(Xv, y), method="BFGS", options={"gtol": 1e-6, "maxiter": 5000})
    H = approx_hess(r.x, tobit_negll, args=(Xv, y))
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return {"params": pd.Series(r.x[:-1], X.columns), "se": pd.Series(se[:-1], X.columns), "sigma": float(np.exp(r.x[-1])),
            "converged": bool(r.success) or np.max(np.abs(r.jac)) < 1e-2}


def tobit_ame(fit: dict, X: pd.DataFrame, var: str) -> float:
    """Average effect of switching a binary variable from 0 to 1 on E[y] = Phi(xb/s) xb + s phi(xb/s)."""
    b, s = fit["params"].to_numpy(), fit["sigma"]
    def ey(Xm):
        xb = Xm.to_numpy(float) @ b
        z = xb / s
        return stats.norm.cdf(z) * xb + s * stats.norm.pdf(z)
    X1, X0 = X.copy(), X.copy()
    X1[var], X0[var] = 1.0, 0.0
    return float(np.mean(ey(X1) - ey(X0)))
