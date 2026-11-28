"""Data preparation, 2SLS helpers, Anderson-Rubin intervals and complier characteristics for a binary instrument."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from scipy import stats


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    yes = lambda s: (s == "yes").astype(float)
    d = pd.DataFrame({
        "morekids": yes(raw["morekids"]),
        "boy1": (raw["gender1"] == "male").astype(float),
        "boy2": (raw["gender2"] == "male").astype(float),
        "age": raw["age"].astype(float),
        "afam": yes(raw["afam"]), "hispanic": yes(raw["hispanic"]), "other": yes(raw["other"]),
        "weeks": raw["work"].astype(float),
    })
    d["worked"] = (d["weeks"] > 0).astype(float)
    d["samesex"] = (d["boy1"] == d["boy2"]).astype(float)
    d["twoboys"] = ((d["boy1"] == 1) & (d["boy2"] == 1)).astype(float)
    d["twogirls"] = ((d["boy1"] == 0) & (d["boy2"] == 0)).astype(float)
    d["const"] = 1.0
    return d


CONTROLS = ["const", "age", "afam", "hispanic", "other", "boy1"]


def tsls(d, y, instruments, controls=CONTROLS):
    return IV2SLS(d[y], d[controls], d[["morekids"]], d[instruments]).fit(cov_type="robust")


def first_stage_f(d, instruments, controls=CONTROLS):
    """Heteroskedasticity-robust Wald F for the excluded instruments in the first stage."""
    X = d[controls + instruments]
    m = sm.OLS(d["morekids"], X).fit(cov_type="HC1")
    R = np.zeros((len(instruments), X.shape[1]))
    for i, z in enumerate(instruments):
        R[i, list(X.columns).index(z)] = 1
    w = m.wald_test(R, scalar=True)
    return float(w.statistic) / len(instruments), m


def anderson_rubin(d, y, instrument, grid, controls=CONTROLS, level=0.95):
    """Anderson-Rubin confidence set for the effect of `morekids`: values b for which the instrument
    has no effect on y - b * morekids (robust t-test). Valid regardless of instrument strength."""
    X = d[controls + [instrument]].to_numpy()
    j = X.shape[1] - 1
    XtX_inv = np.linalg.inv(X.T @ X)
    crit = stats.norm.ppf(0.5 + level / 2)
    keep = []
    yv, dv = d[y].to_numpy(), d["morekids"].to_numpy()
    for b in grid:
        u = yv - b * dv
        beta = XtX_inv @ (X.T @ u)
        e = u - X @ beta
        meat = (X * e[:, None] ** 2).T @ X
        V = XtX_inv @ meat @ XtX_inv * len(e) / (len(e) - X.shape[1])
        keep.append(abs(beta[j] / np.sqrt(V[j, j])) <= crit)
    keep = np.array(keep)
    if not keep.any():
        return np.nan, np.nan, False
    inside = np.asarray(grid)[keep]
    bounded = not (keep[0] or keep[-1])
    return float(inside.min()), float(inside.max()), bounded


def complier_means(d, covariate, z="samesex", treat="morekids"):
    """Mean of a covariate among compliers (Abadie 2003 kappa logic for a binary instrument, no covariates):
    E[X | complier] = (E[X D | Z=1] - E[X D | Z=0]) / (E[D | Z=1] - E[D | Z=0])."""
    z1, z0 = d[d[z] == 1], d[d[z] == 0]
    num = (z1[covariate] * z1[treat]).mean() - (z0[covariate] * z0[treat]).mean()
    den = z1[treat].mean() - z0[treat].mean()
    return float(num / den)


def wald(d, y, z="samesex", treat="morekids"):
    z1, z0 = d[d[z] == 1], d[d[z] == 0]
    return float((z1[y].mean() - z0[y].mean()) / (z1[treat].mean() - z0[treat].mean()))
