"""Twofold Oaxaca-Blinder decomposition with pooled (Neumark) reference coefficients and detailed contributions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

EDU = ["High School", "Junior College", "Bachelor", "Graduate"]
MAR = ["Never Married", "Divorced", "Widowed", "Separated"]

GROUPS = {
    "Age": ["age", "age2"],
    "Education": [f"edu_{e}" for e in EDU],
    "Family": [f"mar_{m}" for m in MAR] + ["childs"],
    "Occupation": None,  # filled from the data: occupation dummies + prestige
    "Survey year": None,
}


def prepare(raw: pd.DataFrame, age_range) -> pd.DataFrame:
    d = raw[(raw.wrkstat == "Full-Time") & raw.realrinc.notna() & raw.age.between(*age_range)].copy()
    d = d.dropna(subset=["educcat", "occrecode", "prestg10", "childs", "maritalcat"])
    d["lninc"] = np.log(d.realrinc)
    d["female"] = (d.gender == "Female").astype(float)
    return d.reset_index(drop=True)


def design(d: pd.DataFrame, occupation: bool = True, years: list | None = None) -> tuple[pd.DataFrame, dict]:
    X = pd.DataFrame({"const": 1.0, "age": d.age - 40, "age2": (d.age - 40) ** 2 / 100}, index=d.index)
    for e in EDU:
        X[f"edu_{e}"] = (d.educcat == e).astype(float)
    for m in MAR:
        X[f"mar_{m}"] = (d.maritalcat == m).astype(float)
    X["childs"] = d.childs.astype(float)
    groups = {k: list(v) for k, v in GROUPS.items() if v is not None}
    if occupation:
        occ = sorted(d.occrecode.unique())
        ref = "Office and Administrative Support" if "Office and Administrative Support" in occ else occ[0]
        cols = []
        for o in occ:
            if o != ref:
                X[f"occ_{o}"] = (d.occrecode == o).astype(float)
                cols.append(f"occ_{o}")
        X["prestige"] = (d.prestg10 - 45) / 10
        groups["Occupation"] = cols + ["prestige"]
    ys = sorted(d.year.unique()) if years is None else years
    ycols = []
    for y in ys[1:]:
        X[f"year_{y}"] = (d.year == y).astype(float)
        ycols.append(f"year_{y}")
    if ycols:
        groups["Survey year"] = ycols
    X = X.loc[:, (X != 0).any(axis=0)]
    groups = {k: [c for c in v if c in X.columns] for k, v in groups.items()}
    return X, groups


def decompose(y: np.ndarray, X: pd.DataFrame, female: np.ndarray, groups: dict) -> dict:
    """Gap = mean(y | male) - mean(y | female) = explained + unexplained, with explained split by variable group.

    Reference coefficients come from a pooled regression including a female indicator (Neumark 1988; Jann 2008).
    """
    m, f = female == 0, female == 1
    pooled = sm.OLS(y, X.assign(female=female)).fit()
    beta = pooled.params.drop("female")
    xm, xf = X[m].mean(), X[f].mean()
    gap = y[m].mean() - y[f].mean()
    explained = float(((xm - xf) * beta).sum())
    detail = {k: float(((xm[v] - xf[v]) * beta[v]).sum()) for k, v in groups.items() if v}
    return {"gap": float(gap), "explained": explained, "unexplained": float(gap - explained), "detail": detail,
            "female_coef": float(pooled.params["female"])}


def bootstrap(d, build, n_boot, seed):
    """Resample people; `build(df)` returns a decomposition dict. Returns a DataFrame of draws."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        s = d.iloc[rng.integers(0, len(d), len(d))].reset_index(drop=True)
        r = build(s)
        out.append({"gap": r["gap"], "explained": r["explained"], "unexplained": r["unexplained"], **{f"d_{k}": v for k, v in r["detail"].items()}})
    return pd.DataFrame(out)
