"""Ordered logit, cutpoint-specific (generalised) logits, a Brant-type test and average marginal effects."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

HAPPY = {"not too happy": 0, "pretty happy": 1, "very happy": 2}
INCOME = {"lt $1000": 0.5, "$1000 to 2999": 2, "$3000 to 3999": 3.5, "$4000 to 4999": 4.5, "$5000 to 5999": 5.5,
          "$6000 to 6999": 6.5, "$7000 to 7999": 7.5, "$8000 to 9999": 9, "$10000 - 14999": 12.5, "$15000 - 19999": 17.5,
          "$20000 - 24999": 22.5, "$25000 or more": 30}
ATTEND = {"never": 0, "lt once a year": 1, "once a year": 2, "sevrl times a yr": 3, "once a month": 4, "2-3x a month": 5,
          "nrly every week": 6, "every week": 7, "more thn once wk": 8}


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=raw.index)
    d["y"] = raw.happy.map(HAPPY)
    inc = raw.income.map(INCOME)
    d["inc_lt10"] = (inc < 10).astype(float)
    d["inc_10_20"] = ((inc >= 10) & (inc < 20)).astype(float)
    d["inc_20_25"] = ((inc >= 20) & (inc < 25)).astype(float)
    d["inc_known"] = inc.notna()
    d["attend_weekly"] = (raw.attend.map(ATTEND) >= 6).astype(float)
    d["attend_never"] = (raw.attend.map(ATTEND) == 0).astype(float)
    d["attend_known"] = raw.attend.notna()
    # in the GSS the divorce item is asked of respondents who are currently married or widowed; its presence marks that group
    d["ever_married"] = raw.divorce.notna().astype(float)
    d["ever_divorced"] = (raw.divorce == "yes").astype(float)
    d["widowed"] = (raw.widowed == "yes").astype(float)
    d["unemployed_now"] = (raw.workstat == "unempl, laid off").astype(float)
    d["retired"] = (raw.workstat == "retired").astype(float)
    d["female"] = raw.female.astype(float)
    d["black"] = raw.black.astype(float)
    d["educ"] = raw.educ.astype(float)
    d["kids"] = (raw[["babies", "preteen", "teens"]].sum(axis=1) > 0).astype(float)
    d["lived_both_parents"] = raw.mothfath16.astype(float)
    d["year"] = raw.year
    return d


COVARS = ["inc_lt10", "inc_10_20", "inc_20_25", "ever_married", "ever_divorced", "widowed", "unemployed_now", "retired", "attend_weekly", "attend_never",
          "female", "black", "educ_c", "kids", "lived_both_parents"]


def design(d: pd.DataFrame) -> pd.DataFrame:
    X = d[[c for c in COVARS if c != "educ_c"]].copy()
    X["educ_c"] = d.educ - 12
    for yv in sorted(d.year.unique())[1:]:
        X[f"y{yv}"] = (d.year == yv).astype(float)
    return X[[c for c in COVARS] + [c for c in X.columns if c.startswith("y")]]


def ordered_logit(y, X):
    return OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=False, maxiter=3000)


def cutpoint_logits(y, X):
    """Binary logits for y >= 1 and y >= 2 (the generalised ordered logit without constraints)."""
    Z = sm.add_constant(X, has_constant="add")
    return [sm.Logit((y >= k).astype(float), Z).fit(disp=0, maxiter=500) for k in (1, 2)]


def brant(y, X, n_boot, seed):
    """Wald test that coefficients are equal across the two cutpoints, with a bootstrap covariance of the differences.
    Returns per-variable differences, z statistics, and the joint statistic."""
    rng = np.random.default_rng(seed)
    m1, m2 = cutpoint_logits(y, X)
    diff = (m2.params - m1.params).drop("const")
    draws = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        a, b = cutpoint_logits(y[i], X.iloc[i].reset_index(drop=True))
        draws.append((b.params - a.params).drop("const").to_numpy())
    D = np.array(draws)
    V = np.cov(D.T)
    stat = float(diff.to_numpy() @ np.linalg.pinv(V) @ diff.to_numpy())
    z = diff / np.sqrt(np.diag(V))
    return diff, z, stat, (m1, m2)


def ame_ordered(fit, X, var, level):
    """Average change in P(y = level) when a binary variable switches from 0 to 1."""
    X1, X0 = X.copy(), X.copy()
    X1[var], X0[var] = 1.0, 0.0
    return float(np.mean(np.asarray(fit.predict(X1))[:, level] - np.asarray(fit.predict(X0))[:, level]))
