"""RAND Health Insurance Experiment: plan coding, regressions and two-part spending models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

PLANS = ["Free", "25%", "50%", "95%", "Individual deductible"]
COVS = ["xage10", "female", "child", "fchild", "black", "linc", "lfam", "educdec", "hlthg", "hlthf", "hlthp",
        "disea10", "physlm", "mhi10"]


def plan_group(d: pd.DataFrame) -> pd.Series:
    """Free: no coinsurance and no individual deductible; IDP: any individual-deductible plan;
    otherwise the coinsurance rate. (Coinsurance is coded 0 or 100 within IDP plans in this release.)"""
    g = pd.Series("Individual deductible", index=d.index)
    nid = d["idp"] == 0
    g[nid & (d["coins"] == 0)] = "Free"
    for c in (25, 50, 95):
        g[nid & (d["coins"] == c)] = f"{c}%"
    return pd.Categorical(g, categories=PLANS)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d["plan_group"] = plan_group(d)
    d["any_use"] = (d["meddol"] > 0).astype(int)
    d["any_inpatient"] = (d["inpdol"] > 0).astype(int)
    d["xage10"] = d["xage"] / 10
    d["disea10"] = d["disea"] / 10
    d["mhi10"] = d["mhi"].fillna(d["mhi"].mean()) / 10          # mental health index; few missing, mean-filled
    d["educdec"] = d["educdec"].fillna(d["educdec"].median())    # 4 of 20,190 person-years missing; median-filled
    for c in ("site", "year"):
        d[c] = d[c].astype(int)
    return d


def design(d: pd.DataFrame, covariates: bool = True) -> pd.DataFrame:
    """Plan dummies (Free is the reference), site and year fixed effects, optional baseline covariates."""
    X = pd.get_dummies(d["plan_group"], dtype=float).drop(columns="Free")
    X = pd.concat([X, pd.get_dummies(d["site"], prefix="site", drop_first=True, dtype=float),
                   pd.get_dummies(d["year"], prefix="year", drop_first=True, dtype=float)], axis=1)
    if covariates:
        X = pd.concat([X, d[COVS].astype(float)], axis=1)
    return sm.add_constant(X, has_constant="add")


def plan_effects(d, outcome: str, family=None, covariates=True):
    """Plan coefficients relative to Free, with standard errors clustered by person."""
    X = design(d, covariates)
    y = d[outcome].astype(float)
    if family is None:
        fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": d["zper"]})
    else:
        fit = sm.GLM(y, X, family=family).fit(cov_type="cluster", cov_kwds={"groups": d["zper"]})
    return fit


class TwoPart:
    """P(any spending) by logit; spending given any by GLM gamma with log link (or log-OLS with smearing)."""

    def __init__(self, second: str = "gamma"):
        self.second = second

    def fit(self, d):
        X = design(d)
        self.cols = X.columns
        self.p1 = sm.GLM(d["any_use"], X, family=sm.families.Binomial()).fit()
        pos = d["meddol"] > 0
        if self.second == "gamma":
            self.p2 = sm.GLM(d.loc[pos, "meddol"], X[pos], family=sm.families.Gamma(sm.families.links.Log())).fit()
        else:
            self.p2 = sm.OLS(np.log(d.loc[pos, "meddol"]), X[pos]).fit()
            # Duan smearing factor estimated separately by plan group (heteroscedastic retransformation)
            res = np.exp(self.p2.resid)
            self.smear = res.groupby(d.loc[pos, "plan_group"], observed=True).mean()
        return self

    def predict(self, d, plan: str) -> np.ndarray:
        dd = d.copy()
        dd["plan_group"] = pd.Categorical([plan] * len(dd), categories=PLANS)
        X = design(dd).reindex(columns=self.cols, fill_value=0.0)
        p = self.p1.predict(X)
        if self.second == "gamma":
            m = self.p2.predict(X)
        else:
            m = np.exp(self.p2.predict(X)) * float(self.smear.get(plan, self.smear.mean()))
        return np.asarray(p * m)


def arc_elasticity(q_low_price: float, q_high_price: float, p_low: float, p_high: float) -> float:
    """Arc elasticity of quantity with respect to price between two plans."""
    return ((q_high_price - q_low_price) / (q_high_price + q_low_price)) / ((p_high - p_low) / (p_high + p_low))
