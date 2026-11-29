"""Airbags and death in towed-vehicle crashes (NASS CDS 1997-2002).

Survey-weighted logistic regression with standard errors clustered by
primary sampling unit (the first field of ``caseid``), progressive confounder
adjustment, effect modification by crash direction, a demonstration of
collider bias from conditioning on deployment, and a doubly robust estimate
that combines survey weights with inverse-probability-of-treatment weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

SPEEDS = ["1-9km/h", "10-24", "25-39", "40-54", "55+"]
ADJUSTMENTS = {
    "Crude": [],
    "+ seatbelt": ["belted"],
    "+ impact speed": ["belted", "speed"],
    "+ frontal impact": ["belted", "speed", "frontal"],
    "+ occupant age, sex, role": ["belted", "speed", "frontal", "occupant"],
    "+ vehicle model year": ["belted", "speed", "frontal", "occupant", "vehyear"],
}


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    d = d[d["weight"] > 0].dropna(subset=["yearVeh"]).reset_index(drop=True)
    d["dead"] = (d["dead"] == "dead").astype(int)
    d["airbag"] = (d["airbag"] == "airbag").astype(int)
    d["belted"] = (d["seatbelt"] == "belted").astype(int)
    d["female"] = (d["sex"] == "f").astype(int)
    d["driver"] = (d["occRole"] == "driver").astype(int)
    d["speed"] = pd.Categorical(d["dvcat"], categories=SPEEDS)
    d["psu"] = d["caseid"].str.split(":").str[0]
    d["vehicle"] = d["yearacc"].astype(str) + ":" + d["caseid"]
    d["age10"] = (d["ageOFocc"] - 35) / 10
    d["vehyear"] = d["yearVeh"]
    return d


def design(d: pd.DataFrame, terms: list[str], exposure: str = "airbag") -> pd.DataFrame:
    parts = [d[[exposure]].astype(float)]
    for t in terms:
        if t == "belted":
            parts.append(d[["belted"]].astype(float))
        elif t == "speed":
            parts.append(pd.get_dummies(d["speed"], prefix="speed", drop_first=True, dtype=float))
        elif t == "frontal":
            parts.append(d[["frontal"]].astype(float))
        elif t == "occupant":
            parts.append(pd.DataFrame({"age10": d["age10"], "age10_sq": d["age10"] ** 2, "female": d["female"],
                                       "driver": d["driver"]}, index=d.index))
        elif t == "vehyear":
            v = (d["vehyear"] - 1994) / 5
            parts.append(pd.DataFrame({"vehyear5": v, "vehyear5_sq": v ** 2}, index=d.index))
        elif t == "deploy":
            parts.append(d[["deploy"]].astype(float))
    return sm.add_constant(pd.concat(parts, axis=1), has_constant="add")


def weighted_logit(d: pd.DataFrame, X: pd.DataFrame, weights=None):
    """Logistic regression with (survey) weights; SEs clustered by PSU."""
    w = d["weight"] if weights is None else weights
    return sm.GLM(d["dead"], X, family=sm.families.Binomial(), freq_weights=None, var_weights=np.asarray(w)).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["psu"])[0]})


def or_ci(fit, term="airbag"):
    b, se = fit.params[term], fit.bse[term]
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))


def kish_deff(w: np.ndarray) -> float:
    """Kish design effect due to unequal weighting: n * sum(w^2) / sum(w)^2."""
    w = np.asarray(w, float)
    return float(len(w) * np.sum(w ** 2) / np.sum(w) ** 2)


def e_value(rr: float) -> float:
    """E-value for a risk ratio (VanderWeele and Ding 2017); for RR < 1 the reciprocal is used."""
    rr = 1 / rr if rr < 1 else rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def doubly_robust(d: pd.DataFrame, survey_w: np.ndarray) -> dict:
    """Augmented IPW estimate of the survey-weighted risk difference and risk ratio for airbags.

    Propensity: survey-weighted logit of airbag on vehicle model year, crash and occupant covariates.
    Outcome: survey-weighted logit of death on the same covariates, fitted separately by airbag status.
    """
    covs = ["belted", "speed", "frontal", "occupant", "vehyear"]
    Xp = design(d, covs).drop(columns="airbag")
    ps = sm.GLM(d["airbag"], Xp, family=sm.families.Binomial(), var_weights=survey_w).fit().predict(Xp)
    clipped = float(np.mean((ps < 0.01) | (ps > 0.99)))
    ps = np.clip(ps, 0.01, 0.99)
    mu = {}
    for a in (0, 1):
        m = d["airbag"] == a
        f = sm.GLM(d.loc[m, "dead"], Xp[m], family=sm.families.Binomial(), var_weights=survey_w[m.to_numpy()]).fit()
        mu[a] = np.asarray(f.predict(Xp))
    A, Y = d["airbag"].to_numpy(), d["dead"].to_numpy()
    psi1 = mu[1] + A * (Y - mu[1]) / ps
    psi0 = mu[0] + (1 - A) * (Y - mu[0]) / (1 - ps)
    w = survey_w / survey_w.sum()
    r1, r0 = float(np.sum(w * psi1)), float(np.sum(w * psi0))
    return {"risk_airbag": r1, "risk_none": r0, "rd": r1 - r0, "rr": r1 / r0, "ps": ps, "clipped": clipped}


def overlap_years(d: pd.DataFrame, lo: float = 0.05, hi: float = 0.95, min_n: int = 100) -> list[int]:
    """Model years in which both airbag and non-airbag vehicles are reasonably common (weighted share in [lo, hi])."""
    g = d.groupby("vehyear").apply(lambda s: pd.Series({"share": np.average(s.airbag, weights=s.weight), "n": len(s)}),
                                   include_groups=False)
    return sorted(int(y) for y in g[(g.share >= lo) & (g.share <= hi) & (g.n >= min_n)].index)
