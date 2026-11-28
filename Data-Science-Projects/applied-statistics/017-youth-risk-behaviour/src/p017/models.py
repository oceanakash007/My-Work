"""Data preparation, beta-binomial regression and Rubin's rules for days of physical activity (0-7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from statsmodels.tools.numdiff import approx_hess

TV = {"do not watch": 0, "<1": 0.5, "1": 1, "2": 2, "3": 3, "4": 4, "5+": 5}
SLEEP = {"<5": 4.5, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "10+": 10}
RACE_ORDER = ["White", "Black", "Hispanic", "Asian", "Other"]


def prepare(raw: pd.DataFrame, bmi_range) -> pd.DataFrame:
    """Analysis variables. Race/ethnicity combines the Hispanic item with race, because race is mostly
    missing for Hispanic students; implausible BMI values are set to missing."""
    d = pd.DataFrame(index=raw.index)
    d["days"] = raw["physically_active_7d"]
    d["female"] = raw["gender"].map({"female": 1.0, "male": 0.0})
    d["grade"] = pd.to_numeric(raw["grade"], errors="coerce")
    race = raw["race"].map({"White": "White", "Black or African American": "Black", "Asian": "Asian",
                            "American Indian or Alaska Native": "Other", "Native Hawaiian or Other Pacific Islander": "Other"})
    d["race_eth"] = np.where(raw["hispanic"] == "hispanic", "Hispanic", race)
    d.loc[raw["hispanic"].isna() & race.isna(), "race_eth"] = np.nan
    d["race_eth"] = d["race_eth"].where(d["race_eth"].isin(RACE_ORDER))
    bmi = raw["weight"] / raw["height"] ** 2
    d["bmi"] = bmi.where(bmi.between(*bmi_range))
    d["tv"] = raw["hours_tv_per_school_day"].map(TV)
    d["sleep"] = raw["school_night_hours_sleep"].map(SLEEP)
    d["strength"] = raw["strength_training_7d"]
    d["texting"] = raw["text_while_driving_30d"].map(lambda s: np.nan if pd.isna(s) else (s not in ("0", "did not drive"))).astype(float)
    d.loc[raw["text_while_driving_30d"] == "did not drive", "texting"] = np.nan
    d["drives"] = (raw["text_while_driving_30d"] != "did not drive").astype(float).where(raw["text_while_driving_30d"].notna())
    return d


def design(d: pd.DataFrame) -> pd.DataFrame:
    """Model matrix: sex, grade (9 = reference), race/ethnicity (White = reference), BMI (per 5 kg/m2, centred at 22),
    TV hours, sleep hours (centred at 7)."""
    X = pd.DataFrame({"const": 1.0, "Female": d["female"]}, index=d.index)
    for g in (10, 11, 12):
        X[f"Grade {g}"] = (d["grade"] == g).astype(float)
    for r in RACE_ORDER[1:]:
        X[r] = (d["race_eth"] == r).astype(float)
    X["BMI (per 5 kg/m2)"] = (d["bmi"] - 22) / 5
    X["TV (per hour)"] = d["tv"]
    X["Sleep (per hour)"] = d["sleep"] - 7
    return X


def bb_negloglik(params, X, y, n=7):
    beta, log_phi = params[:-1], params[-1]
    mu = special.expit(X @ beta)
    phi = np.exp(log_phi)               # precision: a + b
    a, b = mu * phi, (1 - mu) * phi
    ll = special.gammaln(n + 1) - special.gammaln(y + 1) - special.gammaln(n - y + 1) + special.betaln(y + a, n - y + b) - special.betaln(a, b)
    return -np.sum(ll)


def fit_betabinomial(X: np.ndarray, y: np.ndarray, n: int = 7) -> dict:
    """Beta-binomial regression with logit mean and constant precision; SEs from the numerical Hessian."""
    p0 = np.r_[np.zeros(X.shape[1]), 0.0]
    p0[0] = special.logit(np.clip(y.mean() / n, 0.01, 0.99))
    res = optimize.minimize(bb_negloglik, p0, args=(X, y, n), method="BFGS", options={"gtol": 1e-6, "maxiter": 2000})
    H = approx_hess(res.x, bb_negloglik, args=(X, y, n))
    cov = np.linalg.inv(H)
    return {"params": res.x, "cov": cov, "loglik": -res.fun, "converged": bool(res.success) or np.allclose(res.jac, 0, atol=1e-2),
            "rho": 1 / (1 + np.exp(res.x[-1]))}


def bb_pmf(mu, phi, n=7):
    k = np.arange(n + 1)
    a, b = mu[:, None] * phi, (1 - mu[:, None]) * phi
    return np.exp(special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1) + special.betaln(k + a, n - k + b) - special.betaln(a, b))


def rubin(estimates: np.ndarray, variances: np.ndarray, n_obs: int, k_params: int) -> dict:
    """Rubin's rules with the Barnard-Rubin small-sample degrees of freedom (per parameter)."""
    m = estimates.shape[0]
    qbar = estimates.mean(0)
    ubar = variances.mean(0)
    b = estimates.var(0, ddof=1)
    t = ubar + (1 + 1 / m) * b
    lam = np.where(t > 0, (1 + 1 / m) * b / t, 0)
    nu_old = (m - 1) / np.maximum(lam, 1e-12) ** 2
    nu_com = n_obs - k_params
    nu_obs = (nu_com + 1) / (nu_com + 3) * nu_com * (1 - lam)
    nu = 1 / (1 / nu_old + 1 / nu_obs)
    tq = stats.t.ppf(0.975, nu)
    se = np.sqrt(t)
    return {"estimate": qbar, "se": se, "lo": qbar - tq * se, "hi": qbar + tq * se, "fmi": lam, "df": nu}


def mice(d: pd.DataFrame, cols: dict, rng, n_iter: int = 10, donors: int = 5) -> pd.DataFrame:
    """One multiply-imputed data set by chained equations.

    cols maps variable -> 'pmm' (predictive mean matching, for numeric/ordinal) or 'cat' (multinomial logistic draw).
    Each conditional model is fitted to a bootstrap sample of the observed cases to propagate parameter uncertainty.
    """
    from sklearn.linear_model import LinearRegression, LogisticRegression

    d = d[list(cols)].copy()
    miss = {c: d[c].isna().to_numpy() for c in cols}
    for c in cols:  # start from random draws of observed values
        obs = d.loc[~miss[c], c].to_numpy()
        d.loc[miss[c], c] = rng.choice(obs, miss[c].sum())

    def predictors(target):
        X = []
        for c, kind in cols.items():
            if c == target:
                continue
            if kind == "cat":
                X.append(pd.get_dummies(d[c].astype(str), prefix=c, drop_first=True, dtype=float))
            else:
                X.append(d[[c]].astype(float))
        return pd.concat(X, axis=1).to_numpy()

    for _ in range(n_iter):
        for c, kind in cols.items():
            m = miss[c]
            if not m.any():
                continue
            X = predictors(c)
            obs_idx = np.flatnonzero(~m)
            boot = rng.choice(obs_idx, len(obs_idx))
            if kind == "cat":
                y = d[c].astype(str).to_numpy()
                mdl = LogisticRegression(max_iter=500).fit(X[boot], y[boot])
                P = mdl.predict_proba(X[m])
                u = rng.random(len(P))[:, None]
                d.loc[m, c] = mdl.classes_[(P.cumsum(1) < u).sum(1).clip(max=len(mdl.classes_) - 1)]
            else:
                y = d[c].astype(float).to_numpy()
                mdl = LinearRegression().fit(X[boot], y[boot])
                pred_obs = mdl.predict(X[obs_idx])
                pred_mis = mdl.predict(X[m])
                order = np.argsort(pred_obs)
                pos = np.searchsorted(pred_obs[order], pred_mis)
                lo = np.clip(pos - donors // 2 - 1, 0, len(order) - donors)
                pick = lo + rng.integers(0, donors, len(pos))
                d.loc[m, c] = y[obs_idx[order[pick]]]
    return d
