"""Association (matched, multiply imputed) and prediction (nested models) analyses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from statsmodels.duration.hazard_regression import PHReg
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sksurv.ensemble import RandomSurvivalForest
from sksurv.metrics import brier_score, concordance_index_censored, concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv

from .data import COMORBIDITIES

# Damped Newton steps: the default full step diverged in some resamples (detected by the
# repeated-split analysis); convergence warnings are turned into errors in the pipeline.
FIT = {"step_size": 0.3, "max_steps": 500}

IMPUTE_COLS = ["age", "male", "bmi", "hdl", "nafld", *COMORBIDITIES]


def features(df: pd.DataFrame, which: str) -> pd.DataFrame:
    X = pd.DataFrame({"age10": (df["age"] - 50) / 10, "age10_sq": ((df["age"] - 50) / 10) ** 2,
                      "male": df["male"]}, index=df.index)
    if which in ("M1", "M2"):
        X["bmi5"] = (df["bmi"] - 30) / 5
        X["bmi5_sq"] = X["bmi5"] ** 2
        X["hdl10"] = (df["hdl"] - 50) / 10
        for c in COMORBIDITIES:
            X[c] = df[c]
    if which == "M2":
        X["nafld"] = df["nafld"]
    return X.astype(float)


def impute(train: pd.DataFrame, others: list[pd.DataFrame], seed: int, posterior: bool = False,
           use_outcome: bool = True):
    """Fit an iterative imputer on ``train`` only and apply it to every frame.

    For the association analysis the outcome (log time, event) is included in
    the imputation model, as recommended for multiple imputation before
    survival analysis. For prediction it must be excluded (``use_outcome=False``):
    a new patient's outcome is unknown when their risk is predicted.
    """
    cols = IMPUTE_COLS + (["log_time", "event"] if use_outcome else [])
    def prep(d):
        return d.assign(log_time=np.log(d["time"]))[cols] if use_outcome else d[cols]
    imp = IterativeImputer(random_state=seed, sample_posterior=posterior, max_iter=15)
    imp.fit(prep(train))
    out = []
    for d in [train, *others]:
        filled = pd.DataFrame(imp.transform(prep(d)), columns=cols, index=d.index)
        out.append(d.assign(bmi=filled["bmi"], hdl=filled["hdl"]))
    return out


def rubin(estimates: np.ndarray, variances: np.ndarray) -> tuple[float, float, float]:
    """Pool m estimates with Rubin's rules; returns estimate and 95% CI (normal approximation with Barnard-Rubin df)."""
    from scipy import stats

    m = len(estimates)
    qbar = estimates.mean()
    ubar = variances.mean()
    b = estimates.var(ddof=1)
    t = ubar + (1 + 1 / m) * b
    r = (1 + 1 / m) * b / ubar if ubar > 0 else 0
    df = (m - 1) * (1 + 1 / r) ** 2 if r > 0 else 1e6
    q = stats.t.ppf(0.975, df)
    return qbar, qbar - q * np.sqrt(t), qbar + q * np.sqrt(t)


def matched_hazard_ratios(cohort: pd.DataFrame, m: int, seed: int) -> pd.DataFrame:
    """HR for NAFLD from Cox models stratified by matched set, progressively adjusted, pooled over m imputations."""
    specs = {
        "Matched (age, sex)": [],
        "+ BMI": ["bmi5", "bmi5_sq"],
        "+ BMI, HDL, comorbidities": ["bmi5", "bmi5_sq", "hdl10", *COMORBIDITIES],
    }
    est = {k: [] for k in specs}
    var = {k: [] for k in specs}
    for i in range(m):
        (d,) = impute(cohort, [], seed + i, posterior=True)
        X = features(d, "M2")
        for k, extra in specs.items():
            cols = ["nafld", *extra]
            # Conditional (matched-set stratified) Cox via statsmodels: no per-stratum baseline is estimated,
            # which keeps 3,800+ strata fast. Breslow handling of ties.
            f = PHReg(d["time"].values, X[cols].values, status=d["event"].values,
                      strata=d["matched_set"].values, ties="breslow").fit()
            est[k].append(f.params[0])
            var[k].append(f.cov_params()[0, 0])
    rows = []
    for k in specs:
        b, lo, hi = rubin(np.array(est[k]), np.array(var[k]))
        rows.append({"Model": k, "Hazard ratio": np.exp(b), "Lower 95%": np.exp(lo), "Upper 95%": np.exp(hi)})
    return pd.DataFrame(rows)


class CoxModel:
    def __init__(self, which: str):
        self.which = which

    def fit(self, d):
        X = features(d, self.which).assign(time=d["time"].values, event=d["event"].values)
        self.m = CoxPHFitter(penalizer=1e-4).fit(X, "time", "event", fit_options=FIT)
        return self

    def risk(self, d, t):
        return 1 - np.asarray(self.m.predict_survival_function(features(d, self.which), times=[t])).ravel()

    def lp(self, d):
        return np.asarray(self.m.predict_log_partial_hazard(features(d, self.which))).ravel()


class ForestModel:
    def __init__(self, seed: int, **params):
        self.seed, self.params = seed, params

    def fit(self, d):
        X = features(d, "M2")
        self.m = RandomSurvivalForest(random_state=self.seed, n_jobs=-1, **self.params)
        self.m.fit(X.values, Surv.from_arrays(d["event"].astype(bool).values, d["time"].values))
        return self

    def risk(self, d, t):
        fns = self.m.predict_survival_function(features(d, "M2").values)
        hi = fns[0].x[-1]
        return np.array([1 - f(min(t, hi)) for f in fns])

    def lp(self, d, t=None):
        r = np.clip(self.risk(d, t or self.horizon), 1e-6, 1 - 1e-6)
        return np.log(-np.log(1 - r))


def km_risk(time, event, t):
    km = KaplanMeierFitter().fit(np.asarray(time), np.asarray(event))
    return float(1 - km.survival_function_at_times(t).iloc[0])


def measures(train, test, risk, lp, horizon) -> dict:
    tr = Surv.from_arrays(train["event"].astype(bool).values, train["time"].values)
    te = Surv.from_arrays(test["event"].astype(bool).values, test["time"].values)
    obs = km_risk(test["time"], test["event"], horizon)
    cal = pd.DataFrame({"lp": lp, "time": test["time"].values, "event": test["event"].values})
    slope = CoxPHFitter().fit(cal, "time", "event", fit_options=FIT).params_["lp"]
    return {
        "harrell_c": concordance_index_censored(te["event"], te["time"], risk)[0],
        "uno_c": concordance_index_ipcw(tr, te, risk, tau=horizon)[0],
        "auc_t": float(np.ravel(cumulative_dynamic_auc(tr, te, risk, [horizon])[0])[0]),
        "brier_t": float(brier_score(tr, te, 1 - risk, [horizon])[1][0]),
        "oe_ratio": obs / float(np.mean(risk)),
        "cal_slope": float(slope),
    }
