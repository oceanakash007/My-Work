"""Free light chains and mortality: data preparation, splines, imputation and models."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceWarning
from patsy import build_design_matrices, dmatrix
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

FIT = {"step_size": 0.5, "max_steps": 500}


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per person; FLC = kappa + lambda; time 0 (sample on day of death) set to 0.5 days."""
    d = pd.DataFrame({
        "age": raw["age"].astype(float), "male": (raw["sex"] == "M").astype(int),
        "sample_yr": raw["sample.yr"].astype(int), "kappa": raw["kappa"], "lambda": raw["lambda"],
        "flc": raw["kappa"] + raw["lambda"], "flc_grp": raw["flc.grp"].astype(int),
        "creatinine": raw["creatinine"], "mgus": raw["mgus"].astype(int),
        "time": raw["futime"].where(raw["futime"] > 0, 0.5).astype(float), "event": raw["death"].astype(int),
        "chapter": raw["chapter"].fillna("Alive"),
    })
    d["log2_flc"] = np.log2(d["flc"])
    d["log_creat"] = np.log(d["creatinine"])
    d["top_decile"] = (d["flc_grp"] == 10).astype(int)
    d["cause"] = d["chapter"].where(d["chapter"].isin(["Alive", "Circulatory", "Neoplasms", "Respiratory"]), "Other")
    return d


def impute(d: pd.DataFrame, seed: int, posterior: bool = True) -> pd.DataFrame:
    """Impute log creatinine with an iterative model including the outcome (log time, event)."""
    cols = ["age", "male", "log2_flc", "mgus", "log_creat", "event"]
    X = d[cols].assign(log_time=np.log(d["time"]))
    imp = IterativeImputer(random_state=seed, sample_posterior=posterior, max_iter=15)
    filled = imp.fit_transform(X)
    out = d.copy()
    out["log_creat"] = filled[:, cols.index("log_creat")]
    return out


class SplineBasis:
    """Natural cubic regression spline basis fixed on the full data (so all fits share knots)."""

    def __init__(self, x: np.ndarray, df: int, name: str):
        self.name = name
        self.design = dmatrix(f"cr(x, df={df}) - 1", {"x": x}, return_type="dataframe").design_info

    def __call__(self, x) -> pd.DataFrame:
        m = build_design_matrices([self.design], {"x": np.asarray(x, float)}, return_type="dataframe")[0]
        m.columns = [f"{self.name}_s{i}" for i in range(m.shape[1])]
        return m


def design(d: pd.DataFrame, age_sp: SplineBasis, exposure: str, flc_sp: SplineBasis | None = None,
           adjust: tuple[str, ...] = ()) -> pd.DataFrame:
    """Model matrix. ``exposure`` in {'none', 'linear', 'spline', 'top_decile'}.

    Spline bases are centred: one spline column is dropped (absorbed in the
    baseline hazard) to keep the Cox model identifiable.
    """
    a = age_sp(d["age"]).iloc[:, 1:]
    X = pd.concat([a.reset_index(drop=True), d[["male", *adjust]].reset_index(drop=True)], axis=1)
    if exposure == "linear":
        X["log2_flc"] = d["log2_flc"].values
    elif exposure == "spline":
        X = pd.concat([X, flc_sp(d["log2_flc"]).iloc[:, 1:].reset_index(drop=True)], axis=1)
    elif exposure == "top_decile":
        X["top_decile"] = d["top_decile"].values
    return X.astype(float)


def cox(X: pd.DataFrame, time, event, entry=None) -> CoxPHFitter:
    df = X.assign(time=np.asarray(time), event=np.asarray(event))
    kw = {}
    if entry is not None:
        df["entry"] = np.asarray(entry)
        kw["entry_col"] = "entry"
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return CoxPHFitter().fit(df, "time", "event", fit_options=FIT, **kw)


def rubin(est: np.ndarray, var: np.ndarray) -> tuple[float, float, float]:
    m = len(est)
    qbar, ubar, b = est.mean(), var.mean(), est.var(ddof=1)
    t = ubar + (1 + 1 / m) * b
    r = (1 + 1 / m) * b / ubar if ubar > 0 else 0.0
    dfree = (m - 1) * (1 + 1 / r) ** 2 if r > 0 else 1e6
    q = stats.t.ppf(0.975, dfree)
    return float(qbar), float(qbar - q * np.sqrt(t)), float(qbar + q * np.sqrt(t))


def spline_curve(fit: CoxPHFitter, flc_sp: SplineBasis, grid: np.ndarray, ref: float) -> pd.DataFrame:
    """Log hazard ratio (and 95% CI) of each grid value of log2(FLC) relative to ``ref``."""
    cols = [c for c in fit.params_.index if c.startswith(flc_sp.name)]
    B = flc_sp(grid).iloc[:, 1:].to_numpy() - flc_sp([ref]).iloc[:, 1:].to_numpy()
    beta = fit.params_[cols].to_numpy()
    V = fit.variance_matrix_.loc[cols, cols].to_numpy()
    lhr = B @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", B, V, B))
    return pd.DataFrame({"log2_flc": grid, "hr": np.exp(lhr), "lo": np.exp(lhr - 1.96 * se), "hi": np.exp(lhr + 1.96 * se)})


def lr_test(full: CoxPHFitter, reduced: CoxPHFitter) -> tuple[float, int, float]:
    stat = 2 * (full.log_likelihood_ - reduced.log_likelihood_)
    df = len(full.params_) - len(reduced.params_)
    return float(stat), int(df), float(stats.chi2.sf(stat, df))
