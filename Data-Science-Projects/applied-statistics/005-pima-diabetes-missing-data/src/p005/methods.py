"""Missing-data strategies for a logistic diabetes model, and their evaluation.

In the Pima data, zeros in glucose, diastolic blood pressure, skinfold
thickness, serum insulin and BMI are physiologically impossible and denote
missing measurements. Strategies compared:

* ``zeros``      - keep the zeros as if they were measurements (a common error)
* ``complete``   - drop every row with any missing value
* ``mean``       - replace missing values by the column mean
* ``indicator``  - mean imputation plus a missingness indicator per variable
* ``mi``         - multiple imputation by chained equations, pooled with Rubin's rules
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

COLS = ["pregnancies", "glucose", "bp", "skin", "insulin", "bmi", "pedigree", "age"]
ZERO_MEANS_MISSING = ["glucose", "bp", "skin", "insulin", "bmi"]
# Coefficients are reported per clinically interpretable unit.
UNITS = {"pregnancies": 1, "glucose": 10, "bp": 10, "skin": 10, "insulin": 50, "bmi": 5, "pedigree": 0.5, "age": 10}
LABELS = {"pregnancies": "Pregnancies (per 1)", "glucose": "Glucose (per 10 mg/dl)", "bp": "Diastolic BP (per 10 mmHg)",
          "skin": "Skinfold (per 10 mm)", "insulin": "Insulin (per 50 uU/ml)", "bmi": "BMI (per 5 kg/m2)",
          "pedigree": "Pedigree function (per 0.5)", "age": "Age (per 10 years)"}
STRATEGIES = ["zeros", "complete", "mean", "indicator", "mi"]
NAMES = {"zeros": "Zeros as values", "complete": "Complete cases", "mean": "Mean imputation",
         "indicator": "Mean + missing indicator", "mi": "Multiple imputation"}


def load(path) -> pd.DataFrame:
    d = pd.read_csv(path, header=None, names=COLS + ["diabetes"])
    if d.shape != (768, 9):
        raise ValueError(f"Unexpected shape {d.shape}")
    return d


def with_nan(d: pd.DataFrame) -> pd.DataFrame:
    out = d.copy()
    for c in ZERO_MEANS_MISSING:
        out.loc[out[c] == 0, c] = np.nan
    return out


def scaled(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(**{c: X[c] / UNITS[c] for c in COLS if c in X})


def logit(X: pd.DataFrame, y) -> sm.GLM:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.GLM(np.asarray(y), sm.add_constant(X, has_constant="add"), family=sm.families.Binomial()).fit()


def mi_datasets(dn: pd.DataFrame, m: int, seed: int, include_outcome: bool = True) -> list[pd.DataFrame]:
    """m imputed copies; the outcome is a predictor in the imputation model when estimating coefficients."""
    cols = COLS + (["diabetes"] if include_outcome else [])
    out = []
    for i in range(m):
        imp = IterativeImputer(random_state=seed + i, sample_posterior=True, max_iter=20,
                               min_value=0.0)
        filled = pd.DataFrame(imp.fit_transform(dn[cols]), columns=cols, index=dn.index)
        out.append(dn.assign(**{c: filled[c] for c in COLS}))
    return out


def rubin(est: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised Rubin's rules with Barnard-Rubin degrees of freedom (complete-data df taken as large)."""
    m = est.shape[0]
    qbar, ubar, b = est.mean(0), var.mean(0), est.var(0, ddof=1)
    t = ubar + (1 + 1 / m) * b
    r = np.where(ubar > 0, (1 + 1 / m) * b / ubar, 0)
    df = np.where(r > 0, (m - 1) * (1 + 1 / np.maximum(r, 1e-12)) ** 2, 1e6)
    q = stats.t.ppf(0.975, df)
    return qbar, qbar - q * np.sqrt(t), qbar + q * np.sqrt(t)


def fit_strategy(d: pd.DataFrame, strategy: str, m: int = 20, seed: int = 0) -> pd.DataFrame:
    """Log-odds coefficients (per unit in UNITS) with 95% CI for one strategy."""
    dn = with_nan(d)
    y = d["diabetes"]
    if strategy == "zeros":
        f = logit(scaled(d[COLS]), y)
    elif strategy == "complete":
        cc = dn.dropna()
        f = logit(scaled(cc[COLS]), cc["diabetes"])
    elif strategy == "mean":
        f = logit(scaled(dn[COLS].fillna(dn[COLS].mean())), y)
    elif strategy == "indicator":
        X = scaled(dn[COLS].fillna(dn[COLS].mean()))
        for c in ZERO_MEANS_MISSING:
            if dn[c].isna().any():
                X[f"{c}_missing"] = dn[c].isna().astype(float)
        f = logit(X, y)
    elif strategy == "mi":
        ests, vars_ = [], []
        for di in mi_datasets(dn, m, seed):
            g = logit(scaled(di[COLS]), di["diabetes"])
            ests.append(g.params[COLS].to_numpy()); vars_.append(np.diag(g.cov_params().loc[COLS, COLS]))
        b, lo, hi = rubin(np.array(ests), np.array(vars_))
        return pd.DataFrame({"term": COLS, "coef": b, "lo": lo, "hi": hi})
    else:
        raise ValueError(strategy)
    ci = f.conf_int()
    return pd.DataFrame({"term": COLS, "coef": f.params[COLS].to_numpy(), "lo": ci.loc[COLS, 0].to_numpy(),
                         "hi": ci.loc[COLS, 1].to_numpy()})


def predict_strategy(train: pd.DataFrame, test: pd.DataFrame, strategy: str, m: int, seed: int) -> np.ndarray:
    """Predicted probabilities for ``test`` from a model trained on ``train`` (no outcome used for test rows)."""
    trn, tst = with_nan(train), with_nan(test)
    if strategy == "zeros":
        f = logit(scaled(train[COLS]), train["diabetes"])
        return np.asarray(f.predict(sm.add_constant(scaled(test[COLS]), has_constant="add")))
    if strategy in ("mean", "indicator"):
        mu = trn[COLS].mean()
        Xtr, Xte = scaled(trn[COLS].fillna(mu)), scaled(tst[COLS].fillna(mu))
        if strategy == "indicator":
            for c in ZERO_MEANS_MISSING:
                if trn[c].isna().any():
                    Xtr[f"{c}_missing"] = trn[c].isna().astype(float)
                    Xte[f"{c}_missing"] = tst[c].isna().astype(float)
        f = logit(Xtr, train["diabetes"])
        return np.asarray(f.predict(sm.add_constant(Xte, has_constant="add")))
    if strategy == "mi":
        preds = []
        for i in range(m):
            imp = IterativeImputer(random_state=seed + i, sample_posterior=True, max_iter=20, min_value=0.0)
            imp.fit(trn[COLS])                                   # imputation model without outcome
            Xtr = pd.DataFrame(imp.transform(trn[COLS]), columns=COLS)
            Xte = pd.DataFrame(imp.transform(tst[COLS]), columns=COLS)
            f = logit(scaled(Xtr), train["diabetes"].to_numpy())
            preds.append(np.asarray(f.predict(sm.add_constant(scaled(Xte), has_constant="add"))))
        return np.mean(preds, axis=0)
    raise ValueError(strategy)
