"""Ohlsson motorcycle tariff: rating classes, multiplicative GLMs on cells, and Buhlmann-Straub credibility for interaction cells."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

FACTORS = ["age_g", "kon", "zon", "mcklass", "vehage_g", "bonus_g"]
REF = {"age_g": "35-44", "kon": "M", "zon": "4", "mcklass": "3", "vehage_g": "9-14", "bonus_g": "5-7"}


def classes(raw: pd.DataFrame, age_bins, veh_bins) -> pd.DataFrame:
    d = raw.copy()
    al = ["0-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    d["age_g"] = pd.cut(d.agarald, age_bins, right=False, labels=al).astype(str)
    vl = ["0-1", "2-4", "5-8", "9-14", "15+"]
    d["vehage_g"] = pd.cut(d.fordald, veh_bins, right=False, labels=vl).astype(str)
    d["bonus_g"] = pd.cut(d.bonuskl, [0, 2.5, 4.5, 8], labels=["1-2", "3-4", "5-7"]).astype(str)
    d["zon"] = d.zon.astype(str)
    d["mcklass"] = d.mcklass.astype(str)
    return d


def aggregate(d: pd.DataFrame) -> pd.DataFrame:
    return d.groupby(FACTORS, observed=True).agg(duration=("duration", "sum"), claims=("antskad", "sum"), cost=("skadkost", "sum")).reset_index()


def design(cells: pd.DataFrame, levels: dict | None = None) -> tuple[pd.DataFrame, dict]:
    if levels is None:
        levels = {f: sorted(cells[f].unique()) for f in FACTORS}
    X = pd.DataFrame({"const": 1.0}, index=cells.index)
    for f in FACTORS:
        for lv in levels[f]:
            if lv != REF[f]:
                X[f"{f}={lv}"] = (cells[f] == lv).astype(float)
    return X, levels


def fit_freq(cells, X):
    c = cells[cells.duration > 0]
    return sm.GLM(c.claims, X.loc[c.index], family=sm.families.Poisson(), offset=np.log(c.duration)).fit()


def fit_sev(cells, X):
    c = cells[cells.claims > 0]
    return sm.GLM(c.cost / c.claims, X.loc[c.index], family=sm.families.Gamma(sm.families.links.Log()), var_weights=c.claims).fit(scale="X2")


def buhlmann_straub(obs: np.ndarray, exp: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """Credibility factors for group-level multiplicative corrections to a Poisson model.

    For each group j: ratio R_j = O_j / E_j, weight w_j = E_j. Between-group variance of true ratios (a) and
    within (Poisson) variance (s2 = 1 per unit expected count) give Z_j = w_j / (w_j + s2 / a)."""
    df = pd.DataFrame({"g": groups, "O": obs, "E": exp}).groupby("g").sum()
    df = df[df.E > 0]
    R = df.O / df.E
    w = df.E
    Rbar = (w * R).sum() / w.sum()
    s2 = 1.0 * Rbar  # Poisson: Var(O/E | true ratio r) = r / E
    J = len(df)
    a = ((w * (R - Rbar) ** 2).sum() - (J - 1) * s2) / (w.sum() - (w ** 2).sum() / w.sum())
    a = max(a, 1e-8)
    df["Z"] = w / (w + s2 / a)
    df["ratio"] = R
    df["cred_ratio"] = df.Z * R + (1 - df.Z) * Rbar
    df.attrs["a"] = a
    df.attrs["Rbar"] = Rbar
    return df


def poisson_dev(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(2 * np.sum(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)))
