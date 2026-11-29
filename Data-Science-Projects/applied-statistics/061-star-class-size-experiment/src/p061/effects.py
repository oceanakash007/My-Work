"""Standardisation and school-fixed-effect treatment estimates with classroom-clustered errors."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def standardise(df: pd.DataFrame, col: str, ref_mask: pd.Series) -> pd.Series:
    """Scale a score to SD units of the reference (regular-class) group within the frame."""
    m, s = df.loc[ref_mask, col].mean(), df.loc[ref_mask, col].std()
    return (df[col] - m) / s


def fe_effect(df: pd.DataFrame, y: str, extra: str = "") -> tuple[float, float, float]:
    """Small-class effect with school fixed effects (randomisation was within school), clustered by teacher."""
    f = f"{y} ~ small + aide + C(sch){extra}"
    fit = smf.ols(f, df).fit(cov_type="cluster", cov_kwds={"groups": df.tch})
    c = fit.conf_int().loc["small"]
    return float(fit.params["small"]), float(c[0]), float(c[1])
