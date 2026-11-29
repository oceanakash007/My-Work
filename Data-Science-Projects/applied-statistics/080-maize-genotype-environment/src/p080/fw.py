"""Finlay-Wilkinson stability regression on an environmental index."""
from __future__ import annotations

import numpy as np
import pandas as pd


def env_index(cell: pd.DataFrame) -> pd.Series:
    """Environment effect = env mean of genotype-centred cell means (adjusts for which genotypes were tested)."""
    gm = cell.groupby("gen")["y"].transform("mean")
    return (cell.y - gm).groupby(cell.env).mean()


def fw(cell: pd.DataFrame, idx: pd.Series, gen) -> dict:
    g = cell[cell.gen == gen]
    x = idx.reindex(g.env).to_numpy()
    y = g.y.to_numpy()
    X = np.column_stack([np.ones(len(x)), x])
    b, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    se = np.sqrt(np.sum(resid ** 2) / (len(y) - 2) / np.sum((x - x.mean()) ** 2))
    return {"mean": y.mean(), "slope": b[1], "slope_se": se, "s2d": float(np.var(resid, ddof=2)), "n_env": len(y)}
