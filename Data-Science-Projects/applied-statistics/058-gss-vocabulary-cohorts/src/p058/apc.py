"""Age-period-cohort helpers: cohort construction and the linear identification problem."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_cohort(d: pd.DataFrame, width: int = 5) -> pd.DataFrame:
    d = d.copy()
    d["birth"] = d.year - d.age
    d["cohort"] = (np.floor(d.birth / width) * width).astype(int)
    return d


def linear_dependence(d: pd.DataFrame) -> float:
    """Rank deficiency check: residual of birth year regressed on (year, age) is identically zero."""
    X = np.column_stack([np.ones(len(d)), d.year, d.age])
    beta, *_ = np.linalg.lstsq(X, d.year - d.age, rcond=None)
    return float(np.max(np.abs((d.year - d.age) - X @ beta)))
