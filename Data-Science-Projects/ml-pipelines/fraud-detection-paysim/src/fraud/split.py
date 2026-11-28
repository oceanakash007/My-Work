"""Chronological train / validation / test split on whole time steps."""
from __future__ import annotations

import numpy as np
import pandas as pd


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> dict[str, np.ndarray]:
    """Boolean masks for train / val / test.

    Fraud patterns drift and transactions from one hour are correlated, so a
    random split would let the model peek at the future. Cut points fall on
    step boundaries so no hour is shared between two splits.
    """
    if not 0 < train_frac < train_frac + val_frac < 1:
        raise ValueError("Need 0 < train_frac < train_frac + val_frac < 1")
    counts = df["step"].value_counts().sort_index()
    cum = counts.cumsum() / counts.sum()
    s_train = int(cum.index[np.searchsorted(cum.values, train_frac)])
    s_val = int(cum.index[np.searchsorted(cum.values, train_frac + val_frac)])
    if not s_train < s_val < int(counts.index.max()):
        raise ValueError("Too few distinct time steps for a three-way chronological split")
    step = df["step"].to_numpy()
    return {
        "train": step <= s_train,
        "val": (step > s_train) & (step <= s_val),
        "test": step > s_val,
    }
