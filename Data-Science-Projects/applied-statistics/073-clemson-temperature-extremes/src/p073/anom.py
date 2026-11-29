"""Daily anomalies relative to a smoothed day-of-year climatology."""
from __future__ import annotations

import numpy as np
import pandas as pd


def climatology(dates: pd.Series, x: pd.Series, base_mask: pd.Series, K: int = 3) -> np.ndarray:
    """Harmonic (K pairs) day-of-year climatology fitted on base-period days; returns climatology for all days."""
    doy = dates.dt.dayofyear.to_numpy()
    cols = [np.ones(len(doy))]
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
    Z = np.column_stack(cols)
    ok = base_mask.to_numpy() & x.notna().to_numpy()
    b = np.linalg.lstsq(Z[ok], x.to_numpy()[ok], rcond=None)[0]
    return Z @ b
