"""Plot-year community summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd


def shannon(counts) -> float:
    c = np.asarray(counts, float)
    c = c[c > 0]
    if c.sum() == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def plot_year(s: pd.DataFrame, krats) -> pd.DataFrame:
    s = s.copy()
    s["krat"] = s.species_id.isin(krats)
    g = s.groupby(["plot_id", "year"])
    out = g.agg(total=("record_id", "size"), krat=("krat", "sum")).reset_index()
    out["other"] = out.total - out.krat
    out["shannon"] = g.species_id.apply(lambda x: shannon(x.value_counts().to_numpy())).to_numpy()
    out["richness"] = g.species_id.nunique().to_numpy()
    return out
