"""Per-label threshold selection maximising F1 on validation scores."""
from __future__ import annotations

import numpy as np


def best_threshold(y, s, grid=None):
    grid = np.quantile(s, np.linspace(0.5, 0.999, 60)) if grid is None else grid
    best_t, best_f = 0.0, -1.0
    for t in np.r_[0.0, grid]:
        p = s > t
        tp = np.sum(p & (y == 1)); fp = np.sum(p & (y == 0)); fn = np.sum(~p & (y == 1))
        f = 2 * tp / max(2 * tp + fp + fn, 1)
        if f > best_f:
            best_t, best_f = t, f
    return best_t
