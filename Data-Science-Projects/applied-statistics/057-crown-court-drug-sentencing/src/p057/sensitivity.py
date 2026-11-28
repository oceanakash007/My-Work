"""Omitted-variable sensitivity for a regression coefficient (Cinelli & Hazlett 2020) and AME helper."""
from __future__ import annotations

import numpy as np
from scipy import stats


def robustness_value(t: float, dof: int, q: float = 1.0, alpha: float | None = None) -> float:
    """Minimal partial R2 that a confounder needs with both treatment and outcome to reduce the
    estimate by 100q% (alpha=None) or to make it insignificant at level alpha."""
    f = q * abs(t) / np.sqrt(dof)
    if alpha is not None:
        f = f - stats.t.ppf(1 - alpha / 2, dof - 1) / np.sqrt(dof - 1)
        if f <= 0:
            return 0.0
    return 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)


def partial_r2(t: float, dof: int) -> float:
    return t ** 2 / (t ** 2 + dof)


def ame_binary(fit, df, var):
    one, zero = df.copy(), df.copy()
    one[var], zero[var] = 1, 0
    return float(np.mean(fit.predict(one) - fit.predict(zero)))
