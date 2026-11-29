"""Von Bertalanffy growth curve fitting: L(t) = Linf * (1 - exp(-k * (t - t0)))."""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def vb(t, linf, k, t0):
    return linf * (1 - np.exp(-k * (t - t0)))


def fit_vb(t, L):
    p0 = [max(L) * 1.3, 0.01, -5.0]
    try:
        p, _ = curve_fit(vb, t, L, p0=p0, bounds=([max(L) * 0.8, 1e-5, -100], [max(L) * 20, 1.0, 50]), maxfev=20000)
        resid = L - vb(t, *p)
        return {"linf": p[0], "k": p[1], "t0": p[2], "rmse": float(np.sqrt(np.mean(resid ** 2)))}
    except Exception:
        return None
