"""Area under the disease progress curve (trapezoid) from repeated 1-9 resistance scores."""
from __future__ import annotations

import numpy as np


def audpc(days, score, top=9):
    """Disease = top - score (0 healthy). Returns trapezoidal area divided by the assessment span (mean disease)."""
    o = np.argsort(days)
    t = np.asarray(days, float)[o]
    dis = top - np.asarray(score, float)[o]
    if len(t) < 2 or t[-1] == t[0]:
        return float(dis.mean())
    return float(np.trapezoid(dis, t) / (t[-1] - t[0]))
