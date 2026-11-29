"""Additive LMDI-I decomposition of the Kaya identity CO2 = P x (G/P) x (E/G) x (C/E)."""
from __future__ import annotations

import numpy as np


def logmean(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(np.isclose(a, b), a, (a - b) / (np.log(a) - np.log(b)))


def kaya_lmdi(c0, c1, f0: dict, f1: dict) -> dict:
    """Contribution of each factor to C1 - C0; factors multiply to C at both dates."""
    L = logmean(c1, c0)
    return {k: float(L * np.log(f1[k] / f0[k])) for k in f0}


def factors(pop, gdp, energy, co2):
    return {"Population": pop, "Affluence (GDP per person)": gdp / pop, "Energy intensity (energy per GDP)": energy / gdp,
            "Carbon intensity (CO2 per energy)": co2 / energy}
