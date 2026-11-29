"""Match-outcome models: Poisson goal models with Dixon-Coles correction, Elo, and scoring rules."""
from __future__ import annotations

import numpy as np
from scipy import stats


def score_matrix(lh, la, rho=0.0, G=10):
    """Joint probability of home/away goals 0..G with the Dixon-Coles low-score adjustment."""
    ph = stats.poisson.pmf(np.arange(G + 1), lh)
    pa = stats.poisson.pmf(np.arange(G + 1), la)
    M = np.outer(ph, pa)
    if rho:
        M[0, 0] *= 1 - lh * la * rho
        M[0, 1] *= 1 + lh * rho
        M[1, 0] *= 1 + la * rho
        M[1, 1] *= 1 - rho
    return M / M.sum()


def outcome_probs(M):
    return np.array([np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum()])  # home, draw, away


def rps(p, outcome):
    """Ranked probability score for ordered outcomes (home, draw, away); outcome index 0/1/2."""
    o = np.zeros(3)
    o[outcome] = 1
    return float(np.sum((np.cumsum(p)[:2] - np.cumsum(o)[:2]) ** 2) / 2)


def elo_expect(rh, ra, home):
    return 1 / (1 + 10 ** (-(rh + home - ra) / 400))
