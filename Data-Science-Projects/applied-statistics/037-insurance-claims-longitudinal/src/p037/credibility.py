"""Poisson-gamma (negative binomial) experience rating: shape estimation, posterior means and predictive scores."""
from __future__ import annotations

import numpy as np
from scipy import optimize, special, stats


def nb_negll(log_k, n, mu):
    k = np.exp(log_k)
    return -np.sum(special.gammaln(n + k) - special.gammaln(k) - special.gammaln(n + 1) + k * np.log(k / (k + mu)) + n * np.log(mu / (k + mu)))


def fit_shape(n, mu):
    """MLE of the gamma frailty shape k given policy totals n and their a-priori expected counts mu."""
    r = optimize.minimize_scalar(nb_negll, bounds=(-6, 8), args=(np.asarray(n, float), np.asarray(mu, float)), method="bounded")
    return float(np.exp(r.x))


def posterior_mean(mu_next, n_past, mu_past, k):
    """E[N_next | history] = mu_next * (k + n_past) / (k + mu_past)."""
    return mu_next * (k + n_past) / (k + mu_past)


def nb_logpmf_predictive(y, mu_next, n_past, mu_past, k):
    """Posterior predictive for N_next: negative binomial with shape k + n_past and mean posterior_mean."""
    shape = k + n_past
    m = posterior_mean(mu_next, n_past, mu_past, k)
    p = shape / (shape + m)
    return stats.nbinom.logpmf(y, shape, p)


def poisson_deviance(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu)))


def gini(y, pred):
    o = np.argsort(pred)
    cy = np.cumsum(np.asarray(y)[o]) / np.sum(y)
    x = np.arange(1, len(y) + 1) / len(y)
    return float(1 - 2 * np.trapezoid(np.r_[0, cy], np.r_[0, x]))
