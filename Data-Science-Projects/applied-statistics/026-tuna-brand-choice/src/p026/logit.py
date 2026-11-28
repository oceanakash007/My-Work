"""Conditional and nested logit for brand choice with alternative-specific constants, price and loyalty."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special
from statsmodels.tools.numdiff import approx_hess


def utilities(theta, P, L, n_alt, use_loyalty):
    """theta = [ASC_2..ASC_J, beta_price, (beta_loyalty)]; P, L: n x J price and lagged-choice matrices."""
    asc = np.r_[0.0, theta[: n_alt - 1]]
    v = asc[None, :] + theta[n_alt - 1] * P
    if use_loyalty:
        v = v + theta[n_alt] * L
    return v


def mnl_negll(theta, P, L, y, use_loyalty):
    v = utilities(theta, P, L, P.shape[1], use_loyalty)
    return -(v[np.arange(len(y)), y] - special.logsumexp(v, axis=1)).sum()


def nested_probs(theta, P, L, nest_of, use_loyalty):
    """Nested logit: last parameters are log nest dissimilarities (lambda in (0, 1])."""
    J = P.shape[1]
    k = J + (1 if use_loyalty else 0)
    v = utilities(theta[:k], P, L, J, use_loyalty)
    lam = special.expit(theta[k:]) * 0.999 + 0.001
    nests = np.unique(nest_of)
    lam_j = lam[nest_of]
    iv = np.column_stack([special.logsumexp(v[:, nest_of == m] / lam[m], axis=1) for m in nests])
    top = lam[None, :] * iv
    p_nest = np.exp(top - special.logsumexp(top, axis=1, keepdims=True))
    within = np.exp(v / lam_j[None, :] - iv[:, nest_of])
    return p_nest[:, nest_of] * within, lam


def nl_negll(theta, P, L, y, nest_of, use_loyalty):
    pr, _ = nested_probs(theta, P, L, nest_of, use_loyalty)
    return -np.log(np.clip(pr[np.arange(len(y)), y], 1e-300, None)).sum()


def fit(f, x0, args, cluster=None, scores=None):
    r = optimize.minimize(f, x0, args=args, method="BFGS", options={"gtol": 1e-6, "maxiter": 5000})
    H = approx_hess(r.x, f, args=args)
    cov = np.linalg.inv(H)
    if cluster is not None:
        # cluster-robust sandwich using numerical per-observation scores aggregated by cluster
        eps = 1e-5
        P, L, y = args[0], args[1], args[2]
        k = len(r.x)
        G = np.zeros((len(np.unique(cluster)), k))
        codes = pd.factorize(cluster)[0]
        for j in range(k):
            tp, tm = r.x.copy(), r.x.copy()
            tp[j] += eps
            tm[j] -= eps
            lp = per_obs_ll(f, tp, args)
            lm = per_obs_ll(f, tm, args)
            G[:, j] = np.bincount(codes, weights=(lp - lm) / (2 * eps))
        cov = cov @ (G.T @ G) @ cov
    return {"theta": r.x, "cov": cov, "se": np.sqrt(np.diag(cov)), "ll": -r.fun, "converged": bool(r.success) or np.max(np.abs(r.jac)) < 1e-2}


def per_obs_ll(f, theta, args):
    P, L, y = args[0], args[1], args[2]
    if f is mnl_negll:
        v = utilities(theta, P, L, P.shape[1], args[3])
        return v[np.arange(len(y)), y] - special.logsumexp(v, axis=1)
    pr, _ = nested_probs(theta, P, L, args[3], args[4])
    return np.log(np.clip(pr[np.arange(len(y)), y], 1e-300, None))


def mnl_probs(theta, P, L, use_loyalty):
    v = utilities(theta, P, L, P.shape[1], use_loyalty)
    return np.exp(v - special.logsumexp(v, axis=1, keepdims=True))


def elasticities(prob_fn, P, eps=1e-4):
    """Average arc elasticity matrix E[j, k]: % change in share of j for a 1% change in price of k (numerical)."""
    base = prob_fn(P).mean(0)
    J = P.shape[1]
    E = np.zeros((J, J))
    for k in range(J):
        P2 = P.copy()
        P2[:, k] *= 1 + eps
        E[:, k] = (prob_fn(P2).mean(0) / base - 1) / eps
    return E
