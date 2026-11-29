"""Univariate Gaussian hidden Markov model: scaled forward-backward, EM (Baum-Welch), Viterbi and predictive densities."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _emis(x, mu, sd):
    return stats.norm.pdf(x[:, None], mu[None, :], sd[None, :]) + 1e-300


def forward(x, pi, A, mu, sd):
    B = _emis(x, mu, sd)
    T, K = B.shape
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[0]
    c[0] = a.sum()
    alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c, B


def backward(B, A, c):
    T, K = B.shape
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
    return beta


def fit(x, K, rng, n_starts=5, max_iter=300, tol=1e-6):
    """EM with several random starts; returns the best fit by log-likelihood."""
    best = None
    for _ in range(n_starts):
        qs = np.sort(rng.choice(x, K, replace=False))
        mu = qs.copy() if K > 1 else np.array([x.mean()])
        sd = np.full(K, x.std()) * rng.uniform(0.5, 1.5, K)
        A = np.full((K, K), 0.05 / max(K - 1, 1)) + np.eye(K) * (0.95 - 0.05 / max(K - 1, 1)) if K > 1 else np.ones((1, 1))
        pi = np.full(K, 1 / K)
        ll_old = -np.inf
        for it in range(max_iter):
            alpha, c, B = forward(x, pi, A, mu, sd)
            beta = backward(B, A, c)
            gamma = alpha * beta
            gamma /= gamma.sum(1, keepdims=True)
            xi = (alpha[:-1, :, None] * A[None] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
            ll = np.log(c).sum()
            pi = gamma[0]
            A = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
            w = gamma.sum(0)
            mu = (gamma * x[:, None]).sum(0) / w
            sd = np.sqrt((gamma * (x[:, None] - mu) ** 2).sum(0) / w).clip(1e-4)
            if ll - ll_old < tol:
                break
            ll_old = ll
        order = np.argsort(sd)
        res = {"pi": pi[order], "A": A[np.ix_(order, order)], "mu": mu[order], "sd": sd[order], "ll": ll, "iter": it + 1}
        if best is None or res["ll"] > best["ll"]:
            best = res
    k = K * K - K + 2 * K + (K - 1)  # transitions, means, sds, initial
    best["n_params"] = k
    best["bic"] = -2 * best["ll"] + k * np.log(len(x))
    return best


def viterbi(x, m):
    B = np.log(_emis(x, m["mu"], m["sd"]))
    lA = np.log(m["A"] + 1e-300)
    T, K = B.shape
    delta = np.log(m["pi"] + 1e-300) + B[0]
    psi = np.zeros((T, K), int)
    for t in range(1, T):
        s = delta[:, None] + lA
        psi[t] = s.argmax(0)
        delta = s.max(0) + B[t]
    path = np.empty(T, int)
    path[-1] = delta.argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def predictive_loglik(x_test, m, x_train):
    """One-step-ahead predictive log density on test data, filtering forward from the end of training (parameters fixed)."""
    alpha, c, _ = forward(x_train, m["pi"], m["A"], m["mu"], m["sd"])
    state = alpha[-1]
    out = np.empty(len(x_test))
    for t, xt in enumerate(x_test):
        pred = state @ m["A"]
        dens = pred * stats.norm.pdf(xt, m["mu"], m["sd"])
        out[t] = np.log(dens.sum())
        state = dens / dens.sum()
    return out
