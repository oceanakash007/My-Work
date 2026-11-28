"""Weighted estimators of an average treatment effect with survey weights, balance diagnostics and Oster sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize


def wmean(x, w):
    return float(np.sum(w * x) / np.sum(w))


def wvar(x, w):
    m = wmean(x, w)
    return float(np.sum(w * (x - m) ** 2) / np.sum(w))


def smd(x, t, w):
    """Weighted standardised mean difference (pooled SD from unweighted-by-adjustment variances)."""
    x1, x0, w1, w0 = x[t == 1], x[t == 0], w[t == 1], w[t == 0]
    sd = np.sqrt((wvar(x1, w1) + wvar(x0, w0)) / 2)
    return (wmean(x1, w1) - wmean(x0, w0)) / sd if sd > 0 else 0.0


def design(df, covs):
    return sm.add_constant(df[covs].to_numpy(float), has_constant="add")


def propensity(df, covs, t, w, clip):
    X = design(df, covs)
    m = sm.GLM(df[t], X, family=sm.families.Binomial(), freq_weights=w / w.mean()).fit()
    return np.clip(m.predict(X), clip, 1 - clip)


def ate_unadjusted(y, t, w):
    return wmean(y[t == 1], w[t == 1]) - wmean(y[t == 0], w[t == 0])


def ate_regression(df, y, t, covs, w):
    """Coefficient on treatment from weighted least squares with additive covariates."""
    X = sm.add_constant(df[[t, *covs]].to_numpy(float), has_constant="add")
    return float(sm.WLS(df[y].to_numpy(float), X, weights=w).fit().params[1])


def ate_ipw(y, t, ps, w):
    """Hajek inverse-probability-weighted ATE."""
    w1, w0 = w * t / ps, w * (1 - t) / (1 - ps)
    return float(np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0))


def ate_aipw(df, y, t, covs, ps, w):
    """Augmented IPW with arm-specific weighted linear outcome models."""
    X = design(df, covs)
    yv, tv = df[y].to_numpy(float), df[t].to_numpy(float)
    mu = {}
    for arm in (0, 1):
        s = tv == arm
        mu[arm] = sm.WLS(yv[s], X[s], weights=w[s]).fit().predict(X)
    phi = mu[1] - mu[0] + tv * (yv - mu[1]) / ps - (1 - tv) * (yv - mu[0]) / (1 - ps)
    return wmean(phi, w)


def entropy_balance(X0: np.ndarray, target: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Weights for control rows (starting from base weights) whose weighted covariate means equal `target`
    and that are closest to the base weights in Kullback-Leibler divergence (Hainmueller 2012)."""
    Z = X0 - target
    q = base / base.sum()

    def dual(lam):
        e = q * np.exp(Z @ lam)
        return np.log(e.sum()), (Z * e[:, None]).sum(0) / e.sum()

    res = optimize.minimize(lambda l: dual(l)[0], np.zeros(Z.shape[1]), jac=lambda l: dual(l)[1], method="BFGS",
                            options={"gtol": 1e-10, "maxiter": 1000})
    wts = q * np.exp(Z @ res.x)
    return wts / wts.sum()


def ate_entropy(df, y, t, covs, w):
    """ATE-like target: reweight each arm to the weighted covariate means of the whole sample."""
    X = df[covs].to_numpy(float)
    target = (w[:, None] * X).sum(0) / w.sum()
    tv = df[t].to_numpy()
    yv = df[y].to_numpy(float)
    est = []
    for arm in (1, 0):
        s = tv == arm
        ww = entropy_balance(X[s], target, w[s])
        est.append(np.sum(ww * yv[s]))
    return float(est[0] - est[1])


def oster(df, y, t, covs, w, rmax_mult=1.3) -> dict:
    """Oster (2019) bias-adjusted treatment effect (delta = 1) and the delta that would make the effect zero.

    Uses the approximation beta* = beta_tilde - delta (beta_dot - beta_tilde) (Rmax - R_tilde) / (R_tilde - R_dot).
    """
    yv = df[y].to_numpy(float)
    Xs = sm.add_constant(df[[t]].to_numpy(float), has_constant="add")
    Xl = sm.add_constant(df[[t, *covs]].to_numpy(float), has_constant="add")
    ms, ml = sm.WLS(yv, Xs, weights=w).fit(), sm.WLS(yv, Xl, weights=w).fit()
    b_dot, r_dot = ms.params[1], ms.rsquared
    b_til, r_til = ml.params[1], ml.rsquared
    rmax = min(1.0, rmax_mult * r_til)
    shift = (b_dot - b_til) * (rmax - r_til) / (r_til - r_dot)
    return {"beta_short": float(b_dot), "r_short": float(r_dot), "beta_long": float(b_til), "r_long": float(r_til),
            "rmax": float(rmax), "beta_star": float(b_til - shift), "delta_zero": float(b_til / shift) if shift != 0 else np.inf}


def bootstrap_rows(df, fn, n_boot, seed):
    rng = np.random.default_rng(seed)
    n = len(df)
    out = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        out.append(fn(df.iloc[idx].reset_index(drop=True)))
    return np.asarray(out)
