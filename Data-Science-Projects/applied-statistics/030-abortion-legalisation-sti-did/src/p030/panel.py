"""Two-way fixed effects (within transformation), cluster-robust SEs, wild cluster bootstrap and Poisson fixed effects."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special


def twoway_demean(df: pd.DataFrame, cols: list, unit: str, time: str, tol: float = 1e-10, max_iter: int = 500) -> pd.DataFrame:
    """Alternating projections to remove unit and time means (works for unbalanced panels)."""
    X = df[cols].astype(float).copy()
    for _ in range(max_iter):
        old = X.copy()
        X = X - X.groupby(df[unit]).transform("mean")
        X = X - X.groupby(df[time]).transform("mean")
        if np.max(np.abs((X - old).to_numpy())) < tol:
            break
    return X


def ols_cluster(y, X, cluster, dof_fe=0):
    """OLS coefficients with CR1 cluster-robust covariance. dof_fe: number of absorbed fixed effects (for small-sample factor)."""
    y, X = np.asarray(y, float), np.asarray(X, float)
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    codes = pd.factorize(np.asarray(cluster))[0]
    G = codes.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, X * e[:, None])
    n, k = X.shape
    c = G / (G - 1) * (n - 1) / max(n - k - dof_fe, 1)
    V = c * XtX_inv @ (S.T @ S) @ XtX_inv
    return b, np.sqrt(np.diag(V)), e


def wild_cluster_p(y, X, cluster, j, n_boot, seed):
    """Wild cluster bootstrap-t (Rademacher, null imposed) p-value for H0: beta_j = 0 (Cameron, Gelbach and Miller 2008)."""
    rng = np.random.default_rng(seed)
    y, X = np.asarray(y, float), np.asarray(X, float)
    b, se, _ = ols_cluster(y, X, cluster)
    t_obs = b[j] / se[j]
    Xr = np.delete(X, j, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fit_r, e_r = Xr @ br, y - Xr @ br
    codes = pd.factorize(np.asarray(cluster))[0]
    G = codes.max() + 1
    ts = np.empty(n_boot)
    for r in range(n_boot):
        w = rng.choice([-1.0, 1.0], G)[codes]
        yb = fit_r + w * e_r
        bb, sb, _ = ols_cluster(yb, X, cluster)
        ts[r] = bb[j] / sb[j]
    return float(np.mean(np.abs(ts) >= abs(t_obs))), float(t_obs)


def poisson_fe(y, X, unit, offset):
    """Poisson regression with unit fixed effects by concentrated (conditional) likelihood; sandwich SEs clustered by unit."""
    y, X, off = np.asarray(y, float), np.asarray(X, float), np.asarray(offset, float)
    codes = pd.factorize(np.asarray(unit))[0]
    G = codes.max() + 1
    ysum = np.bincount(codes, y, G)
    keep = ysum[codes] > 0
    y, X, off, codes = y[keep], X[keep], off[keep], pd.factorize(codes[keep])[0]
    G = codes.max() + 1
    ysum = np.bincount(codes, y, G)

    def nll(b):
        eta = off + X @ b
        lse = np.full(G, -np.inf)
        np.logaddexp.at(lse, codes, eta)
        return -(np.sum(y * eta) - np.sum(ysum * lse))

    def grad(b):
        eta = off + X @ b
        lse = np.full(G, -np.inf)
        np.logaddexp.at(lse, codes, eta)
        p = np.exp(eta - lse[codes])
        return -(X.T @ (y - ysum[codes] * p))

    r = optimize.minimize(nll, np.zeros(X.shape[1]), jac=grad, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
    b = r.x
    eta = off + X @ b
    lse = np.full(G, -np.inf)
    np.logaddexp.at(lse, codes, eta)
    p = np.exp(eta - lse[codes])
    mu = ysum[codes] * p
    # Hessian of the concentrated likelihood: sum_i [X' diag(mu) X - (X'mu)(X'mu)'/ysum_i]
    H = (X * mu[:, None]).T @ X
    Xm = np.zeros((G, X.shape[1]))
    np.add.at(Xm, codes, X * mu[:, None])
    H -= (Xm / ysum[:, None]).T @ Xm
    sc = X * (y - mu)[:, None]
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, sc)
    Hi = np.linalg.inv(H)
    V = Hi @ (S.T @ S) @ Hi
    return b, np.sqrt(np.diag(V)), int(keep.sum())


def demean(df: pd.DataFrame, cols: list, keys: list, weights=None, tol: float = 1e-10, max_iter: int = 1000) -> pd.DataFrame:
    """Weighted alternating projections removing fixed effects for any number of grouping keys."""
    X = df[cols].astype(float).copy()
    w = pd.Series(1.0 if weights is None else np.asarray(weights, float), index=df.index)
    for _ in range(max_iter):
        old = X.copy()
        for k in keys:
            g = df[k]
            m = (X.mul(w, axis=0)).groupby(g).transform("sum").div(w.groupby(g).transform("sum"), axis=0)
            X = X - m
        if np.max(np.abs((X - old).to_numpy())) < tol:
            break
    return X


def wls_cluster(y, X, w, cluster, dof_fe=0):
    sw = np.sqrt(np.asarray(w, float))
    return ols_cluster(np.asarray(y, float) * sw, np.asarray(X, float) * sw[:, None], cluster, dof_fe)
