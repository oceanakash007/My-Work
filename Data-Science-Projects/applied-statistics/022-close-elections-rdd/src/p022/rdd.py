"""Local polynomial (fuzzy) regression discontinuity with a discrete running variable."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def kernel_weights(x, h, kind="triangular"):
    u = np.abs(x) / h
    if kind == "triangular":
        return np.clip(1 - u, 0, None)
    return (u <= 1).astype(float)


def _design(x, above, order):
    cols = {"const": np.ones_like(x), "above": above}
    for p in range(1, order + 1):
        cols[f"x{p}"] = x ** p
        cols[f"x{p}_above"] = above * x ** p
    return pd.DataFrame(cols)


def sharp(y, x, h, order=1, cluster=None, kind="triangular", extra=None):
    """Jump in E[y | x] at x = 0 from a weighted local polynomial with separate slopes on each side.

    `x` must already be centred at the cutoff; observations with x >= 0 are 'above'.
    Standard errors are clustered on `cluster` (e.g. values of a discrete running variable) or HC1.
    """
    w = kernel_weights(x, h, kind)
    keep = w > 0
    x, y, w = x[keep], y[keep], w[keep]
    above = (x >= 0).astype(float)
    X = _design(x, above, order)
    if extra is not None:
        X = pd.concat([X.reset_index(drop=True), extra[keep].reset_index(drop=True)], axis=1)
    m = sm.WLS(np.asarray(y, float), X, weights=w)
    if cluster is not None:
        r = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(np.asarray(cluster)[keep])[0]})
    else:
        r = m.fit(cov_type="HC1")
    return {"estimate": float(r.params["above"]), "se": float(r.bse["above"]), "n": int(keep.sum()), "fit": r}


def fuzzy(y, d, x, h, order=1, cluster=None, kind="triangular", extra=None):
    """Wald ratio of the outcome jump to the treatment jump, with a delta-method SE from a stacked regression."""
    w = kernel_weights(x, h, kind)
    keep = w > 0
    xk, yk, dk, wk = x[keep], y[keep], d[keep], w[keep]
    above = (xk >= 0).astype(float)
    X = _design(xk, above, order)
    if extra is not None:
        X = pd.concat([X.reset_index(drop=True), extra[keep].reset_index(drop=True)], axis=1)
    n, k = X.shape
    # stack outcome and treatment equations so the covariance of the two jumps is estimated jointly
    Z = np.zeros((2 * n, 2 * k))
    Z[:n, :k] = X.to_numpy()
    Z[n:, k:] = X.to_numpy()
    Y = np.r_[yk, dk].astype(float)
    W = np.r_[wk, wk]
    groups = np.r_[np.arange(n), np.arange(n)]  # pairs each person's two equations
    if cluster is not None:
        g = pd.factorize(np.asarray(cluster)[keep])[0]
        groups = np.r_[g, g]
    r = sm.WLS(Y, Z, weights=W).fit(cov_type="cluster", cov_kwds={"groups": groups})
    j_y, j_d = list(X.columns).index("above"), k + list(X.columns).index("above")
    a, b = r.params[j_y], r.params[j_d]
    V = r.cov_params()
    grad = np.array([1 / b, -a / b ** 2])
    sub = np.array([[V[j_y, j_y], V[j_y, j_d]], [V[j_d, j_y], V[j_d, j_d]]])
    se = float(np.sqrt(grad @ sub @ grad))
    return {"estimate": float(a / b), "se": se, "reduced_form": float(a), "first_stage": float(b), "n": int(n)}


def kink(y, x, h, cluster=None, kind="triangular"):
    """Change in the slope of E[y | x] at x = 0 under continuity (regression kink design)."""
    w = kernel_weights(x, h, kind)
    keep = w > 0
    xk = x[keep]
    X = pd.DataFrame({"const": 1.0, "x": xk, "x_above": xk * (xk >= 0)})
    m = sm.WLS(np.asarray(y, float)[keep], X, weights=w[keep])
    r = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(np.asarray(cluster)[keep])[0]}) if cluster is not None else m.fit(cov_type="HC1")
    return {"estimate": float(r.params["x_above"]), "se": float(r.bse["x_above"]), "n": int(keep.sum())}
