"""Marginal (GEE) and subject-specific (random-intercept logistic) models for binary longitudinal data.

The random-intercept model
    logit P(y_ij = 1 | b_i) = x_ij' beta + b_i,   b_i ~ N(0, sigma^2)
is fitted by maximising the marginal likelihood, integrating b_i out with
Gauss-Hermite quadrature. Children with any observed occasion contribute;
the likelihood is valid when missingness is at random (MAR) given observed data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special


def design(d: pd.DataFrame) -> pd.DataFrame:
    """Age centred at 12 years (per 2 years, the survey interval), quadratic, and sex interactions."""
    a = (d["age"] - 12) / 2
    female = (d["gender"] == "F").astype(float)
    return pd.DataFrame({"const": 1.0, "female": female, "age": a, "age2": a ** 2,
                         "female_age": female * a, "female_age2": female * a ** 2}, index=d.index)


def gee(d: pd.DataFrame, structure: str):
    X = design(d)
    cov = {"independence": sm.cov_struct.Independence(), "exchangeable": sm.cov_struct.Exchangeable(),
           "ar1": sm.cov_struct.Autoregressive(grid=True)}[structure]
    kw = {"time": d["occasion"].to_numpy() - 1} if structure == "ar1" else {}
    m = sm.GEE(d["y"].to_numpy(), X, groups=d["id"].to_numpy(), family=sm.families.Binomial(), cov_struct=cov, **kw)
    return m.fit(maxiter=100)


class RandomInterceptLogit:
    def __init__(self, nodes: int = 30):
        x, w = np.polynomial.hermite.hermgauss(nodes)
        self.z = np.sqrt(2) * x            # nodes for a standard normal
        self.w = w / np.sqrt(np.pi)

    def _negloglik(self, theta, X, y, gidx, n_groups):
        beta, log_sigma = theta[:-1], theta[-1]
        sigma = np.exp(log_sigma)
        eta = (X @ beta)[:, None] + sigma * self.z[None, :]           # (obs, nodes)
        ll_obs = y[:, None] * eta - np.logaddexp(0, eta)              # Bernoulli log-likelihood
        ll_grp = np.zeros((n_groups, len(self.z)))
        np.add.at(ll_grp, gidx, ll_obs)
        return -np.sum(special.logsumexp(ll_grp, axis=1, b=self.w[None, :]))

    def fit(self, d: pd.DataFrame):
        X = design(d)
        self.names = list(X.columns)
        Xv, y = X.to_numpy(), d["y"].to_numpy(float)
        gidx = pd.factorize(d["id"])[0]
        G = gidx.max() + 1
        start = np.append(sm.GLM(y, Xv, family=sm.families.Binomial()).fit().params, 0.0)
        res = optimize.minimize(self._negloglik, start, args=(Xv, y, gidx, G), method="BFGS",
                                options={"gtol": 1e-6, "maxiter": 1000})
        if not res.success and res.status != 2:          # status 2: precision loss at optimum is acceptable
            raise RuntimeError(f"GLMM optimisation failed: {res.message}")
        self.theta = res.x
        self.loglik = -res.fun
        H = numerical_hessian(lambda t: self._negloglik(t, Xv, y, gidx, G), res.x)
        self.cov = np.linalg.inv(H)
        self.beta = pd.Series(res.x[:-1], index=self.names)
        self.se = pd.Series(np.sqrt(np.diag(self.cov))[:-1], index=self.names)
        self.sigma = float(np.exp(res.x[-1]))
        self.sigma_se = float(self.sigma * np.sqrt(self.cov[-1, -1]))      # delta method
        return self

    def marginal_prob(self, X: pd.DataFrame) -> np.ndarray:
        """Population-averaged probability: integrate the conditional probability over b."""
        eta = (X[self.names].to_numpy() @ self.beta.to_numpy())[:, None] + self.sigma * self.z[None, :]
        return (special.expit(eta) * self.w[None, :]).sum(axis=1)


def numerical_hessian(f, x, h: float = 1e-4) -> np.ndarray:
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e_i, e_j = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H


def attenuation_factor(sigma: float) -> float:
    """Approximate ratio of marginal to conditional logit coefficients (Zeger, Liang and Albert 1988)."""
    c = 16 * np.sqrt(3) / (15 * np.pi)
    return float(1 / np.sqrt(1 + c ** 2 * sigma ** 2))
