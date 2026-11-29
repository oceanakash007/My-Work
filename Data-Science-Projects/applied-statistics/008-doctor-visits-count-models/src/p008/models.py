"""Count models for physician visits and their comparison.

Each model is wrapped so that it exposes:
    fit(X, y)                 -> self
    logpmf(X, y)              -> per-observation log probability of the observed count
    mean(X)                   -> expected count
    pmf_matrix(X, kmax)       -> P(Y = k) for k = 0..kmax-1
    n_params                  -> number of estimated parameters
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special, stats
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP, ZeroInflatedPoisson
from statsmodels.discrete.truncated_model import HurdleCountModel


def _nb_logpmf(y, mu, alpha):
    n = 1 / alpha
    return special.gammaln(y + n) - special.gammaln(n) - special.gammaln(y + 1) + n * np.log(n / (n + mu)) + y * np.log(mu / (n + mu))


class Poisson:
    name = "Poisson"

    def fit(self, X, y):
        self.r = sm.GLM(y, X, family=sm.families.Poisson()).fit()
        self.n_params = len(self.r.params)
        return self

    def mean(self, X):
        return np.asarray(self.r.predict(X))

    def logpmf(self, X, y):
        return stats.poisson.logpmf(np.asarray(y), self.mean(X))

    def pmf_matrix(self, X, kmax):
        return stats.poisson.pmf(np.arange(kmax)[None, :], self.mean(X)[:, None])


class NegBin:
    name = "Negative binomial (NB2)"

    def fit(self, X, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.r = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=300)
        self.alpha = float(self.r.params["alpha"])
        self.beta = self.r.params.drop("alpha")
        self.n_params = len(self.r.params)
        return self

    def mean(self, X):
        return np.exp(np.asarray(X) @ self.beta.to_numpy())

    def logpmf(self, X, y):
        return _nb_logpmf(np.asarray(y, float), self.mean(X), self.alpha)

    def pmf_matrix(self, X, kmax):
        n = 1 / self.alpha
        mu = self.mean(X)
        return stats.nbinom.pmf(np.arange(kmax)[None, :], n, (n / (n + mu))[:, None])


class _ZI:
    """Zero-inflated models from statsmodels; inflation part uses the same covariates."""

    def fit(self, X, y):
        cls = ZeroInflatedPoisson if self.kind == "poisson" else ZeroInflatedNegativeBinomialP
        kw = {} if self.kind == "poisson" else {"p": 2}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = cls(y, X, exog_infl=X, inflation="logit", **kw)
            self.r = m.fit(disp=0, maxiter=500, method="bfgs")
        self.m = m
        self.n_params = len(self.r.params)
        return self

    def mean(self, X):
        return np.asarray(self.r.predict(X, exog_infl=X, which="mean"))

    def pmf_matrix(self, X, kmax):
        return np.asarray(self.r.predict(X, exog_infl=X, which="prob", y_values=np.arange(kmax)))

    def logpmf(self, X, y):
        y = np.asarray(y).astype(int)
        P = self.pmf_matrix(X, int(y.max()) + 1)
        return np.log(np.clip(P[np.arange(len(y)), y], 1e-300, None))


class ZIP(_ZI):
    name, kind = "Zero-inflated Poisson", "poisson"


class ZINB(_ZI):
    name, kind = "Zero-inflated NB2", "negbin"


class HurdleNB:
    """Logit-type binary hurdle (Poisson zero model) and zero-truncated NB2 for positive counts."""
    name = "Hurdle NB2"

    def fit(self, X, y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.r = HurdleCountModel(y, X, dist="negbin", zerodist="poisson", p=2).fit(disp=0, maxiter=500, method="bfgs")
        self.n_params = len(self.r.params)
        return self

    def mean(self, X):
        return np.asarray(self.r.predict(X, which="mean"))

    def pmf_matrix(self, X, kmax):
        return np.asarray(self.r.predict(X, which="prob", y_values=np.arange(kmax)))

    def logpmf(self, X, y):
        y = np.asarray(y).astype(int)
        P = self.pmf_matrix(X, int(y.max()) + 1)
        return np.log(np.clip(P[np.arange(len(y)), y], 1e-300, None))


class LatentClassNB:
    """Two-component finite mixture of NB2 regressions (Deb and Trivedi style), by direct maximum likelihood."""
    name = "Latent class NB2 (2 classes)"

    def fit(self, X, y, seed: int = 0):
        Xv, yv = np.asarray(X, float), np.asarray(y, float)
        k = Xv.shape[1]
        nb = NegBin().fit(X, y)
        b0 = nb.beta.to_numpy()
        lg = special.gammaln(yv + 1)

        def nll(th):
            b1, b2 = th[:k], th[k:2 * k]
            a1, a2 = np.exp(th[2 * k]), np.exp(th[2 * k + 1])
            pi = special.expit(th[-1])
            l1 = _nb_logpmf(yv, np.exp(Xv @ b1), a1)
            l2 = _nb_logpmf(yv, np.exp(Xv @ b2), a2)
            return -np.sum(np.logaddexp(np.log(pi) + l1, np.log1p(-pi) + l2))

        best = None
        rng = np.random.default_rng(seed)
        for shift in (-0.7, -0.4):                         # a low-use and a high-use class as starting points
            start = np.concatenate([b0 + np.r_[shift, np.zeros(k - 1)], b0 - np.r_[shift, np.zeros(k - 1)],
                                    [np.log(nb.alpha) - 0.3, np.log(nb.alpha) + 0.3, 0.0]])
            start = start + rng.normal(0, 0.01, len(start))
            res = optimize.minimize(nll, start, method="L-BFGS-B", options={"maxiter": 3000})
            if best is None or res.fun < best.fun:
                best = res
        th = best.x
        self.b = [th[:k], th[k:2 * k]]
        self.a = [np.exp(th[2 * k]), np.exp(th[2 * k + 1])]
        self.pi = float(special.expit(th[-1]))
        self.n_params = len(th)
        self.loglik = -best.fun
        # label class 1 as the low-use class
        if np.mean(np.exp(Xv @ self.b[0])) > np.mean(np.exp(Xv @ self.b[1])):
            self.b, self.a, self.pi = self.b[::-1], self.a[::-1], 1 - self.pi
        return self

    def class_means(self, X):
        Xv = np.asarray(X, float)
        return np.exp(Xv @ self.b[0]), np.exp(Xv @ self.b[1])

    def mean(self, X):
        m1, m2 = self.class_means(X)
        return self.pi * m1 + (1 - self.pi) * m2

    def logpmf(self, X, y):
        m1, m2 = self.class_means(X)
        yv = np.asarray(y, float)
        return np.logaddexp(np.log(self.pi) + _nb_logpmf(yv, m1, self.a[0]), np.log1p(-self.pi) + _nb_logpmf(yv, m2, self.a[1]))

    def pmf_matrix(self, X, kmax):
        m1, m2 = self.class_means(X)
        ks = np.arange(kmax)[None, :]
        p1 = stats.nbinom.pmf(ks, 1 / self.a[0], (1 / self.a[0] / (1 / self.a[0] + m1))[:, None])
        p2 = stats.nbinom.pmf(ks, 1 / self.a[1], (1 / self.a[1] / (1 / self.a[1] + m2))[:, None])
        return self.pi * p1 + (1 - self.pi) * p2


ALL = [Poisson, NegBin, ZIP, ZINB, HurdleNB, LatentClassNB]


def vuong(l1: np.ndarray, l2: np.ndarray, k1: int, k2: int) -> dict:
    """Vuong non-nested test with Schwarz correction; positive statistic favours model 1."""
    m = l1 - l2
    n = len(m)
    stat = (m.sum() - (k1 - k2) * np.log(n) / 2) / (np.sqrt(n) * m.std(ddof=1))
    return {"statistic": float(stat), "p_value": float(2 * stats.norm.sf(abs(stat)))}
