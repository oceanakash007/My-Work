"""Count models for pharmacy visits with commune clustering.

* pooled Poisson and negative binomial (NB2) GLMs, model-based vs cluster-robust SEs
* commune fixed-effects Poisson (commune dummies; consistent for the FE Poisson model)
* correlated random effects (Mundlak): commune means of covariates added, separating
  within-commune from between-commune associations
* Poisson random-intercept model fitted by Gauss-Hermite quadrature, for the commune variance
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, special, stats

COVS = ["insurance", "illness", "injury", "illdays10", "actdays10", "lnhhexp", "age10", "age10_sq", "female",
        "married", "educ"]
LABELS = {"insurance": "Health insurance", "illness": "Illnesses in past year (per 1)", "injury": "Injured",
          "illdays10": "Illness days (per 10)", "actdays10": "Limited-activity days (per 10)",
          "lnhhexp": "Log household expenditure", "age10": "Age (per 10 years from 40)", "age10_sq": "Age squared",
          "female": "Female", "married": "Married", "educ": "Education level (per 1)"}
MUNDLAK = ["insurance", "lnhhexp", "illness", "educ"]


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Back-transform age (stored as log years) and scale covariates."""
    age = np.exp(raw["age"])
    d = pd.DataFrame({
        "y": raw["pharvis"].astype(int), "commune": raw["commune"].astype(int),
        "insurance": raw["insurance"].astype(float), "illness": raw["illness"].astype(float),
        "injury": raw["injury"].astype(float), "illdays10": raw["illdays"] / 10, "actdays10": raw["actdays"] / 10,
        "lnhhexp": raw["lnhhexp"], "age_years": age, "age10": (age - 40) / 10, "age10_sq": ((age - 40) / 10) ** 2,
        "female": (raw["sex"] == "female").astype(float), "married": raw["married"].astype(float),
        "educ": raw["educ"].astype(float)})
    if d.isna().any().any() or (d["y"] < 0).any():
        raise ValueError("Unexpected missing or negative values")
    return d


def X(d: pd.DataFrame, extra: list[str] | None = None) -> pd.DataFrame:
    return sm.add_constant(d[COVS + (extra or [])], has_constant="add")


def poisson(d, cluster: bool):
    m = sm.GLM(d["y"], X(d), family=sm.families.Poisson())
    return m.fit(cov_type="cluster", cov_kwds={"groups": d["commune"]}) if cluster else m.fit()


def negbin(d, cluster: bool = True):
    """NB2 by maximum likelihood (alpha estimated), cluster-robust SEs by commune."""
    m = sm.NegativeBinomial(d["y"], X(d), loglike_method="nb2")
    kw = {"cov_type": "cluster", "cov_kwds": {"groups": d["commune"]}} if cluster else {}
    return m.fit(disp=0, maxiter=200, **kw)


def fixed_effects_poisson(d):
    dummies = pd.get_dummies(d["commune"], prefix="c", drop_first=True, dtype=float)
    Z = pd.concat([X(d), dummies], axis=1)
    return sm.GLM(d["y"], Z, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": d["commune"]})


def mundlak(d):
    """Pooled Poisson with commune means: within effect = coefficient on x, between = x + mean coefficient."""
    means = d.groupby("commune")[MUNDLAK].transform("mean").add_suffix("_cmean")
    dd = pd.concat([d, means], axis=1)
    Z = X(dd, list(means.columns))
    return sm.GLM(dd["y"], Z, family=sm.families.Poisson()).fit(cov_type="cluster", cov_kwds={"groups": dd["commune"]})


def overdispersion_test(d, fit) -> dict:
    """Cameron-Trivedi auxiliary regression for NB2-type overdispersion: ((y-mu)^2 - y)/mu = alpha*mu + e."""
    mu = fit.mu if hasattr(fit, "mu") else fit.fittedvalues
    lhs = ((d["y"] - mu) ** 2 - d["y"]) / mu
    aux = sm.OLS(lhs, mu).fit(cov_type="cluster", cov_kwds={"groups": d["commune"]})
    return {"alpha": float(aux.params.iloc[0]), "t": float(aux.tvalues.iloc[0]), "p": float(aux.pvalues.iloc[0])}


class PoissonRandomIntercept:
    """log E[y | b] = x'beta + b_commune, b ~ N(0, s^2), by Gauss-Hermite quadrature."""

    def __init__(self, nodes: int = 30):
        x, w = np.polynomial.hermite.hermgauss(nodes)
        self.z, self.w = np.sqrt(2) * x, w / np.sqrt(np.pi)

    def _nll(self, theta, Xv, y, g, G, lgy):
        beta, s = theta[:-1], np.exp(theta[-1])
        eta = (Xv @ beta)[:, None] + s * self.z[None, :]
        ll = y[:, None] * eta - np.exp(eta) - lgy[:, None]
        tot = np.zeros((G, len(self.z)))
        np.add.at(tot, g, ll)
        return -np.sum(special.logsumexp(tot, axis=1, b=self.w[None, :]))

    def fit(self, d):
        Xd = X(d)
        self.names = list(Xd.columns)
        Xv, y = Xd.to_numpy(), d["y"].to_numpy(float)
        g = pd.factorize(d["commune"])[0]
        G = g.max() + 1
        lgy = special.gammaln(y + 1)
        start = np.append(sm.GLM(y, Xv, family=sm.families.Poisson()).fit().params, np.log(0.5))
        res = optimize.minimize(self._nll, start, args=(Xv, y, g, G, lgy), method="BFGS", options={"gtol": 1e-6, "maxiter": 2000})
        if not res.success and res.status != 2:
            raise RuntimeError(res.message)
        self.beta = pd.Series(res.x[:-1], index=self.names)
        self.sigma = float(np.exp(res.x[-1]))
        self.loglik = -res.fun
        return self


def expected_count_frequencies(mu: np.ndarray, kmax: int, alpha: float | None = None) -> np.ndarray:
    """Expected number of observations with count 0..kmax-1 and >= kmax under Poisson or NB2(alpha)."""
    ks = np.arange(kmax)
    if alpha is None:
        p = stats.poisson.pmf(ks[None, :], mu[:, None])
    else:
        n = 1 / alpha
        p = stats.nbinom.pmf(ks[None, :], n, n / (n + mu[:, None]))
    exp = p.sum(axis=0)
    return np.append(exp, len(mu) - exp.sum())
