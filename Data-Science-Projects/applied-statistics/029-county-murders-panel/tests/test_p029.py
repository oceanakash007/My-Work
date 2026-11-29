import numpy as np
import pandas as pd
import pytest

from p029 import panel as Pn


def sim(n_units=200, T=10, beta=0.5, seed=0):
    rng = np.random.default_rng(seed)
    u = np.repeat(np.arange(n_units), T)
    t = np.tile(np.arange(T), n_units)
    a = rng.normal(0, 2, n_units)[u]
    g = rng.normal(0, 1, T)[t]
    x = 0.8 * a + rng.normal(size=len(u))   # correlated with the unit effect
    y = a + g + beta * x + rng.normal(size=len(u))
    return pd.DataFrame({"u": u, "t": t, "x": x, "y": y})


def test_twoway_fe_recovers_beta():
    d = sim()
    D = Pn.twoway_demean(d, ["y", "x"], "u", "t")
    b, se, _ = Pn.ols_cluster(D.y, D[["x"]], d.u)
    assert b[0] == pytest.approx(0.5, abs=0.05)
    pooled = np.polyfit(d.x, d.y, 1)[0]
    assert pooled > 1.0


def test_wild_bootstrap_null():
    d = sim(beta=0.0, seed=3)
    D = Pn.twoway_demean(d, ["y", "x"], "u", "t")
    p, t = Pn.wild_cluster_p(D.y.to_numpy(), D[["x"]].to_numpy(), d.u, 0, 199, 0)
    assert p > 0.01


def test_poisson_fe():
    rng = np.random.default_rng(1)
    n, T = 300, 8
    u = np.repeat(np.arange(n), T)
    a = rng.normal(0, 1, n)[u]
    x = 0.5 * a + rng.normal(size=n * T)
    pop = rng.uniform(1e4, 1e5, n * T)
    y = rng.poisson(np.exp(-8 + a + 0.3 * x) * pop)
    b, se, n_used = Pn.poisson_fe(y, x[:, None], u, np.log(pop))
    assert b[0] == pytest.approx(0.3, abs=0.05) and se[0] > 0
