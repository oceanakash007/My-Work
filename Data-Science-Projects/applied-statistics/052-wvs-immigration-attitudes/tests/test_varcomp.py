import numpy as np

from p052 import varcomp as V


def test_one_way_recovers_icc():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(200), 100)
    y = rng.normal(0, 0.5, 200)[g] + rng.normal(0, 1, len(g))
    r = V.one_way(y, g)
    assert abs(r["icc"] - 0.2) < 0.03


def test_nested_recovers_components():
    rng = np.random.default_rng(1)
    c = np.repeat(np.arange(80), 3 * 500)
    cw = np.repeat(np.arange(240), 500)
    u, v = rng.normal(0, 0.6, 80), rng.normal(0, 0.3, 240)
    y = u[c] + v[cw] + rng.normal(0, 1, len(c))
    r = V.nested(y, c, cw)
    # compare with the realised variances of the simulated effects
    assert abs(r["country"] - u.var(ddof=1)) < 0.03
    assert abs(r["wave_in_country"] - v.var(ddof=1)) < 0.03 and abs(r["individual"] - 1) < 0.02


def test_dl_homogeneous_and_heterogeneous():
    est = np.array([1.0, 1.0, 1.0]); se = np.array([0.1, 0.1, 0.1])
    r = V.dersimonian_laird(est, se)
    assert r["tau"] == 0 and np.isclose(r["mu"], 1.0)
    r2 = V.dersimonian_laird(np.array([0.0, 2.0, -2.0, 4.0]), np.full(4, 0.1))
    assert r2["tau"] > 1 and r2["i2"] > 0.9
