import numpy as np
import pandas as pd
import pytest

from p001 import data, models, validation as V


def rot_rows():
    return pd.DataFrame({
        "pid": [1, 2, 3, 4], "year": 1990, "age": [40, 60, 70, 50], "meno": [0, 1, 1, 1],
        "size": ["<=20", "20-50", ">50", "<=20"], "grade": [2, 3, 3, 2], "nodes": [0, 2, 5, 1],
        "pgr": [10, 0, 50, 3], "er": [5, 0, 80, 1], "hormon": [0, 1, 0, 0], "chemo": 0,
        "rtime": [1000, 500, 3000, 900], "recur": [0, 1, 0, 0],
        "dtime": [1000, 800, 3000, 700], "death": [0, 1, 0, 1]})


def test_rotterdam_harmonisation_rules():
    d = data.harmonise_rotterdam(rot_rows(), admin=2557)
    assert len(d) == 3                                  # node-negative patient removed
    assert d.loc[0, "time"] == 500 and d.loc[0, "event"] == 1   # recurrence: time of recurrence
    assert d.loc[1, "time"] == 2557 and d.loc[1, "event"] == 0  # censored at 7 years
    assert d.loc[2, "time"] == 700 and d.loc[2, "event"] == 1   # death without recurrence: event at death
    assert d.loc[1, "size_gt50"] == 1 and d.loc[0, "size_20_50"] == 1


def test_gbsg_size_bands_and_grade():
    g = pd.DataFrame({"pid": [1, 2, 3, 4], "age": 50, "meno": 1, "size": [20, 21, 50, 51], "grade": [1, 2, 3, 3],
                      "nodes": [1, 2, 3, 4], "pgr": 1, "er": 1, "hormon": 0, "rfstime": [100, 3000, 200, 300],
                      "status": [1, 1, 0, 1]})
    d = data.harmonise_gbsg(g, admin=2557)
    assert d.size_20_50.tolist() == [0, 1, 1, 0] and d.size_gt50.tolist() == [0, 0, 0, 1]
    assert d.grade3.tolist() == [0, 0, 1, 1]
    assert d.loc[1, "time"] == 2557 and d.loc[1, "event"] == 0


def test_design_transformations():
    d = data.harmonise_rotterdam(rot_rows(), admin=2557)
    X = data.design(d)
    assert X.loc[0, "log_nodes"] == pytest.approx(np.log(2))
    assert X.loc[0, "log_pgr"] == pytest.approx(np.log1p(0))
    assert X.loc[0, "age_c"] == pytest.approx(0.5) and X.loc[0, "age_c2"] == pytest.approx(0.25)


def simulate(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    lp = 0.8 * x[:, 0] - 0.5 * x[:, 1]
    t = rng.exponential(1000 * np.exp(-lp))
    c = rng.uniform(200, 3000, n)
    X = pd.DataFrame(x, columns=["a", "b"])
    return X, np.minimum(t, c), (t <= c).astype(int)


def test_cox_recovers_coefficients_and_calibration_slope_is_one():
    X, t, e = simulate()
    m = models.Cox().fit(X, t, e)
    assert m.m.params_["a"] == pytest.approx(0.8, abs=0.1) and m.m.params_["b"] == pytest.approx(-0.5, abs=0.1)
    X2, t2, e2 = simulate(seed=1)
    assert V.calibration_slope(m.lp(X2), t2, e2) == pytest.approx(1.0, abs=0.12)


def test_km_risk_without_censoring_is_empirical_proportion():
    t = np.array([1, 2, 3, 4, 5.0])
    assert V.km_risk(t, np.ones(5), 3.5) == pytest.approx(0.6)


def test_net_benefit_by_hand():
    risk = np.array([0.9, 0.8, 0.1, 0.1])
    t = np.array([1.0, 1, 1, 1])
    e = np.array([1, 0, 1, 0])
    nb = V.net_benefit_survival(risk, t, e, horizon=2, thresholds=[0.5])
    assert nb[0] == pytest.approx(0.5 * (0.5 - 0.5 * 1.0))


def test_measures_and_optimism_run_on_simulated_data():
    X, t, e = simulate(600)
    m = models.Cox().fit(X, t, e)
    grid = np.array([300.0, 600.0])
    s = m.survival(X, grid)
    out = V.measures(t, e, t, e, m.risk(X, 600), m.lp(X), s, grid, 600)
    assert 0.6 < out["harrell_c"] < 0.85 and 0.8 < out["oe_ratio"] < 1.2
    opt = V.optimism_corrected_c(lambda X_, t_, e_: models.Cox().fit(X_, t_, e_), X, t, e, n_boot=5, seed=0)
    assert opt["corrected"] == pytest.approx(opt["apparent"] - opt["optimism"]) and abs(opt["optimism"]) < 0.05
