import numpy as np
import pandas as pd
import pytest

from p002 import analysis as A, data

CFG = {"data": {"lab_window_days": 730},
       "cohort": {"cvd_events": ["MI", "ang/isc", "stroke", "heart failure", "afib", "cardiac arrest"]}}


def toy():
    subjects = pd.DataFrame({
        "id": [1, 2, 3, 4], "age": [50, 51, 60, 61], "male": [1, 1, 0, 0], "weight": 80, "height": 170,
        "bmi": [35.0, 27.0, np.nan, 90.0], "case.id": [1, 1, 3, 3], "futime": [1000, 2000, 1500, 300],
        "status": [1, 0, 0, 1]})
    labs = pd.DataFrame({"id": [1, 1, 2, 3], "days": [-100, -800, -10, 5], "test": ["hdl", "hdl", "hdl", "hdl"],
                         "value": [40.0, 99.0, 55.0, 60.0]})
    events = pd.DataFrame({"id": [1, 2, 2, 3], "days": [-50, 0, 100, -5], "event": ["diabetes", "MI", "htn", "stroke"]})
    return subjects, labs, events


def test_cohort_rules():
    c = data.build_cohort(*toy(), CFG).set_index("id")
    assert c.loc[1, "nafld"] == 1 and c.loc[2, "nafld"] == 0 and c.loc[3, "nafld"] == 1
    assert c.loc[1, "diabetes"] == 1 and c.loc[2, "cvd"] == 1          # MI on index day counts as baseline CVD
    assert c.loc[2, "htn"] == 0                                         # diagnosis after index ignored
    assert c.loc[3, "cvd"] == 1                                         # stroke mapped to CVD
    assert c.loc[1, "hdl"] == 40 and np.isnan(c.loc[3, "hdl"])          # latest in window; post-index ignored
    assert np.isnan(c.loc[4, "bmi"])                                    # implausible BMI set missing
    assert c.loc[2, "n_comorbid"] == 1


def test_quality_check_detects_duplicated_cholesterol():
    labs = pd.DataFrame({"id": [1, 1, 2, 2, 3], "days": [0, 0, 5, 5, 0], "test": ["hdl", "chol", "hdl", "chol", "sbp"],
                         "value": [40.0, 40.0, 50.0, 51.0, 0.0]})
    q = data.quality_checks(labs)
    assert q["chol_equals_hdl_share"] == 0.5 and q["sbp_implausible"] == 1


def test_rubin_rules():
    est, lo, hi = A.rubin(np.array([1.0, 1.0, 1.0]), np.array([0.04, 0.04, 0.04]))
    assert est == 1 and hi - lo == pytest.approx(2 * 1.96 * 0.2, rel=0.01)
    est2, lo2, hi2 = A.rubin(np.array([0.8, 1.0, 1.2]), np.array([0.04, 0.04, 0.04]))
    assert (hi2 - lo2) > (hi - lo)                                      # between-imputation variance widens CI


def test_prediction_imputation_does_not_use_outcomes():
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({"age": rng.normal(50, 10, n), "male": rng.integers(0, 2, n), "bmi": rng.normal(30, 5, n),
                      "hdl": rng.normal(50, 10, n), "nafld": rng.integers(0, 2, n), "diabetes": 0, "htn": 0,
                      "dyslipidemia": 0, "cvd": 0, "time": rng.uniform(10, 1000, n), "event": rng.integers(0, 2, n)})
    test = d.iloc[:20].copy()
    test.loc[:, "bmi"] = np.nan
    a, = A.impute(d, [test.assign(time=1.0, event=0)], 0, use_outcome=False)[1:]
    b, = A.impute(d, [test.assign(time=999.0, event=1)], 0, use_outcome=False)[1:]
    np.testing.assert_allclose(a["bmi"], b["bmi"])                      # changing outcomes changes nothing


def test_cox_model_on_simulated_data():
    rng = np.random.default_rng(1)
    n = 2000
    d = pd.DataFrame({"age": rng.normal(55, 10, n), "male": rng.integers(0, 2, n)})
    lp = 0.07 * (d.age - 55) + 0.4 * d.male
    t = rng.exponential(3000 * np.exp(-lp))
    cens = rng.uniform(500, 4000, n)
    d["time"], d["event"] = np.minimum(t, cens), (t <= cens).astype(int)
    m = A.CoxModel("M0").fit(d)
    out = A.measures(d, d, m.risk(d, 1500), m.lp(d), 1500)
    assert 0.6 < out["uno_c"] < 0.8 and 0.85 < out["oe_ratio"] < 1.15 and 0.85 < out["cal_slope"] < 1.15


def test_matched_hazard_ratio_recovers_known_effect():
    rng = np.random.default_rng(3)
    rows = []
    for s in range(600):
        base = rng.normal(0, 0.8)                     # matched-set frailty, removed by stratification
        for j in range(4):
            nafld = int(j == 0)
            bmi = rng.normal(30 + 4 * nafld, 4)
            t = rng.exponential(2000 * np.exp(-(base + np.log(1.5) * nafld)))
            c = rng.uniform(300, 4000)
            rows.append({"matched_set": s, "nafld": nafld, "age": 50, "male": 0, "bmi": bmi,
                         "hdl": rng.normal(50, 10), **{k: int(rng.random() < 0.3) for k in
                                                     ("diabetes", "htn", "dyslipidemia", "cvd")},
                         "time": min(t, c), "event": int(t <= c)})
    hr = A.matched_hazard_ratios(pd.DataFrame(rows), m=2, seed=0)
    assert 1.2 < hr.loc[0, "Hazard ratio"] < 1.9 and hr.loc[0, "Lower 95%"] < 1.5 < hr.loc[0, "Upper 95%"]
