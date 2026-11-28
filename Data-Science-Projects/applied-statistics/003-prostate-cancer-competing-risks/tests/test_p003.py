import numpy as np
import pandas as pd
import pytest
from lifelines import AalenJohansenFitter, CoxPHFitter

from p003 import competing as C


def sim(n=1500, seed=0, competing=True):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    t1 = rng.exponential(60 / np.exp(0.7 * x))
    t2 = rng.exponential(40, n) if competing else np.full(n, np.inf)
    c = rng.uniform(10, 120, n)
    t = np.minimum.reduce([t1, t2, c])
    status = np.where(t == t1, 1, np.where(t == t2, 2, 0))
    return pd.DataFrame({"time": np.ceil(t), "status": status, "x": x})


def test_aalen_johansen_matches_lifelines():
    d = sim()
    d["time"] = d["time"] - np.random.default_rng(5).uniform(0, 0.5, len(d))   # untie: lifelines jitters ties
    ajf = AalenJohansenFitter(calculate_variance=False).fit(d.time, d.status, event_of_interest=1)
    ref = ajf.cumulative_density_.iloc[:, 0]
    for t in (10, 30, 60, 100):
        assert C.aalen_johansen(d.time, d.status, 1, [t])[0] == pytest.approx(ref[ref.index <= t].iloc[-1], abs=1e-9)


def test_naive_km_overstates_with_competing_risks_and_agrees_without():
    d = sim()
    assert C.naive_km_risk(d.time, d.status, 1, [100])[0] > C.aalen_johansen(d.time, d.status, 1, [100])[0] + 0.05
    d0 = sim(competing=False)
    assert C.naive_km_risk(d0.time, d0.status, 1, [100])[0] == pytest.approx(
        C.aalen_johansen(d0.time, d0.status, 1, [100])[0], abs=1e-9)


def test_cifs_and_survival_sum_to_one():
    d = sim()
    t = [80]
    s_all = 1 - C.naive_km_risk(d.time, (d.status > 0).astype(int), 1, t)[0]
    assert C.aalen_johansen(d.time, d.status, 1, t)[0] + C.aalen_johansen(d.time, d.status, 2, t)[0] + s_all == pytest.approx(1)


def test_fine_gray_without_competing_events_equals_cox():
    d = sim(800, competing=False)
    fg = C.fine_gray(d, 1, ["x"])
    cox = CoxPHFitter().fit(d.assign(event=(d.status == 1).astype(int))[["time", "event", "x"]], "time", "event")
    assert fg.params_["x"] == pytest.approx(cox.params_["x"], abs=0.01)    # Breslow vs Efron ties only
    km = C.naive_km_risk(d.time[d.x == 0], d.status[d.x == 0], 1, [60])[0]
    assert C.fine_gray_cif(fg, pd.DataFrame({"x": [0]}), [60])[0, 0] == pytest.approx(km, abs=0.03)


def test_fine_gray_weights_and_marginal_calibration():
    d = sim(1200, seed=2)
    long = C.fine_gray_dataset(d, 1, ["x"], aggregate=False)
    ext = long[long.start > 0]                                  # extension rows exist only for competing events
    assert len(ext) > 0 and ext.w.max() <= 1.0 + 1e-12 and ext.w.min() > 0 and (ext.event == 0).all()
    agg = C.fine_gray_dataset(d, 1, ["x"])
    assert agg.w.sum() == pytest.approx(long.w.sum())
    fg = C.fine_gray(d, 1, ["x"])
    pred = C.fine_gray_cif(fg, d[["x"]], [60])[:, 0]
    for g in (0, 1):
        m = d.x == g
        aj = C.aalen_johansen(d.time[m], d.status[m], 1, [60])[0]
        assert pred[m.values].mean() == pytest.approx(aj, abs=0.03)
