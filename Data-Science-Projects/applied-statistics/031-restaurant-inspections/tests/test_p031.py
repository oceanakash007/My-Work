import numpy as np
import pandas as pd
import pytest

from p031 import rtm


def sim(n_units=400, years=6, per_year=3, between=9.0, within=25.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    level = rng.normal(0, np.sqrt(between), n_units)
    for u in range(n_units):
        for t in range(years):
            for _ in range(per_year):
                rows.append({"u": u, "t": t, "y": 90 + level[u] + rng.normal(0, np.sqrt(within))})
    return pd.DataFrame(rows)


def test_variance_components():
    d = sim()
    vc = rtm.variance_components(d.y - d.groupby("t").y.transform("mean"), d.u)
    assert vc["between"] == pytest.approx(9, rel=0.2)
    assert vc["within"] == pytest.approx(25, rel=0.05)


def test_rtm_benchmark_matches_no_change_process():
    d = sim(seed=1)
    vc = rtm.variance_components(d.y - d.groupby("t").y.transform("mean"), d.u)
    p = rtm.rtm_pairs(d, "u", "t", "y")
    pm = d.groupby("t").y.mean()
    pred = rtm.rtm_prediction(p, pm, vc["between"], vc["within"], "t")
    low = p["mean"] < p["mean"].quantile(0.1)
    # with no true change, observed next means for low scorers match the RTM prediction
    assert (p.next_mean[low] - pred[low]).mean() == pytest.approx(0, abs=0.6)
    assert (p.next_mean[low] - p["mean"][low]).mean() > 2  # yet naive "improvement" is large
