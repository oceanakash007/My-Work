import numpy as np
import pandas as pd
import pytest

from p024 import stability as S


def sim(n_inst=800, years=(2007, 2009, 2011, 2012, 2013, 2014), tau=0.3, shock=0.05, b=4.0, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    level = rng.normal(10, tau, n_inst)
    size = rng.integers(10, 2000, n_inst)
    for i in range(n_inst):
        for yv in years:
            y = level[i] + 0.02 * (yv - 2007) + rng.normal(0, shock) + rng.normal(0, np.sqrt(b / size[i]))
            rows.append({"unitid": i, "year": yv, "lnearn": y, "n": size[i], "level": "Four-year"})
    return pd.DataFrame(rows), level


def test_variance_components_and_noise_model():
    d, _ = sim()
    vc = S.variance_components(d)
    assert vc["between"] == pytest.approx(0.09, rel=0.15)
    a, b = S.noise_model(d)
    assert a == pytest.approx(0.05 ** 2, abs=0.002)
    assert b == pytest.approx(4.0, rel=0.3)


def test_eb_beats_single_year():
    d, level = sim(seed=1)
    tr, te = d[d.year < 2014], d[d.year == 2014].set_index("unitid")
    a, b = S.noise_model(tr)
    vc = S.variance_components(tr)
    eb = S.eb_predict(tr, a, b, vc["between"])
    zt = te.lnearn - te.lnearn.mean()
    last = tr[tr.year == 2013].set_index("unitid")
    zl = last.lnearn - last.lnearn.mean()
    assert np.mean(np.abs(eb.eb - zt)) < np.mean(np.abs(zl - zt))


def test_prepare():
    raw = pd.DataFrame({"unitid": [1, 2], "year": [2009, 2009], "earnings_med": [30000, np.nan], "count_working": [90, 5],
                        "count_not_working": [10, 1], "pred_degree_awarded_ipeds": [3, 1], "inst_name": ["a", "b"], "state_abbr": ["x", "y"]})
    d = S.prepare(raw)
    assert len(d) == 1 and d.emp.iloc[0] == 0.9 and d.n.iloc[0] == 100
