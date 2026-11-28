import numpy as np
import pandas as pd

from p013 import forecast as Fc


def fake_raw(weeks=20):
    rows = []
    for c, (state, rate) in {"A": ("S1", 10), "B": ("S1", 20), "C": ("S2", 5)}.items():
        cum = 0
        for d in range(weeks * 7):
            cum += rate
            if c == "A" and d == 30:
                cum -= 50  # a downward correction
            rows.append({"date": pd.Timestamp("2021-01-04") + pd.Timedelta(days=d), "county": c, "state": state, "cases": cum})
    rows.append({"date": pd.Timestamp("2021-01-04"), "county": "Unknown", "state": "S1", "cases": 99})
    return pd.DataFrame(rows)


def test_weekly_counts_from_cumulative():
    w = Fc.weekly_counties(fake_raw(), min_weeks=10)
    assert "S1 | Unknown" not in set(w.key)
    b = w[w.key == "S1 | B"].new.to_numpy()
    assert np.allclose(b, 140)
    assert (w.new >= 0).all()
    assert (w.week.dt.dayofweek == 0).all()


def test_features_hierarchy_and_no_lookahead():
    w = Fc.weekly_counties(fake_raw(), 10)
    F = Fc.features(w, h=2)
    r = F[(F.key == "S1 | B")].iloc[0]
    s1 = w[(w.state == "S1") & (w.week == r.week)].new.sum()
    assert np.isclose(r.ly_state, np.log1p(s1))
    nxt = w[(w.key == "S1 | B") & (w.week == r.week + pd.Timedelta(weeks=2))].new.iloc[0]
    assert np.isclose(r.target, np.log1p(nxt))
    assert set(Fc.FEATS) <= set(F.columns)


def test_baselines():
    F = pd.DataFrame({"ly_0": np.log1p([10.0]), "ly_1": np.log1p([10.0]), "ly_2": np.log1p([10.0]), "ly_3": np.log1p([50.0]),
                      "state_growth": [0.2]})
    assert np.allclose(Fc.naive(F), np.log1p(10))
    assert np.allclose(Fc.mean4(F), np.log1p(20))
    assert np.allclose(Fc.state_growth_scaled(F, 2), np.log1p(10) + 0.2)
