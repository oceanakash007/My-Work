import numpy as np
import pandas as pd

from p012 import forecast as Fc


def fake_raw(n_days=140, locs=("A", "B"), pop=1e6):
    rows = []
    for i, loc in enumerate(locs):
        for d in range(n_days):
            date = pd.Timestamp("2021-01-04") + pd.Timedelta(days=d)  # a Monday
            rows.append({"location": loc, "date": date, "new_cases": 10.0, "hosp_patients": 100.0 * (1 + i) + d,
                         "people_fully_vaccinated_per_hundred": np.nan if d % 7 else d / 10,
                         "population": pop, "stringency_index": 50.0})
    return pd.DataFrame(rows)


def test_weekly_panel_starts_on_mondays_and_filters():
    raw = fake_raw()
    w = Fc.weekly_panel(raw, min_reports=100, exclude=["B"])
    assert set(w.location) == {"A"}
    assert (w.week.dt.dayofweek == 0).all()
    assert len(w) == 20
    # week 1 mean occupancy = mean(100..106) per million of 1e6 population
    assert np.isclose(w.hosp_pm.iloc[0], 103.0)
    assert np.isclose(w.cases_p100k.iloc[0], 70 / 1e6 * 1e5)
    assert Fc.weekly_panel(raw, min_reports=1000, exclude=[]).empty


def test_features_target_is_future_and_lags_are_past():
    w = Fc.weekly_panel(fake_raw(), 1, [])
    F = Fc.features(w, h=2)
    a = F[F.location == "A"].set_index("week")
    lh = np.log1p(w[w.location == "A"].set_index("week").hosp_pm)
    t = a.index[2]
    assert np.isclose(a.loc[t, "target"], lh.loc[t + pd.Timedelta(weeks=2)])
    assert np.isclose(a.loc[t, "lhosp_1"], lh.loc[t - pd.Timedelta(weeks=1)])
    assert a.target.isna().sum() == 2  # last two weeks have no target
    assert set(Fc.FEATS) <= set(F.columns)


def test_naive_and_trend():
    F = pd.DataFrame({"lhosp_0": [1.0, 2.0], "hosp_growth_1": [0.2, np.nan]})
    assert np.allclose(Fc.naive(F), [1, 2])
    assert np.allclose(Fc.trend(F, 2), [1.2, 2.0])
