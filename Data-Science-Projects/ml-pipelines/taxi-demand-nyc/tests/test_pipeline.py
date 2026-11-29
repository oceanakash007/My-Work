"""Tests guard the properties the conclusions depend on: correct ingestion, no leakage, correct metrics."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from demand import evaluate as ev
from demand.dashboard import write_dashboard
from demand.data import Panel, hourly_counts, load_panel, make_synthetic_trips
from demand.features import FEATURES, HORIZON, build_frame, calendar
from demand.models import baselines
from demand.pipeline import fold_starts


def write_month(folder, name, rows):
    df = pd.DataFrame(rows, columns=["tpep_pickup_datetime", "PULocationID"])
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df["PULocationID"] = df["PULocationID"].astype("Int32")
    df["fare_amount"] = 1.0
    df.to_parquet(folder / name, index=False)


def test_ingestion_counts_by_hand_and_drops_bad_rows(tmp_path):
    write_month(tmp_path, "yellow_tripdata_2024-01.parquet", [
        ("2024-01-01 00:05", 10), ("2024-01-01 00:59", 10), ("2024-01-01 01:00", 10),
        ("2024-01-31 23:59", 20), ("2008-12-31 23:00", 10),      # corrupt year
        ("2024-02-01 00:00", 10),                                 # belongs to the next month
        ("2024-01-02 05:00", None), ("2024-01-03 05:00", 264)])  # missing zone, unknown zone
    write_month(tmp_path, "yellow_tripdata_2024-02.parquet", [("2024-02-01 00:30", 10), ("2024-02-29 23:30", 20)])
    panel = load_panel(tmp_path)
    assert panel.zones.tolist() == [10, 20] and panel.n_hours == (31 + 29) * 24
    assert panel.counts[0, :2].tolist() == [2, 1] and panel.counts[1, 31 * 24 - 1] == 1
    assert panel.counts[0, 31 * 24] == 1 and panel.counts[1, -1] == 1
    assert panel.counts.sum() == 6
    assert panel.ingest["rows_read"] == 10 and panel.ingest["rows_dropped"] == 3
    assert str(panel.hours(0, 0)[0]) == "2024-01-01 00:00:00"
    again = load_panel(tmp_path)                                  # second load comes from the cache
    np.testing.assert_array_equal(again.counts, panel.counts)
    assert again.ingest == panel.ingest


def test_ingestion_accepts_ride_hailing_column_names(tmp_path):
    df = pd.DataFrame({"hvfhs_license_num": ["HV0003"] * 2,
                       "pickup_datetime": pd.to_datetime(["2025-03-01 10:10", "2025-03-01 10:50"]),
                       "PULocationID": [7, 7]})
    df.to_parquet(tmp_path / "fhvhv_tripdata_2025-03.parquet", index=False)
    counts, info = hourly_counts(tmp_path / "fhvhv_tripdata_2025-03.parquet")
    assert counts["trips"].tolist() == [2] and info["dropped"] == 0


def test_missing_month_is_refused(tmp_path):
    for m in ("2024-01", "2024-03"):
        write_month(tmp_path, f"yellow_tripdata_{m}.parquet", [(f"{m}-05 00:05", 10)])
    with pytest.raises(ValueError, match="consecutive"):
        load_panel(tmp_path)


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tlc")
    make_synthetic_trips(folder, months=3, n_zones=6, seed=0)
    return load_panel(folder)


def test_synthetic_sample_round_trip(panel):
    assert panel.n_zones == 6 and panel.n_hours == (31 + 29 + 31) * 24
    assert panel.ingest["rows_dropped"] > 0 and 264 not in panel.zones
    assert len(panel.names) == 6


def test_features_use_nothing_newer_than_24_hours(panel):
    first, last = 1500, 1600
    X1, _, _, _ = build_frame(panel, first, last)
    tampered = Panel(panel.counts.copy(), panel.zones, panel.start, panel.names, panel.ingest)
    X2, _, _, hour = build_frame(tampered, first, last)
    pd.testing.assert_frame_equal(X1, X2)
    # Rewrite the 23 hours before each target of the final target hour: nothing may change for it.
    tampered.counts[:, last - 23: last + 1] = 9999
    X3, _, _, _ = build_frame(tampered, first, last)
    at_last = hour == last
    pd.testing.assert_frame_equal(X1[at_last], X3[at_last])
    assert list(X1.columns) == FEATURES


def test_feature_values_by_hand(panel):
    t, z = 1400, 2
    X, y, zone, hour = build_frame(panel, t, t)
    row, c = X[zone == z].iloc[0], panel.counts[z]
    assert row["lag_24"] == c[t - 24] and row["lag_168"] == c[t - 168]
    assert row["roll_mean_24"] == pytest.approx(c[t - 47: t - 23].mean(), rel=1e-5)
    assert row["roll_mean_168"] == pytest.approx(c[t - 191: t - 23].mean(), rel=1e-5)
    assert row["same_hour_of_week_mean_4"] == pytest.approx(c[[t - 168, t - 336, t - 504, t - 672]].mean())
    ts = panel.hours(t, t)[0]
    assert row["hour"] == ts.hour and row["day_of_week"] == ts.dayofweek
    assert y[zone == z][0] == c[t]


def test_holiday_flag(panel):
    idx = int((pd.Timestamp("2024-01-15 09:00") - panel.start) / pd.Timedelta(hours=1))   # MLK Day
    cal = calendar(panel.hours(idx, idx + 24))
    assert cal["is_holiday"][0] == 1 and cal["is_holiday"][-1] == 0
    assert cal["is_weekend"][0] == 0 and cal["hour_of_week"][0] == 9


def test_future_forecast_is_limited_to_the_horizon(panel):
    end = panel.n_hours
    X, y, _, _ = build_frame(panel, end, end + HORIZON - 1, known_until=end - 1)
    assert len(X) == panel.n_zones * HORIZON and np.isnan(y).all()
    assert not X[["lag_24", "lag_168", "roll_mean_24"]].isna().any().any()
    with pytest.raises(ValueError):
        build_frame(panel, end, end + HORIZON, known_until=end - 1)


def test_baselines_by_hand():
    counts = np.arange(1000, dtype="float32")[None, :]
    b = baselines(counts, 800, 803)
    assert b["Same hour yesterday"][0].tolist() == [776, 777, 778, 779]
    assert b["Same hour last week"][0, 0] == 632
    assert b["Same hour, mean of 4 weeks"][0, 0] == np.mean([632, 464, 296, 128])


def test_metrics_by_hand():
    a, f = np.array([[10.0, 0.0], [5.0, 5.0]]), np.array([[8.0, 1.0], [5.0, 9.0]])
    s = ev.score(a, f)
    assert s["wape"] == pytest.approx(7 / 20) and s["bias"] == pytest.approx(23 / 20 - 1)
    assert s["mae"] == pytest.approx(7 / 4)
    g = ev.wape_by_group(a, f, np.array([0, 1]), axis=0)
    assert g[0] == pytest.approx(3 / 10) and g[1] == pytest.approx(4 / 10)
    cov = ev.interval_coverage(np.array([1.0, 5.0, 9.0, 3.0]), np.full(4, 2.0), np.full(4, 6.0))
    assert cov == {"inside": 0.5, "below": 0.25, "above": 0.25, "mean_width": 4.0}


def test_day_block_bootstrap():
    rng = np.random.default_rng(0)
    actual = rng.poisson(20, (3, 24 * 10)).astype(float)
    good, bad = actual + 1, actual + 4
    eg, vol = ev.daily_blocks(actual, good)
    eb, _ = ev.daily_blocks(actual, bad)
    assert eg.shape == (10,) and eg[0] == 3 * 24 and vol.sum() == actual.sum()
    r = ev.improvement_ci(eg, eb, 200, 0)
    assert r["change"] == pytest.approx(-0.75) and r["ci95"][1] < 0 and r["days"] == 10


def test_folds_are_whole_days_and_do_not_overlap():
    s = fold_starts(24 * 200 + 5, 3, 14)                 # a trailing partial day is ignored
    assert s == [24 * 158, 24 * 172, 24 * 186]
    with pytest.raises(ValueError):
        fold_starts(24 * 60, 3, 14)


def test_dashboard_is_self_contained_and_parses(tmp_path):
    payload = {"title": "T", "period": "p", "warning": "</script><b>x", "band_label": "b", "ref_name": "r",
               "kpis": [{"label": "l", "value": "1", "note": "n"}], "hours": ["2024-01-01T00:00", "2024-01-01T01:00"],
               "zones": [{"name": "All zones", "mean": 1.0, "wape": 0.1, "wape_ref": 0.2,
                          "actual": [1, 2], "forecast": [1, 2], "lo": [0, 1], "hi": [2, 3]}]}
    out = tmp_path / "d.html"
    write_dashboard(payload, out)
    html = out.read_text()
    body = re.search(r'<script id="payload" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(body) == payload                   # a "</script>" in the data cannot break out
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html
