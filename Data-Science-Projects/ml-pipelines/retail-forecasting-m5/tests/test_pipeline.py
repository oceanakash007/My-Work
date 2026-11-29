"""Tests guard the properties the conclusions depend on: alignment, no leakage, correct metrics."""
import numpy as np
import pandas as pd
import pytest

from forecast import evaluate as ev
from forecast.data import Panel, build_panel, make_synthetic_m5
from forecast.features import FEATURES, HORIZON, build_frame, first_sale_day
from forecast.models import baselines
from forecast.pipeline import fold_cutoffs


@pytest.fixture(scope="module")
def raw():
    return make_synthetic_m5(n_items=12, n_days=300, seed=0)


@pytest.fixture(scope="module")
def panel(raw):
    return build_panel(*raw)


def test_panel_aligns_sales_prices_and_calendar(raw, panel):
    wide, calendar, prices = raw
    assert panel.sales.shape == (len(wide), 300) and panel.n_cal == 328
    i, day = 7, 123
    assert panel.sales[i, day] == wide.iloc[i][f"d_{day + 1}"]
    row = prices[(prices.store_id == wide.store_id[i]) & (prices.item_id == wide.item_id[i])
                 & (prices.wm_yr_wk == calendar.wm_yr_wk[day])]
    expected = row.sell_price.iloc[0] if len(row) else np.nan
    np.testing.assert_allclose(panel.price[i, day], expected, rtol=1e-6, equal_nan=True)
    state = wide.state_id[i]
    assert panel.snap[i, day] == calendar[f"snap_{state}"][day]


def test_features_for_the_horizon_ignore_everything_after_the_cutoff(panel):
    cutoff = 250
    X1, _, _, _ = build_frame(panel, cutoff, cutoff + 1, cutoff + HORIZON, drop_prelaunch=False)
    tampered = Panel(
        sales=panel.sales.copy(), meta=panel.meta, calendar=panel.calendar,
        price=panel.price, snap=panel.snap)
    tampered.sales[:, cutoff + 1:] = 9999          # rewrite the future
    X2, _, _, _ = build_frame(tampered, cutoff, cutoff + 1, cutoff + HORIZON, drop_prelaunch=False)
    pd.testing.assert_frame_equal(X1, X2)
    assert list(X1.columns) == FEATURES


def test_lag_and_rolling_values_on_a_known_series(panel):
    cutoff = 250
    i = int(np.argmin(first_sale_day(panel.sales, cutoff)))    # a series with long history
    first = first_sale_day(panel.sales, cutoff)[i]
    X, y, series, day = build_frame(panel, cutoff, cutoff + 1, cutoff + HORIZON, drop_prelaunch=False)
    t = cutoff + 5
    row = X[(series == i) & (day == t)].iloc[0]
    s = panel.sales[i]
    assert first < t - 84                           # full history, so plain arithmetic applies
    assert row["lag_28"] == s[t - 28] and row["lag_56"] == s[t - 56]
    assert row["roll_mean_7"] == pytest.approx(s[t - 34: t - 27].mean())
    assert row["roll_mean_56"] == pytest.approx(s[t - 83: t - 27].mean(), rel=1e-5)
    assert row["same_weekday_mean_4"] == pytest.approx(s[[t - 28, t - 35, t - 42, t - 49]].mean())
    assert y[(series == i) & (day == t)][0] == s[t]


def test_targets_beyond_the_horizon_are_refused(panel):
    with pytest.raises(ValueError):
        build_frame(panel, 250, 251, 250 + HORIZON + 1)


def test_prelaunch_rows_are_dropped_from_training(panel):
    cutoff = 250
    first = first_sale_day(panel.sales, cutoff)
    _, _, series, day = build_frame(panel, cutoff, 100, cutoff)
    assert (day >= first[series]).all()


def test_baselines_on_a_toy_series():
    hist = np.arange(1, 57, dtype="float32")[None, :]          # 1..56
    b = baselines(hist, 28)
    assert (b["Naive (last day)"] == 56).all()
    np.testing.assert_array_equal(b["Seasonal naive (last week)"][0, :8], [50, 51, 52, 53, 54, 55, 56, 50])
    assert b["Moving average (28 days)"][0, 0] == pytest.approx(np.arange(29, 57).mean())
    assert b["Weekday mean (8 weeks)"][0, 0] == pytest.approx(np.arange(1, 57, 7).mean())


def test_rmsse_matches_hand_calculation():
    sales = np.array([[0, 0, 2, 4, 2, 4, 9, 9]], dtype="float32")
    cutoff = 5
    first = first_sale_day(sales, cutoff)
    assert first[0] == 2
    scale = ev.rmsse_scale(sales, cutoff, first)                # diffs after launch: 2,-2,2 -> 4
    assert scale[0] == pytest.approx(4.0)
    actual, forecast = sales[:, 6:8], np.array([[7.0, 9.0]])
    r = ev.per_series_rmsse(actual, forecast, scale)            # mse 2 / 4
    assert r[0] == pytest.approx(np.sqrt(0.5))
    s = ev.score(actual, forecast, scale, np.array([10.0]))
    assert s["wrmsse"] == pytest.approx(np.sqrt(0.5)) and s["bias"] == pytest.approx(16 / 18 - 1)


def test_quantile_metrics():
    a, f = np.array([0.0, 1.0, 2.0, 10.0]), np.array([1.0, 1.0, 1.0, 1.0])
    assert ev.coverage(a, f) == 0.5
    assert ev.pinball(a, f, 0.9) == pytest.approx((0.1 * 1 + 0 + 0.9 * 1 + 0.9 * 9) / 4)


def test_fold_test_blocks_do_not_overlap_and_end_at_the_data_end():
    c = fold_cutoffs(1000, 3, 28)
    assert c == [915, 943, 971] and c[-1] + 28 == 999
    with pytest.raises(ValueError):
        fold_cutoffs(150, 3, 28)
