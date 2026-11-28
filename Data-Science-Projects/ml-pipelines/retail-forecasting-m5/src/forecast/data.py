"""Loading M5 into a compact panel, and a schema-identical synthetic sample.

The panel keeps sales as one (series x days) float32 matrix. For the full M5
data that is 30,490 x 1,941 values (about 240 MB) instead of a 59M-row long
table, and every lag or rolling feature becomes a cheap array shift.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
CODE_COLS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
CAL_COLS = ["date", "wm_yr_wk", "d", "event_name_1", "event_type_1"]


@dataclass
class Panel:
    sales: np.ndarray          # (n_series, n_days) units sold
    meta: pd.DataFrame         # one row per series: ids plus integer *_code columns
    calendar: pd.DataFrame     # one row per calendar day; may extend past the sales
    price: np.ndarray          # (n_series, n_cal) sell price, NaN when not on sale
    snap: np.ndarray           # (n_series, n_cal) 1 if SNAP purchases allowed that day
    cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_series(self) -> int:
        return self.sales.shape[0]

    @property
    def n_days(self) -> int:
        return self.sales.shape[1]

    @property
    def n_cal(self) -> int:
        return len(self.calendar)


def load_m5(data_dir: str | Path) -> Panel:
    """Read the three M5 files and align them on series and day indices."""
    data_dir = Path(data_dir)
    sales_file = data_dir / "sales_train_evaluation.csv"
    if not sales_file.exists():
        sales_file = data_dir / "sales_train_validation.csv"
    for f in (sales_file, data_dir / "calendar.csv", data_dir / "sell_prices.csv"):
        if not f.exists():
            raise FileNotFoundError(
                f"{f} not found. Run `make sample` for a synthetic sample, or download "
                "the M5 files from Kaggle (see README).")

    head = pd.read_csv(sales_file, nrows=0).columns
    day_cols = [c for c in head if c.startswith("d_")]
    wide = pd.read_csv(sales_file, dtype={c: "int32" for c in day_cols})
    calendar = pd.read_csv(data_dir / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(data_dir / "sell_prices.csv")
    return build_panel(wide, calendar, prices)


def build_panel(wide: pd.DataFrame, calendar: pd.DataFrame, prices: pd.DataFrame) -> Panel:
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    calendar = calendar.sort_values("date").reset_index(drop=True)
    if list(calendar["d"][: len(day_cols)]) != day_cols:
        raise ValueError("Sales day columns do not line up with calendar.d")
    if not (calendar["date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Calendar has gaps or duplicate days")

    sales = wide[day_cols].to_numpy(dtype="float32")
    if np.isnan(sales).any() or (sales < 0).any():
        raise ValueError("Sales must be non-negative with no missing values")
    meta = wide[ID_COLS].reset_index(drop=True).copy()
    if meta["id"].duplicated().any():
        raise ValueError("Duplicate series ids")
    for c in CODE_COLS:
        meta[c.replace("_id", "_code")] = pd.factorize(meta[c], sort=True)[0].astype("int32")

    # Prices are weekly per (store, item): fill a (series x week) table, then
    # expand to days through each day's week index.
    weeks, week_of_day = np.unique(calendar["wm_yr_wk"].to_numpy(), return_inverse=True)
    key = meta[["store_id", "item_id"]].assign(series=np.arange(len(meta)))
    p = prices.merge(key, on=["store_id", "item_id"], how="inner")
    week_idx = np.searchsorted(weeks, p["wm_yr_wk"].to_numpy())
    ok = (week_idx < len(weeks)) & (weeks[np.minimum(week_idx, len(weeks) - 1)] == p["wm_yr_wk"].to_numpy())
    by_week = np.full((len(meta), len(weeks)), np.nan, dtype="float32")
    by_week[p["series"].to_numpy()[ok], week_idx[ok]] = p["sell_price"].to_numpy(dtype="float32")[ok]
    price = by_week[:, week_of_day]

    snap = np.zeros((len(meta), len(calendar)), dtype="int8")
    for state in meta["state_id"].unique():
        col = f"snap_{state}"
        if col in calendar:
            snap[(meta["state_id"] == state).to_numpy()] = calendar[col].to_numpy(dtype="int8")
    return Panel(sales=sales, meta=meta, calendar=calendar, price=price, snap=snap)


def make_synthetic_m5(n_items: int = 200, n_days: int = 800, extra_days: int = 28,
                      seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate (sales_wide, calendar, sell_prices) with the M5 schema.

    This exists ONLY to test that the code runs without the real files. Demand
    follows patterns invented here (weekly cycle, promotions, SNAP days,
    intermittent items, late launches), so accuracy measured on it says
    nothing about real retail demand.
    """
    rng = np.random.default_rng(seed)
    stores = [("CA_1", "CA"), ("TX_1", "TX"), ("WI_1", "WI")]
    depts = [("FOODS_1", "FOODS"), ("FOODS_2", "FOODS"), ("HOBBIES_1", "HOBBIES"),
             ("HOUSEHOLD_1", "HOUSEHOLD")]
    n_cal = n_days + extra_days
    dates = pd.date_range("2011-01-29", periods=n_cal, freq="D")   # M5 starts on this Saturday
    week = np.arange(n_cal) // 7
    dow = dates.dayofweek.to_numpy()

    event_type = np.full(n_cal, None, dtype=object)
    event_name = np.full(n_cal, None, dtype=object)
    for i in rng.choice(n_cal, size=n_cal // 45, replace=False):
        event_type[i] = rng.choice(["Cultural", "National", "Religious", "Sporting"])
        event_name[i] = f"Event{i}"
    dom = dates.day.to_numpy()
    snap_days = {"CA": dom <= 10, "TX": np.isin(dom, [1, 3, 5, 6, 7, 9, 11, 12, 13, 15]),
                 "WI": np.isin(dom, [2, 3, 5, 6, 8, 9, 11, 12, 14, 15])}
    calendar = pd.DataFrame({
        "date": dates, "wm_yr_wk": 11101 + week, "weekday": dates.day_name(),
        "wday": (dow + 2) % 7 + 1, "month": dates.month, "year": dates.year,
        "d": [f"d_{i + 1}" for i in range(n_cal)],
        "event_name_1": event_name, "event_type_1": event_type,
        "event_name_2": None, "event_type_2": None,
        **{f"snap_{s}": v.astype(int) for s, v in snap_days.items()},
    })

    weekly = {"FOODS": [0.90, 0.85, 0.90, 0.95, 1.10, 1.35, 1.30],
              "HOBBIES": [0.85, 0.85, 0.90, 0.90, 1.05, 1.40, 1.25],
              "HOUSEHOLD": [0.90, 0.90, 0.90, 0.95, 1.05, 1.30, 1.25]}
    season = 1 + 0.15 * np.sin(2 * np.pi * dates.dayofyear.to_numpy() / 365.25)

    rows, price_rows = [], []
    for it in range(n_items):
        dept, cat = depts[it % len(depts)]
        item = f"{dept}_{it:03d}"
        base_rate = rng.lognormal(mean=0.0, sigma=1.1)          # most items sell < 2 a day
        base_price = round(float(rng.uniform(1, 15)), 2)
        elasticity = rng.uniform(1.0, 3.0)
        launch = int(rng.integers(n_days // 10, n_days // 2)) if rng.random() < 0.15 else 0
        for store, state in stores:
            n_weeks = week.max() + 1
            promo = rng.random(n_weeks) < 0.08
            wk_price = np.round(base_price * np.where(promo, 0.8, 1.0), 2)
            price = wk_price[week]
            lam = (base_rate * rng.uniform(0.6, 1.4) * np.array(weekly[cat])[dow] * season
                   * (price / base_price) ** (-elasticity)
                   * (1 + 0.0002 * np.arange(n_cal)))
            if cat == "FOODS":
                lam = lam * np.where(snap_days[state], 1.15, 1.0)
            lam = lam * np.where(pd.notna(event_type), 1.2, 1.0)
            units = rng.poisson(lam * rng.gamma(4.0, 0.25, n_cal))
            for start in rng.choice(n_cal, size=rng.integers(0, 4), replace=False):   # stock-outs
                units[start:start + int(rng.integers(3, 15))] = 0
            units[:launch] = 0
            rows.append([f"{item}_{store}_evaluation", item, dept, cat, store, state,
                         *units[:n_days]])
            first_week = week[launch]
            price_rows.extend((store, item, 11101 + w, wk_price[w]) for w in range(first_week, n_weeks))

    wide = pd.DataFrame(rows, columns=ID_COLS + [f"d_{i + 1}" for i in range(n_days)])
    prices = pd.DataFrame(price_rows, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    return wide, calendar, prices
