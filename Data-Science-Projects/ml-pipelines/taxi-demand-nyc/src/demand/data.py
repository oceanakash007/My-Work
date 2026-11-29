"""Turning billions of trip rows into a small (zones x hours) panel.

Each monthly TLC parquet file is streamed in batches with only two columns
(pickup time, pickup zone) and reduced to hourly counts per zone. The trip
rows never need to fit in memory, and each file's counts are cached, so adding
a new month costs one file's worth of work.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PICKUP_COLS = ["tpep_pickup_datetime", "lpep_pickup_datetime", "pickup_datetime", "Pickup_datetime"]
ZONE_COLS = ["PULocationID", "PUlocationID"]
FILE_RE = re.compile(r"_tripdata_(\d{4})-(\d{2})\.parquet$")


@dataclass
class Panel:
    counts: np.ndarray            # (n_zones, n_hours) pickups
    zones: np.ndarray             # TLC LocationID of each row
    start: pd.Timestamp           # first hour (local NYC time, as recorded)
    names: dict                   # LocationID -> readable name (may be empty)
    ingest: dict                  # row accounting from ingestion

    @property
    def n_zones(self) -> int:
        return self.counts.shape[0]

    @property
    def n_hours(self) -> int:
        return self.counts.shape[1]

    def hours(self, first: int = 0, last: int | None = None) -> pd.DatetimeIndex:
        """Timestamps of hour indices first..last (may run past the data)."""
        last = self.n_hours - 1 if last is None else last
        return pd.date_range(self.start + pd.Timedelta(hours=first), periods=last - first + 1, freq="h")


def month_of(path: Path) -> pd.Timestamp:
    m = FILE_RE.search(path.name)
    if not m:
        raise ValueError(f"{path.name}: expected a name like yellow_tripdata_2025-01.parquet")
    return pd.Timestamp(year=int(m.group(1)), month=int(m.group(2)), day=1)


def hourly_counts(path: Path, batch_rows: int = 2_000_000) -> tuple[pd.DataFrame, dict]:
    """Stream one monthly file into (zone, hour, trips) plus row accounting.

    Rows are dropped when the pickup time or zone is missing, or when the
    pickup time falls outside the file's month (TLC files contain a small
    number of records with corrupt timestamps).
    """
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    time_col = next((c for c in PICKUP_COLS if c in cols), None)
    zone_col = next((c for c in ZONE_COLS if c in cols), None)
    if time_col is None or zone_col is None:
        raise ValueError(f"{path.name}: no pickup time / pickup zone column found in {cols}")
    lo = month_of(path)
    hi = lo + pd.offsets.MonthBegin(1)
    total, kept, parts = 0, 0, []
    for batch in pf.iter_batches(batch_size=batch_rows, columns=[time_col, zone_col]):
        df = batch.to_pandas()
        total += len(df)
        df = df.dropna()
        t = pd.to_datetime(df[time_col])
        ok = (t >= lo) & (t < hi)
        df = pd.DataFrame({"zone": df.loc[ok, zone_col].astype("int32"), "hour": t[ok].dt.floor("h")})
        kept += len(df)
        parts.append(df.groupby(["zone", "hour"], sort=False).size().rename("trips"))
    out = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()
    return out, {"file": path.name, "rows": total, "kept": kept, "dropped": total - kept}


def load_panel(data_dir: str | Path, drop_zones=(264, 265), min_trips_per_hour: float = 0.0) -> Panel:
    """Ingest every monthly file in ``data_dir`` (using per-file caches) into a Panel."""
    data_dir = Path(data_dir)
    files = sorted((f for f in data_dir.glob("*_tripdata_*.parquet")), key=month_of)
    if not files:
        raise FileNotFoundError(
            f"No *_tripdata_YYYY-MM.parquet files in {data_dir}. Run `make sample` for a "
            "synthetic sample, or download monthly files from the TLC page (see README).")
    months = [month_of(f) for f in files]
    expected = pd.date_range(months[0], months[-1], freq="MS")
    if len({f.name.split("_")[0] for f in files}) > 1:
        raise ValueError("Mixing trip types (e.g. yellow and fhvhv) in one folder is not supported")
    if list(expected) != months:
        missing = sorted(set(expected) - set(months))
        raise ValueError(f"Months must be consecutive with one file each; missing or duplicated: {missing[:6]}")

    cache_dir = data_dir / "_cache"
    cache_dir.mkdir(exist_ok=True)
    parts, log = [], []
    for f in files:
        cache = cache_dir / f"{f.stem}.hourly.parquet"
        meta = cache.with_suffix(".json")
        if cache.exists() and meta.exists() and cache.stat().st_mtime >= f.stat().st_mtime:
            part, info = pd.read_parquet(cache), json.loads(meta.read_text())
        else:
            part, info = hourly_counts(f)
            part.to_parquet(cache, index=False)
            meta.write_text(json.dumps(info))
        parts.append(part), log.append(info)
    long = pd.concat(parts, ignore_index=True)
    long = long[~long["zone"].isin(list(drop_zones))]

    start = months[0]
    n_hours = int((months[-1] + pd.offsets.MonthBegin(1) - start) / pd.Timedelta(hours=1))
    zones = np.sort(long["zone"].unique())
    counts = np.zeros((len(zones), n_hours), dtype="float32")
    zi = np.searchsorted(zones, long["zone"].to_numpy())
    hi = ((long["hour"] - start) / pd.Timedelta(hours=1)).to_numpy().astype("int64")
    np.add.at(counts, (zi, hi), long["trips"].to_numpy(dtype="float32"))

    busy = counts.mean(axis=1) >= min_trips_per_hour
    names = {}
    lookup = data_dir / "taxi_zone_lookup.csv"
    if lookup.exists():
        lk = pd.read_csv(lookup)
        names = {int(r.LocationID): f"{r.Zone} ({r.Borough})" for r in lk.itertuples() if pd.notna(r.Zone)}
    ingest = {
        "files": len(files), "first_month": str(months[0].date())[:7], "last_month": str(months[-1].date())[:7],
        "rows_read": int(sum(i["rows"] for i in log)), "rows_dropped": int(sum(i["dropped"] for i in log)),
        "trips_in_panel": int(counts[busy].sum()), "zones_found": int(len(zones)),
        "zones_kept": int(busy.sum()),
    }
    return Panel(counts=counts[busy], zones=zones[busy], start=start, names=names, ingest=ingest)


def make_synthetic_trips(out_dir: str | Path, months: int = 6, n_zones: int = 40, seed: int = 42) -> int:
    """Write monthly trip-level parquet files with the yellow-taxi column names.

    This exists ONLY to test that the code runs without the real files. Demand
    follows patterns invented here (commuter, nightlife, residential and
    airport zones; weekly cycle; holidays; random surges), so accuracy measured
    on it says nothing about real New York demand. Returns the number of trips.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01")
    hours = pd.date_range(start, start + pd.DateOffset(months=months), freq="h", inclusive="left")
    h, dow = hours.hour.to_numpy(), hours.dayofweek.to_numpy()
    weekend = dow >= 5
    holiday = hours.normalize().isin(USFederalHolidayCalendar().holidays(hours[0], hours[-1]))

    def bump(center, width):
        d = np.minimum(np.abs(h - center), 24 - np.abs(h - center))
        return np.exp(-0.5 * (d / width) ** 2)

    profiles = {
        "business": np.where(weekend | holiday, 0.35, 1.0) * (0.15 + bump(8, 1.5) + 1.2 * bump(18, 2.0)),
        "nightlife": (0.2 + bump(22, 2.5) * np.where(np.isin(dow, [4, 5]), 2.0, 1.0) + 0.4 * bump(13, 3)),
        "residential": 0.25 + 0.9 * bump(7.5, 1.5) * np.where(weekend | holiday, 0.4, 1.0) + 0.5 * bump(20, 3),
        "airport": 0.5 + 0.6 * bump(6, 2) + 0.8 * bump(16, 4),
    }
    zone_ids = np.sort(rng.choice(np.arange(1, 264), n_zones, replace=False))
    kinds = rng.choice(list(profiles), n_zones, p=[0.35, 0.2, 0.35, 0.1])
    trend = 1 + 0.10 * np.arange(len(hours)) / len(hours)

    frames, total = [], 0
    for z, kind in zip(zone_ids, kinds):
        lam = rng.lognormal(2.0, 0.9) * profiles[kind] * trend
        surge = np.ones(len(hours))
        for s in rng.choice(len(hours) - 6, size=rng.integers(2, 8), replace=False):   # events
            surge[s:s + int(rng.integers(2, 6))] = rng.uniform(1.5, 3.0)
        n = rng.poisson(lam * surge * rng.gamma(20.0, 0.05, len(hours)))
        idx = np.repeat(np.arange(len(hours)), n)
        pickup = hours[idx] + pd.to_timedelta(rng.integers(0, 3600, len(idx)), unit="s")
        frames.append(pd.DataFrame({"tpep_pickup_datetime": pickup, "PULocationID": np.int32(z)}))
        total += len(idx)
    trips = pd.concat(frames, ignore_index=True)
    # Dirty rows of the kinds seen in real files: unknown zone, missing zone, corrupt timestamp.
    n_bad = len(trips) // 400
    unknown = trips.sample(n_bad, random_state=1).assign(PULocationID=np.int32(264))
    corrupt = trips.sample(n_bad, random_state=2).assign(tpep_pickup_datetime=pd.Timestamp("2008-12-31 23:10:00"))
    trips["PULocationID"] = trips["PULocationID"].astype("Int32")
    missing = trips.sample(n_bad, random_state=3).assign(PULocationID=pd.NA)
    month_key = trips["tpep_pickup_datetime"].dt.to_period("M")
    extra = pd.concat([unknown.astype({"PULocationID": "Int32"}), corrupt.astype({"PULocationID": "Int32"}), missing])
    extra_key = pd.concat([month_key.loc[unknown.index], month_key.loc[corrupt.index], month_key.loc[missing.index]])
    for period in month_key.unique():
        part = pd.concat([trips[month_key == period], extra[(extra_key == period).to_numpy()]])
        part = part.sample(frac=1.0, random_state=0).reset_index(drop=True)
        part["tpep_dropoff_datetime"] = part["tpep_pickup_datetime"] + pd.to_timedelta(
            rng.integers(180, 3600, len(part)), unit="s")
        part["trip_distance"] = np.round(rng.gamma(2.0, 1.5, len(part)), 2)
        part["total_amount"] = np.round(5 + part["trip_distance"] * 3.2 + rng.normal(0, 2, len(part)), 2)
        part.to_parquet(out_dir / f"yellow_tripdata_{period}.parquet", index=False)
    pd.DataFrame({"LocationID": zone_ids, "Borough": "Sample", "service_zone": "Sample",
                  "Zone": [f"{k.title()} zone {z}" for z, k in zip(zone_ids, kinds)]}
                 ).to_csv(out_dir / "taxi_zone_lookup.csv", index=False)
    return total
