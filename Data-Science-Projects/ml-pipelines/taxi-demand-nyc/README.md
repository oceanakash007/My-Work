# Ride-hailing demand forecasting by zone (NYC TLC trip records)

A pipeline that turns raw trip records into hourly pickup counts per taxi
zone, forecasts each zone's demand a day ahead, compares the model against
three baselines with a rolling backtest, and writes a forecast file and an
interactive dashboard. One command reproduces every number and figure.

> **Status of the results.** The code has been run end to end on synthetic
> trip files in the TLC layout, and all tests pass. It has **not** yet been run
> on the real TLC files. The numbers under `reports/` from the sample prove the
> code works; they are not findings. See [REPORT.md](REPORT.md).

## What you get

| Piece | Where | What it does |
|---|---|---|
| Ingestion | `src/demand/data.py` | Streams monthly parquet files into hourly zone counts, with per-file caching; synthetic sample |
| Features | `src/demand/features.py` | Lags and rolling statistics at least 24 hours old; calendar and holidays |
| Models | `src/demand/models.py` | Three baselines, global LightGBM (Poisson), quantile models |
| Evaluation | `src/demand/evaluate.py` | WAPE, bias, day-block bootstrap interval, interval coverage |
| Pipeline | `src/demand/pipeline.py` | Backtest, figures, final model, next-24-hour forecast |
| Dashboard | `src/demand/dashboard.py` | Writes one self-contained HTML file |
| Tests | `tests/` | Ingestion, leakage, metric and dashboard tests |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[dev]"
make sample         # about 1.27M synthetic trips in 6 monthly files -> data/tlc_sample/
make run            # full pipeline, about 70 seconds on the sample
make test           # 13 tests
open reports/dashboard.html
```

## Run on the real data

1. From <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page> download
   consecutive monthly files of **one** trip type into one folder:
   `fhvhv_tripdata_YYYY-MM.parquet` for Uber and Lyft, or
   `yellow_tripdata_YYYY-MM.parquet` for yellow taxis. Twelve months or more
   is a sensible start. Files are published monthly, about two months behind.
2. Optional: add the Taxi Zone Lookup Table (`taxi_zone_lookup.csv`, linked on
   the same page) to the folder so the dashboard shows zone names.
3. In `config.yaml`, set `data.dir` to the folder.
4. `make run`

Only two columns of each file are read, in batches, so memory use during
ingestion does not grow with file size. Each file's hourly counts are cached
in `_cache/`, so later runs skip straight to modelling. Ingestion and run
time on real files have not been measured.

## Outputs

| File | Content |
|---|---|
| `reports/dashboard.html` | Interactive dashboard; opens offline in any browser |
| `reports/results.md` | Results tables, generated from the run (never typed by hand) |
| `reports/metrics.json` | Every metric per fold, row accounting from ingestion, runtime |
| `reports/forecast_next_24h.csv` | `zone_id, hour, forecast, p10, p90` for the day after the data ends |
| `reports/figures/*.png` | Error by method, city-wide demand, error by hour, feature importance |
| `reports/config_used.yaml` | Exact configuration of the run |
| `models/model.joblib` | Point and quantile models, zone list, version |

## Design decisions that matter

- **Reduce first, model second.** Trip files hold hundreds of millions of
  rows; the forecasting problem needs only counts per zone and hour. One
  year of that panel for every zone is about 10 MB.
- **Day-ahead by construction.** Every count feature is at least 24 hours
  older than the hour it predicts, so a forecast made at midnight for the
  whole next day uses nothing it could not know. A test rewrites the most
  recent 23 hours and checks the features do not move.
- **Rolling-origin backtest.** Three consecutive 14-day blocks, each forecast
  by a model trained only on earlier data.
- **Baselines first.** Same hour yesterday, same hour last week, and the mean
  of the same hour over four weeks. The model is judged against the best one.
- **Uncertainty from whole days.** Hours within a day move together, so the
  confidence interval resamples days, not individual zone-hours.
- **An interval, not only a point.** An 80% prediction interval per zone-hour,
  with its measured coverage reported.

## Known data caveats

- Rows with timestamps outside the file's month, or with a missing zone, are
  dropped and counted in `metrics.json`. Zones 264 and 265 (unknown) are excluded.
- Timestamps are local time. On daylight-saving changes one hour is missing in
  spring and doubled in autumn; this is left as recorded.
- Pickups are served demand. Requests that found no driver are not in the data.
- TLC notes that the parquet schema can change slightly between years. The
  reader looks for the pickup time and zone columns by name and fails with a
  clear message if neither is found.

## Configuration

Everything is in `config.yaml`: data folder, excluded zones, folds, training
window, model settings, interval quantiles, dashboard size and the seed (42).

## Data and licence notes

Trip records are published by the NYC Taxi and Limousine Commission, which
states that it did not create the data and does not guarantee its accuracy.
Check the TLC page for terms. The data files are not included here.
