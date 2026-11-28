# Store-item sales forecasting (Walmart M5)

A leak-free pipeline that forecasts daily unit sales 28 days ahead for every
store-item pair, compares the model against four classical baselines with a
rolling-origin backtest, and writes a forecast file with a point forecast and
an upper (90%) demand quantile. One command reproduces every number and figure.

> **Status of the results.** The code has been run end to end on a synthetic
> sample with the M5 schema, and all tests pass. It has **not** yet been run on
> the real M5 files. The numbers under `reports/` from the sample prove the code
> works; they are not findings. See [REPORT.md](REPORT.md).

## What you get

| Piece | Where | What it does |
|---|---|---|
| Data loading | `src/forecast/data.py` | Reads the three M5 files into a compact series-by-day matrix; synthetic sample generator |
| Features | `src/forecast/features.py` | Lags and rolling statistics that only look 28+ days back; price and calendar features |
| Models | `src/forecast/models.py` | Four baselines, global LightGBM (Tweedie), quantile LightGBM |
| Evaluation | `src/forecast/evaluate.py` | Revenue-weighted RMSSE, bias, bootstrap interval, quantile coverage |
| Pipeline | `src/forecast/pipeline.py` | Backtest, figures, final model, forecast of the next 28 days |
| Tests | `tests/` | Alignment, leakage, metric and backtest tests |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install        # pip install -e ".[dev]"
make sample         # 600 synthetic series x 800 days -> data/m5_sample/
make run            # full pipeline, about 40 seconds on the sample
make test           # 9 tests
```

## Run on the real data

1. From <https://www.kaggle.com/competitions/m5-forecasting-accuracy> download
   `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` into one
   folder (you must accept the competition rules on Kaggle first).
2. In `config.yaml`, set `data.dir` to that folder and `backtest.train_days`
   to 730.
3. `make run`

The real data has 30,490 series and 1,941 days (about 59 million
observations). With `train_days: 730` each fold trains on roughly 22 million
rows. Memory and run time have not been measured; plan for a machine with
16 GB or more, and lower `train_days` or `n_folds` if it does not fit.

## Outputs

| File | Content |
|---|---|
| `reports/results.md` | Results tables, generated from the run (never typed by hand) |
| `reports/metrics.json` | Every metric per fold, tree counts, runtime |
| `reports/forecast_next_28d.csv` | `id, date, forecast, p90` for the 28 days after the data ends |
| `reports/figures/*.png` | Error by method, total sales, error by days ahead, feature importance |
| `reports/config_used.yaml` | Exact configuration of the run |
| `models/model.joblib` | Point and quantile models, feature list, version |

## How to read the forecast file

- `forecast` is the expected units sold that day.
- `p90` is the level daily demand should stay at or below about 9 days in 10.
  It suits items replenished daily. **Do not add up daily `p90` values to get a
  multi-day stock level**: the sum overstates the 90% level for the period.
  A period-level quantile needs its own model (listed under next steps).

## Design decisions that matter

- **Direct 28-day forecasting.** Every sales feature looks at least 28 days
  back, so one model predicts all 28 days at once. No forecast is fed back in
  as an input, so errors do not compound.
- **Future data is physically removed.** Sales after the forecast origin are
  set to missing before features are built. A test rewrites the future and
  checks the features do not change.
- **Rolling-origin backtest.** Three consecutive 28-day test blocks, each
  forecast from data before it. A single split can flatter a model by chance.
- **Baselines first.** Naive, seasonal naive, weekday mean and moving average.
  The model is judged against the best of them, not the weakest.
- **Scale-free, revenue-weighted error.** RMSSE makes slow and fast sellers
  comparable; revenue weights make the average reflect money.
- **Prices and events for the horizon are assumed known**, as in M5. If your
  prices are not planned 28 days ahead, remove `PRICE_FEATURES`.

## Configuration

Everything is in `config.yaml`: data folder, folds, training window, model
hyper-parameters, quantile level, bootstrap size and the random seed (42).

## Data and licence notes

The M5 data was released by Walmart for the M5 competition (Makridakis,
Spiliotis, Assimakopoulos). Use is governed by the Kaggle competition rules;
check them before commercial use. The data files are not included here.
