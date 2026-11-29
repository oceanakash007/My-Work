# 28-day store-item sales forecasting for a grocery retailer

**Technical report, version 1.0**

## Summary

This project forecasts daily unit sales 28 days ahead for every store-item
pair, and adds an upper demand level for stock decisions.

- **What is established:** the full pipeline (loading, features, baselines,
  model, backtest, forecast file) runs end to end and passes 9 tests, including
  a test that rewrites all future sales and confirms the features do not change.
- **What is not yet established:** any accuracy figure on the real M5 data. The
  code has only been run on a synthetic sample. Section 6 shows that run as
  proof the code works; Section 7 is where the real results go.
- **Main assumption to confirm with the client:** prices and promotions are
  known 28 days ahead. If not, the price features must be removed.

## 1. Problem

A retailer orders stock weeks ahead. Too little loses sales; too much ties up
cash and, for food, is thrown away. The task is to predict units sold per item,
per store, per day, for the next 28 days.

Three properties make this harder than a textbook time series:

1. **Scale.** 30,490 series over 1,941 days: about 59 million observations.
2. **Intermittency.** Most items sell zero units on most days, so percentage
   errors are undefined and averages are dominated by a few fast sellers.
3. **Known future drivers.** Prices, promotions, holidays and benefit-payment
   (SNAP) days move demand and are known in advance.

## 2. Data

**Source.** M5 Forecasting Accuracy competition (Kaggle), data from Walmart:
3,049 items, 10 stores in California, Texas and Wisconsin, from 2011-01-29 to
2016-05-22.

| File | Content | Size |
|---|---|---|
| `sales_train_evaluation.csv` | Units sold, one row per series, one column per day | 30,490 x 1,941 |
| `calendar.csv` | Dates, week ids, events, SNAP days per state | 1,969 days |
| `sell_prices.csv` | Weekly price per store and item | about 6.8M rows |

**Representation.** Sales are held as one series-by-day matrix (about 240 MB
as 32-bit floats) instead of a 59M-row table. Lags are array shifts. A long
table is built only for the days actually used in training.

**Checks on load.** Day columns match the calendar, no gaps in dates, no
missing or negative sales, no duplicate series.

**Treatment of pre-launch zeros.** Zeros before an item's first sale are not
demand. They are excluded from training rows, from rolling statistics and from
the error scale. The first-sale date is computed only from data before each
forecast origin.

## 3. Method

### 3.1 Forecasting design

A single global LightGBM model is trained across all series ("global"), and it
predicts each of the 28 days directly from information at least 28 days old
("direct"). The alternative, predicting one day and feeding it back 28 times,
compounds errors and makes leakage easy to introduce.

### 3.2 Features

| Group | Features | Uses information up to |
|---|---|---|
| Sales history | Lags 28, 35, 42, 49, 56; mean of the last 4 same weekdays; rolling mean over 7, 28, 56 days; rolling standard deviation and share of zero days over 28 | Target day minus 28 |
| Price | Price, price against its trailing 28-day mean, price against its highest price to date | Target day (assumed planned) |
| Calendar | Day of week, day of month, month, week of year, event type, SNAP day | Target day (known) |
| Identity | Item, department, category, store, state | Static |

### 3.3 Leakage controls

1. Sales after the forecast origin are overwritten with missing values before
   any feature is computed.
2. The feature builder refuses target days more than 28 days past the origin.
3. A test replaces all future sales with 9,999 and requires identical features.
4. The number of trees is chosen on the last 28 days of the training window,
   never on the test block.

### 3.4 Models

| Method | Purpose |
|---|---|
| Naive (last day repeated) | Floor |
| Seasonal naive (last week repeated) | Standard reference in forecasting |
| Weekday mean over 8 weeks | Smoothed seasonal reference |
| Moving average over 28 days | Level-only reference, strong on intermittent items |
| LightGBM, Tweedie loss | **Primary model**. Tweedie suits non-negative counts with many zeros |
| LightGBM, quantile loss at 0.90 | Upper demand level |
| Empirical 90th percentile of the last 56 days | Baseline for the quantile model |

After the number of trees is chosen, the model is refit on the whole training
window so the most recent month is used.

### 3.5 Evaluation

- **Rolling-origin backtest:** the last three 28-day blocks, each forecast
  from the data before it.
- **Headline metric: revenue-weighted RMSSE** at store-item level. Each series'
  squared error is divided by the squared error of a one-day naive forecast on
  its own history; series are weighted by revenue in the 28 days before the
  origin. This is the bottom level of the competition's metric. **It is not the
  official 12-level WRMSSE and cannot be compared with the leaderboard.**
- **Bias:** total forecast over total actual, minus 1. A model can have low
  error and still systematically under-order.
- **Uncertainty:** 95% interval on the relative improvement, from 500
  bootstrap resamples of series.
- **Quantile model:** coverage (share of actual days at or below the forecast,
  target 90%) and pinball loss, on the last fold.

## 4. Reproducibility

One command (`make run`), one config file, fixed seed 42. Result tables are
generated by code from `metrics.json`. The configuration used is copied next to
the outputs. Nine automated tests cover: alignment of sales, prices and
calendar; future-independence of features; lag and rolling values against hand
arithmetic; refusal of out-of-horizon targets; pre-launch handling; baselines;
RMSSE and quantile metrics against hand calculations; fold construction.

## 5. Threats to validity

| Threat | Status |
|---|---|
| Temporal leakage through features | Addressed: masking, horizon guard, test |
| Tuning on the test block | Addressed: tree count chosen inside the training window |
| One lucky split | Partly addressed: three folds, but all from the same season |
| Interval too narrow | Open: it reflects which series were sampled, not variation between time periods. Three folds are too few to estimate that |
| Sales are not demand | Open: when an item is out of stock, recorded sales are zero although demand existed. The model learns sales, so it under-forecasts items that often run out |
| Prices assumed known ahead | Open: confirm with the client; otherwise remove price features |
| Only the bottom level is scored | Open: store or category totals may behave differently; aggregate bias is reported as a partial check |
| No hyper-parameter search | Open: defaults are reasonable, not tuned |
| Training window truncated | Open: `train_days` limits history for memory; older seasonal patterns may be lost |

## 6. Code validation run (synthetic sample, not findings)

To prove the code runs without the real files, a generator produces 600 series
over 800 days (480,000 observations, 43.8% zeros) with the M5 file layout.
**Its demand patterns were invented by the author of this code, so accuracy on
it shows nothing about real retail demand.** Runtime about 42 seconds on 2 CPU
cores; each fold trained on about 295,000 rows.

| Method | WRMSSE (mean) | Fold 1 | Fold 2 | Fold 3 | MAE | Bias | Change vs seasonal naive (95% CI) |
|---|---|---|---|---|---|---|---|
| LightGBM (global, direct) | 0.795 | 0.764 | 0.812 | 0.809 | 1.395 | -4.0% | -29.8% (-31.1% to -28.4%) |
| Moving average (28 days) | 0.840 | 0.805 | 0.859 | 0.856 | 1.462 | -5.1% | -25.8% (-27.0% to -24.5%) |
| Weekday mean (8 weeks) | 0.847 | 0.810 | 0.868 | 0.863 | 1.465 | -8.0% | -25.2% (-26.4% to -23.9%) |
| Seasonal naive (last week) | 1.132 | 1.075 | 1.149 | 1.171 | 1.901 | -0.0% | reference |
| Naive (last day) | 1.193 | 1.180 | 1.169 | 1.231 | 2.136 | +24.7% | +5.4% (+1.9% to +8.7%) |

LightGBM against the best baseline (moving average): WRMSSE change -5.3%
(95% CI -6.2% to -4.5%).

Upper quantile, target coverage 90%, fold 3:

| Method | Coverage | Pinball loss |
|---|---|---|
| LightGBM quantile | 88.4% | 0.3989 |
| Empirical quantile (56 days) | 90.4% | 0.4355 |

What this run does confirm about the code:

- Every stage executes and the outputs are internally consistent: the ranking
  is the same in all three folds, and the forecast file has 600 x 28 rows.
- The report surfaces unflattering results as designed. The gap to the best
  baseline (5.3%) is far smaller than the gap to seasonal naive (29.8%). The
  model under-forecasts in total by 4.0%. The quantile model's coverage (88.4%)
  is slightly below target and below the simple baseline's, although its
  pinball loss is lower.

Figures from this run are in `reports/figures/`.

## 7. Results on the real data

**Not yet run.** After `make run` on the real files, paste `reports/results.md`
here and answer these questions from it:

1. Does LightGBM beat the best baseline, with the whole interval below zero?
2. Is the ranking the same in every fold?
3. Is total bias within a range the buyers accept (for example within 2%)? If
   the model under-forecasts, order quantities need a correction.
4. Is quantile coverage close to 90%? If it is below, stock set from `p90`
   will run out more often than planned.
5. Does error grow across the 28 days (`error_by_horizon.png`)? If it is flat,
   the 28-day-old inputs are the binding limit and a short-horizon model with
   fresher lags would help the first week.

## 8. Using the forecasts

`reports/forecast_next_28d.csv` holds `id, date, forecast, p90`.

- `forecast` supports planning totals: expected units by item, store or day.
- `p90` supports daily replenishment at a 90% in-stock target for that day.
- Daily `p90` values must not be summed into a multi-day stock level. The sum
  overstates the period's 90% level.

In production: re-run weekly with fresh sales, track realised error and bias
against this backtest, and retrain when they drift.

## 9. Next steps, in order of expected value

1. Run on the real files and complete Section 7.
2. Confirm whether prices and promotions are known 28 days ahead.
3. Quantile model for demand summed over the replenishment lead time, to
   give a correct order-up-to level.
4. Separate short-horizon model (lags of 7 days) for the first week.
5. Stock-out handling: flag likely out-of-stock days and exclude them from
   training targets.
6. Score all 12 aggregation levels to compare with published M5 results.
7. Hyper-parameter search inside the training window.

## References

- S. Makridakis, E. Spiliotis, V. Assimakopoulos. "M5 accuracy competition:
  Results, findings, and conclusions." International Journal of Forecasting,
  38(4), 2022.
- Dataset: <https://www.kaggle.com/competitions/m5-forecasting-accuracy>
- G. Ke et al. "LightGBM: A highly efficient gradient boosting decision tree."
  NeurIPS, 2017.
- R. J. Hyndman, A. B. Koehler. "Another look at measures of forecast
  accuracy." International Journal of Forecasting, 22(4), 2006.
