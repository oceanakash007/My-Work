# Day-ahead ride-hailing demand by zone, New York City

**Technical report, version 1.0**

## Summary

This project forecasts how many pickups each taxi zone will see in each hour
of the next day, so that driver supply can be planned ahead.

- **What is established:** the full pipeline (ingestion of trip files,
  features, baselines, model, backtest, prediction interval, forecast file,
  dashboard) runs end to end and passes 13 tests, including hand-checked
  ingestion counts and a test that the most recent 23 hours cannot influence a
  forecast.
- **What is not yet established:** any accuracy figure on the real TLC data.
  The code has only been run on synthetic trips. Section 6 shows that run as
  proof the code works; Section 7 is where the real results go.
- **Main limitation to tell a client:** the data records trips that happened,
  not requests. Where riders gave up because no car came, demand is
  under-counted and the model inherits that.

## 1. Problem

A ride-hailing operator decides each evening where drivers should be the next
day. Input: historical trip records. Output: expected pickups per zone per
hour for the next 24 hours, with a range.

Three properties shape the design:

1. **Volume.** Trip files hold tens of millions of rows per month. The
   forecasting target, however, is a small table of counts.
2. **Strong, regular cycles.** Hour of day and day of week explain most
   demand, so simple "same hour last week" rules are hard to beat.
3. **Uneven zones.** A few zones carry most trips; many zones see a handful
   per hour, where relative error is large whatever the method.

## 2. Data

**Source.** NYC Taxi and Limousine Commission trip records: monthly parquet
files, published about two months in arrears, for yellow taxis, green taxis,
for-hire vehicles and high-volume for-hire vehicles (Uber, Lyft). One trip
type is analysed at a time.

| Field used | Meaning |
|---|---|
| Pickup timestamp | `tpep_pickup_datetime` (yellow) or `pickup_datetime` (for-hire) |
| `PULocationID` | Pickup taxi zone |

**Reduction.** Each file is streamed in batches of two columns and reduced to
(zone, hour, trips). The result is a zones-by-hours matrix; one year of all
zones is about 2.3 million cells.

**Cleaning rules, each counted and reported.**

1. Drop rows with a missing pickup time or zone.
2. Drop rows whose pickup time falls outside the file's month.
3. Exclude zones 264 and 265 (unknown or outside the city).
4. Optionally exclude zones below a minimum average volume.
5. Refuse to run if a month is missing, because a gap would silently become
   a month of zero demand.

## 3. Method

### 3.1 Forecasting design

One global LightGBM model with a Poisson objective is trained across all
zones. It predicts each hour directly from information at least 24 hours old.
Forecasts are therefore valid when issued at midnight for the whole next day,
and no forecast is fed back in as an input.

During a 14-day test block the model is not refit, but its inputs roll
forward: the forecast for day 5 uses actual counts up to day 4, as it would in
operation.

### 3.2 Features

| Group | Features | Uses information up to |
|---|---|---|
| Recent counts | Same hour 1 and 2 days ago, 1 and 2 weeks ago; mean of the same hour over 4 weeks | Target hour minus 24 |
| Level and volatility | Mean of the last day and last week of known counts; standard deviation over the week; ratio of day to week | Target hour minus 24 |
| Calendar | Hour, day of week, hour of week, weekend, US federal holiday | Known in advance |
| Identity | Zone | Static |

Weather and event schedules are not used. They are the most likely source of
further gains and are listed under next steps.

### 3.3 Leakage controls

1. Counts after the last known hour are overwritten with missing values
   before features are computed.
2. The feature builder refuses targets more than 24 hours past the data.
3. A test rewrites the 23 hours before a target and requires identical
   features for it.
4. The number of trees is chosen on the last 14 days of the training window,
   never on the test block.

### 3.4 Models

| Method | Purpose |
|---|---|
| Same hour yesterday | Floor |
| Same hour last week | Standard seasonal reference |
| Same hour, mean of 4 weeks | Smoothed seasonal reference |
| LightGBM, Poisson loss | **Primary model** |
| LightGBM, quantile loss at 0.10 and 0.90 | 80% prediction interval |

### 3.5 Evaluation

- **Rolling-origin backtest:** the last three 14-day blocks.
- **Headline metric: WAPE**, the sum of absolute errors divided by the sum of
  pickups. It stays defined when a zone-hour has zero pickups, where
  percentage errors are not.
- **Bias:** total forecast over total actual, minus 1.
- **By zone size:** WAPE for the quiet, middle and busy thirds of zones.
- **Uncertainty:** 95% interval on the relative WAPE change, from 1,000
  bootstrap resamples of whole test days. Hours within a day are correlated,
  so resampling zone-hours would give intervals that are too narrow.
- **Interval quality:** share of zone-hours inside, below and above the 80%
  interval, on the last fold.

## 4. Reproducibility

One command (`make run`), one config file, fixed seed 42. Result tables are
generated by code. The configuration used is copied next to the outputs.
Thirteen automated tests cover: ingestion counts by hand including dirty
rows and the cache; for-hire column names; refusal of a missing month; the
synthetic round trip; future-independence of features; feature values and the
holiday flag by hand; the 24-hour limit on future forecasts; baselines;
metrics; the day-block bootstrap; fold construction; and the dashboard file.

## 5. Threats to validity

| Threat | Status |
|---|---|
| Temporal leakage through features | Addressed: 24-hour rule, masking, test |
| Tuning on the test block | Addressed: tree count chosen inside the training window |
| Correlated errors overstating confidence | Addressed: days are the resampling unit |
| One lucky split | Partly addressed: three blocks, but consecutive and in one season |
| Served trips are not demand | Open: unmet requests are invisible, so busy periods are under-counted |
| Regime changes | Open: fare rules, congestion pricing (2025), strikes and pandemics shift levels; a model trained across a change needs care |
| Daylight-saving hours | Open: one missing and one doubled hour per year are left as recorded |
| No weather or events | Open: the largest errors are likely on unusual days |
| Quiet zones | Open: relative error is high where counts are small; consider merging neighbours |
| Summed interval for the city total | Open: the dashboard's city band adds zone bounds and is wider than a true city interval |
| No hyper-parameter search | Open: defaults are reasonable, not tuned |

## 6. Code validation run (synthetic sample, not findings)

To prove the code runs without the real files, a generator writes six monthly
trip files in the yellow-taxi layout: 1,280,413 rows, of which 6,354 are
deliberately dirty and were dropped, leaving 1,270,882 trips in 40 zones over
4,368 hours. **Its demand patterns were invented by the author of this code,
so accuracy on it shows nothing about real New York demand.** Runtime about
72 seconds on 2 CPU cores.

| Method | WAPE (mean) | Fold 1 | Fold 2 | Fold 3 | MAE | Bias | Change vs same hour last week (95% CI) |
|---|---|---|---|---|---|---|---|
| LightGBM (global, day-ahead) | 32.8% | 32.9% | 32.3% | 33.1% | 2.47 | -2.1% | -27.8% (-30.1% to -25.8%) |
| Same hour, mean of 4 weeks | 36.4% | 37.1% | 35.1% | 36.9% | 2.74 | -0.7% | -20.0% (-21.8% to -18.3%) |
| Same hour last week | 45.4% | 45.7% | 44.1% | 46.6% | 3.43 | -0.6% | reference |
| Same hour yesterday | 50.8% | 49.5% | 50.1% | 52.9% | 3.83 | -0.0% | +11.9% (+4.6% to +19.7%) |

LightGBM against the best baseline (same hour, mean of 4 weeks): WAPE change
-9.8% (95% CI -13.2% to -7.4%), from 42 test days.

| Zones | Count | Mean pickups / hour | LightGBM | Same hour, mean of 4 weeks |
|---|---|---|---|---|
| Quiet third | 13 | 1.7 | 62.2% | 68.2% |
| Middle third | 13 | 4.7 | 40.3% | 45.0% |
| Busy third | 14 | 15.7 | 27.8% | 30.8% |

80% prediction interval, fold 3: 77.1% of zone-hours inside (11.3% below,
11.6% above).

What this run does confirm about the code:

- Ingestion accounting is exact: rows read minus rows dropped, minus the
  unknown-zone rows, equals the trips the generator wrote.
- The ranking of methods is the same in all three folds.
- The report surfaces unflattering results as designed. The gain over the
  best baseline (9.8%) is about a third of the gain over the weekly reference
  (27.8%). The model under-forecasts in total by 2.1%, more than any baseline.
  Interval coverage (77.1%) is slightly below its 80% target. Error in quiet
  zones is about twice that in busy zones.

Figures and the dashboard from this run are in `reports/`.

## 7. Results on the real data

**Not yet run.** After `make run` on real files, paste `reports/results.md`
here and answer these questions from it:

1. How many rows were dropped at ingestion, and is that share small enough to
   ignore?
2. Does LightGBM beat the best baseline, with the whole interval below zero?
3. Is the ranking the same in every fold?
4. Is total bias small enough for planning? A persistent under-forecast means
   too few drivers.
5. Is interval coverage close to 80%, and balanced between below and above?
6. Which hours of the day carry the largest error (`error_by_hour.png`)?
7. How much worse are quiet zones, and should they be merged or served by the
   baseline?

## 8. Using the outputs

- `forecast_next_24h.csv`: expected pickups and the 80% range per zone and
  hour for the day after the data ends. Because files arrive about two months
  late, the public data supports method validation, not live operation. A
  live system needs the operator's own trip feed in the same format.
- `dashboard.html`: one file, opens offline. It shows the last test block:
  headline error against the best baseline, bias, interval coverage, an
  hourly chart per zone with hover values, and a table of zones.

In production: run nightly on the operator's feed, compare each day's error
with this backtest, and retrain monthly or when error drifts.

## 9. Next steps, in order of expected value

1. Run on real files and complete Section 7.
2. Add weather forecasts and a calendar of large events.
3. Short-horizon model (1 to 3 hours ahead) with fresher inputs for
   intraday repositioning.
4. A proper city-total interval, and merging of quiet zones.
5. Conformal calibration of the interval if coverage misses its target.
6. Hyper-parameter search inside the training window.

## References

- NYC Taxi and Limousine Commission. TLC Trip Record Data.
  <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
- G. Ke et al. "LightGBM: A highly efficient gradient boosting decision tree."
  NeurIPS, 2017.
- R. J. Hyndman, G. Athanasopoulos. "Forecasting: Principles and Practice",
  3rd edition, 2021. <https://otexts.com/fpp3/>
- R. Koenker, G. Bassett. "Regression quantiles." Econometrica, 46(1), 1978.
