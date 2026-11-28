### Forecast accuracy over 145 series and 3 origins (12-month horizon)

| Method | Mean MASE | Lower 95% | Upper 95% | Median MASE | Mean rank (5 methods) | MASE h=1-3 | MASE h=10-12 |
|---|---|---|---|---|---|---|---|
| Seasonal naive | 0.739 | 0.700 | 0.783 | 0.691 |  | 0.772 | 0.701 |
| Damped ETS | 0.392 | 0.367 | 0.422 | 0.336 | 3.09 | 0.230 | 0.506 |
| Airline SARIMA | 0.324 | 0.300 | 0.349 | 0.247 | 2.44 | 0.190 | 0.439 |
| Theta | 0.512 | 0.484 | 0.545 | 0.423 | 4.05 | 0.312 | 0.648 |
| Mean (ETS, SARIMA, Theta) | 0.372 | 0.347 | 0.397 | 0.304 | 2.61 | 0.226 | 0.473 |
| Median (ETS, SARIMA, Theta) | 0.384 | 0.360 | 0.412 | 0.324 | 2.81 | 0.225 | 0.490 |
| Selection (best at previous origin) | 0.356 | 0.331 | 0.382 | 0.292 |  | 0.210 | 0.471 |

_MASE scaled by in-sample seasonal naive MAE on the log scale. Rank among damped ETS, SARIMA, Theta, mean and median combinations. Intervals: bootstrap over series-origins._

### Key quantities

| Quantity | Value |
|---|---|
| n_series | 145 |
| first | 1995-01 |
| last | 2019-09 |
| n_forecasts | 435 |
| mase_snaive | 0.739 |
| mdmase_snaive | 0.691 |
| mase_ets | 0.392 |
| mdmase_ets | 0.336 |
| mase_sarima | 0.324 |
| mdmase_sarima | 0.247 |
| mase_theta | 0.512 |
| mdmase_theta | 0.423 |
| mase_mean | 0.372 |
| mdmase_mean | 0.304 |
| mase_median | 0.384 |
| mdmase_median | 0.324 |
| mase_select | 0.356 |
| mdmase_select | 0.292 |
| best_ind | Airline SARIMA |
| comb_vs_best | +0.048 |
| comb_vs_best_ci | +0.048 (95% CI +0.031 to +0.065) |
| pct_comb_beats_best | 39 |
| pct_comb_beats_worst | 100 |
| comb_tail_p90 | 0.74 |
| best_tail_p90 | 0.72 |
| runtime_min | 3.3 |
