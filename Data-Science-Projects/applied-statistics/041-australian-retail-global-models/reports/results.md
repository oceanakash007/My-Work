### Accuracy of 12-month-ahead retail turnover forecasts (148 series, 3 origins)

| Method | Mean MASE | Lower 95% | Upper 95% | Median MASE | Share of series-origins best |
|---|---|---|---|---|---|
| Seasonal naive | 0.672 | 0.638 | 0.706 | 0.578 |  |
| Damped ETS (local) | 0.554 | 0.523 | 0.586 | 0.459 | 36% |
| Airline SARIMA (local) | 0.545 | 0.518 | 0.573 | 0.476 | 31% |
| LightGBM (global) | 0.635 | 0.610 | 0.663 | 0.556 | 18% |
| Mean of ETS and LightGBM | 0.548 | 0.521 | 0.577 | 0.478 | 15% |

_MASE on log turnover scaled by in-sample seasonal naive error._

### Mean MASE by series size and volatility tercile

| Grouping | Group | Damped ETS (local) | Airline SARIMA (local) | LightGBM (global) | Global better (%) |
|---|---|---|---|---|---|
| Turnover size | Small | 0.673 | 0.649 | 0.730 | 41 |
| Turnover size | Medium | 0.564 | 0.550 | 0.630 | 35 |
| Turnover size | Large | 0.422 | 0.435 | 0.545 | 27 |
| Month-to-month volatility | Smooth | 0.443 | 0.462 | 0.512 | 35 |
| Month-to-month volatility | Medium noise | 0.571 | 0.539 | 0.613 | 39 |
| Month-to-month volatility | Noisy | 0.650 | 0.637 | 0.784 | 29 |

### Key quantities

| Quantity | Value |
|---|---|
| n_series | 148 |
| first | 2000-01 |
| last | 2018-12 |
| mase_snaive | 0.672 |
| mase_ets | 0.554 |
| mase_sarima | 0.545 |
| mase_gbm | 0.635 |
| mase_comb | 0.548 |
| diff_gbm_ets | +0.082 |
| diff_gbm_ets_ci | +0.082 (95% CI +0.055 to +0.109) |
| diff_comb_ets | -0.006 |
| diff_comb_ets_ci | -0.006 (95% CI -0.019 to +0.007) |
| diff_gbm_sarima | +0.090 |
| diff_gbm_sarima_ci | +0.090 (95% CI +0.068 to +0.112) |
| gbm_win_noisy | 29 |
| gbm_win_smooth | 35 |
| gbm_win_small | 41 |
| gbm_win_large | 27 |
| runtime_min | 3.2 |
