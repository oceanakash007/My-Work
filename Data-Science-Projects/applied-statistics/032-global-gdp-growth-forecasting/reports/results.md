### One-year-ahead GDP growth forecast accuracy (200 countries, 4,358 forecasts, 1991-2017)

| Model | MAE (pp) | Lower 95% | Upper 95% | Median AE (pp) | RMSE (pp) |
|---|---|---|---|---|---|
| Random walk (last year) | 3.09 | 2.80 | 3.39 | 1.80 | 5.52 |
| Country mean (expanding) | 3.15 | 2.92 | 3.38 | 2.08 | 5.42 |
| Country AR(1) | 2.85 | 2.62 | 3.11 | 1.84 | 5.07 |
| Pooled panel AR | 2.87 | 2.62 | 3.13 | 1.87 | 5.13 |
| Pooled LightGBM | 2.69 | 2.44 | 2.95 | 1.66 | 4.98 |
| Combination (mean of AR models and LightGBM) | 2.72 | 2.48 | 2.98 | 1.72 | 4.98 |

_Errors on actual (not winsorised) growth, in percentage points. Intervals: bootstrap over target years._

### MAE (pp) by pre-1990 growth volatility tercile

| Group | Countries | Random walk (last year) | Country mean (expanding) | Country AR(1) | Pooled panel AR | Pooled LightGBM | Combination (mean of AR models and LightGBM) |
|---|---|---|---|---|---|---|---|
| Low volatility | 55 | 2.31 | 2.30 | 2.07 | 2.12 | 2.00 | 2.00 |
| Medium | 52 | 3.45 | 3.63 | 3.22 | 3.28 | 3.02 | 3.08 |
| High volatility | 55 | 3.47 | 3.48 | 3.24 | 3.19 | 3.07 | 3.09 |

### Key quantities

| Quantity | Value |
|---|---|
| n_entities | 263 |
| n_countries | 217 |
| n_aggregates | 46 |
| pct_winsor | 1.8 |
| n_forecasts | 4,358 |
| n_fc_countries | 200 |
| first_target | 1991 |
| last_target | 2017 |
| mae_rw | 3.09 |
| mae_rw_ci | 3.09 (95% CI 2.80 to 3.39) |
| mdae_rw | 1.80 |
| mae_mean | 3.15 |
| mae_mean_ci | 3.15 (95% CI 2.92 to 3.38) |
| mdae_mean | 2.08 |
| mae_ar | 2.85 |
| mae_ar_ci | 2.85 (95% CI 2.62 to 3.11) |
| mdae_ar | 1.84 |
| mae_pooled | 2.87 |
| mae_pooled_ci | 2.87 (95% CI 2.62 to 3.13) |
| mdae_pooled | 1.87 |
| mae_gbm | 2.69 |
| mae_gbm_ci | 2.69 (95% CI 2.44 to 2.95) |
| mdae_gbm | 1.66 |
| mae_comb | 2.72 |
| mae_comb_ci | 2.72 (95% CI 2.48 to 2.98) |
| mdae_comb | 1.72 |
| dm_rw | -0.37 |
| dm_p_rw | 0.716 |
| diff_rw | -0.06 |
| diff_rw_ci | -0.06 (95% CI -0.25 to +0.15) |
| dm_ar | -6.08 |
| dm_p_ar | 0.000 |
| diff_ar | -0.30 |
| diff_ar_ci | -0.30 (95% CI -0.39 to -0.21) |
| dm_pooled | -4.89 |
| dm_p_pooled | 0.000 |
| diff_pooled | -0.28 |
| diff_pooled_ci | -0.28 (95% CI -0.37 to -0.16) |
| dm_gbm | -7.31 |
| dm_p_gbm | 0.000 |
| diff_gbm | -0.46 |
| diff_gbm_ci | -0.46 (95% CI -0.56 to -0.35) |
| dm_comb | -8.91 |
| dm_p_comb | 0.000 |
| diff_comb | -0.43 |
| diff_comb_ci | -0.43 (95% CI -0.52 to -0.34) |
| best | Pooled LightGBM |
| vol_low_comb | 2.00 |
| vol_high_comb | 3.09 |
| mae_2009_comb | 4.47 |
| mae_2009_mean | 4.88 |
| bias_2009 | 3.70 |
| runtime_min | 0.1 |
