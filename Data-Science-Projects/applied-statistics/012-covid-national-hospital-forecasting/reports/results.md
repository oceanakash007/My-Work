### Two-week-ahead forecast accuracy across 31 countries (2,586 forecasts)

| Model | MAE (log scale) | Lower 95% | Upper 95% | WAPE | Median relative error |
|---|---|---|---|---|---|
| Naive (last week) | 0.299 | 0.284 | 0.314 | 26.2% | 23.0% |
| Damped trend | 0.248 | 0.232 | 0.263 | 22.2% | 16.9% |
| Ridge (global) | 0.216 | 0.204 | 0.228 | 18.5% | 15.4% |
| LightGBM (global) | 0.189 | 0.179 | 0.200 | 15.0% | 13.0% |

_MAE on log(1 + occupancy per million); intervals from a bootstrap over forecast weeks (all countries in a week resampled together)._

### MAE (log scale) by epidemic phase at the forecast target

| Phase | Forecasts | Naive (last week) | Damped trend | Ridge (global) | LightGBM (global) |
|---|---|---|---|---|---|
| Rising (> +22% in 2 weeks) | 727 | 0.492 | 0.380 | 0.257 | 0.229 |
| Stable | 1169 | 0.098 | 0.127 | 0.152 | 0.140 |
| Falling (> -18% in 2 weeks) | 690 | 0.435 | 0.314 | 0.281 | 0.229 |

### Key quantities

| Quantity | Value |
|---|---|
| n_countries | 31 |
| countries | Australia, Austria, Belgium, Canada, Croatia, Cyprus, Czechia, Denmark, Estonia, Finland, France, Israel, Italy, Liechtenstein, Lithuania, Luxembourg, Malaysia, Netherlands, Norway, Poland, Portugal, Romania, Serbia, Slovakia, Slovenia, South Africa, Spain, Sweden, Switzerland, United Kingdom, United States |
| n_rows | 5,010 |
| n_forecasts | 2,586 |
| n_origins | 23 |
| first_week | 2021-07-05 |
| last_week | 2023-04-03 |
| mae_naive | 0.299 |
| mae_naive_ci | 0.299 (95% CI 0.284 to 0.314) |
| wape_naive | 26.2 |
| mae_trend | 0.248 |
| mae_trend_ci | 0.248 (95% CI 0.232 to 0.263) |
| wape_trend | 22.2 |
| mae_ridge | 0.216 |
| mae_ridge_ci | 0.216 (95% CI 0.204 to 0.228) |
| wape_ridge | 18.5 |
| mae_gbm | 0.189 |
| mae_gbm_ci | 0.189 (95% CI 0.179 to 0.200) |
| wape_gbm | 15.0 |
| diff_gbm | -0.110 |
| diff_gbm_ci | -0.110 (95% CI -0.124 to -0.096) |
| dm_gbm | -10.53 |
| dm_p_gbm | 0.000 |
| diff_ridge | -0.083 |
| diff_ridge_ci | -0.083 (95% CI -0.096 to -0.068) |
| dm_ridge | -7.94 |
| dm_p_ridge | 0.000 |
| diff_trend | -0.051 |
| diff_trend_ci | -0.051 (95% CI -0.061 to -0.038) |
| dm_trend | -6.17 |
| dm_p_trend | 0.000 |
| rising_naive | 0.492 |
| rising_gbm | 0.229 |
| stable_naive | 0.098 |
| stable_gbm | 0.140 |
| pct_rising | 28 |
| coverage_80 | 71.2 |
| coverage_below | 15.4 |
| coverage_above | 13.5 |
| coverage_rising | 66 |
| coverage_stable | 80 |
| coverage_falling | 62 |
| countries_gbm_better | 31 |
| skill_median | 40 |
| runtime_min | 0.3 |
