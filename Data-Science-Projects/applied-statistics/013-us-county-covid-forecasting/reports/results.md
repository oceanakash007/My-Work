### County-level two-week-ahead accuracy (3,221 counties, 257,631 forecasts)

| Model | MAE (log scale) | Lower 95% | Upper 95% | WAPE |
|---|---|---|---|---|
| Naive (last week) | 0.681 | 0.634 | 0.731 | 55.5% |
| Four-week mean | 0.839 | 0.773 | 0.915 | 75.4% |
| State-growth trend | 0.645 | 0.610 | 0.689 | 55.9% |
| LightGBM (global) | 0.648 | 0.605 | 0.698 | 52.4% |

_MAE on log(1 + weekly cases). WAPE on weekly case counts (dominated by large counties). Intervals: bootstrap over forecast weeks._

### MAE (log scale) by county size (quintiles of recent eight-week mean)

| County size quintile | Median weekly cases | Naive (last week) | Four-week mean | State-growth trend | LightGBM (global) |
|---|---|---|---|---|---|
| Smallest | 3 | 0.801 | 0.862 | 0.801 | 0.748 |
| 2 | 16 | 0.755 | 0.867 | 0.730 | 0.722 |
| 3 | 41 | 0.657 | 0.812 | 0.629 | 0.647 |
| 4 | 101 | 0.607 | 0.815 | 0.557 | 0.590 |
| Largest | 446 | 0.585 | 0.838 | 0.506 | 0.533 |

### MAE (log scale) and LightGBM interval coverage by pandemic period

| Period | Forecasts | Naive (last week) | Four-week mean | State-growth trend | LightGBM (global) | 80% coverage |
|---|---|---|---|---|---|---|
| Autumn-winter 2020/21 | 83,697 | 0.573 | 0.677 | 0.572 | 0.574 | 72% |
| Spring 2021 (vaccine roll-out) | 41,873 | 0.706 | 0.768 | 0.710 | 0.632 | 78% |
| Delta (Jul-Nov 2021) | 70,862 | 0.594 | 0.733 | 0.557 | 0.585 | 72% |
| Omicron (Dec 2021-May 2022) | 61,199 | 0.911 | 1.230 | 0.802 | 0.833 | 55% |

### Accuracy of state totals obtained by summing county forecasts (bottom-up)

| Model | State-level MAE (log scale) | State-level WAPE |
|---|---|---|
| Naive (last week) | 0.504 | 49.8% |
| Four-week mean | 0.725 | 70.8% |
| State-growth trend | 0.460 | 49.1% |
| LightGBM (global) | 0.475 | 45.6% |

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 2,502,832 |
| n_counties | 3,221 |
| n_states | 54 |
| n_county_weeks | 347,101 |
| total_cases_m | 82.1 |
| n_forecasts | 257,631 |
| n_origins | 10 |
| first_week | 2020-10-05 |
| last_week | 2022-04-11 |
| mae_naive | 0.681 |
| mae_naive_ci | 0.681 (95% CI 0.634 to 0.731) |
| wape_naive | 55.5 |
| mae_meanfour | 0.839 |
| mae_meanfour_ci | 0.839 (95% CI 0.773 to 0.915) |
| wape_meanfour | 75.4 |
| mae_stgrowth | 0.645 |
| mae_stgrowth_ci | 0.645 (95% CI 0.610 to 0.689) |
| wape_stgrowth | 55.9 |
| mae_gbm | 0.648 |
| mae_gbm_ci | 0.648 (95% CI 0.605 to 0.698) |
| wape_gbm | 52.4 |
| diff_meanfour | +0.158 |
| diff_meanfour_ci | +0.158 (95% CI +0.116 to +0.205) |
| diff_stgrowth | -0.036 |
| diff_stgrowth_ci | -0.036 (95% CI -0.064 to -0.008) |
| diff_gbm | -0.033 |
| diff_gbm_ci | -0.033 (95% CI -0.062 to -0.000) |
| diff_gbm_vs_trend | +0.003 |
| diff_gbm_vs_trend_ci | +0.003 (95% CI -0.028 to +0.035) |
| dm_gbm | -1.29 |
| dm_p_gbm | 0.200 |
| mae_gbm_small | 0.748 |
| mae_gbm_large | 0.533 |
| mae_naive_small | 0.801 |
| mae_naive_large | 0.585 |
| pct_irregular | 9.4 |
| mae_gbm_irregular | 0.774 |
| mae_gbm_regular | 0.635 |
| mae_mean_irregular | 0.853 |
| omicron_gbm | 0.833 |
| omicron_cov | 55 |
| best_period | Autumn-winter 2020/21 |
| best_period_gbm | 0.574 |
| coverage_80 | 68.6 |
| coverage_below | 17.8 |
| coverage_above | 13.6 |
| state_mae_naive | 0.504 |
| state_mae_meanfour | 0.725 |
| state_mae_stgrowth | 0.460 |
| state_mae_gbm | 0.475 |
| states_gbm_better | 41 |
| n_states_eval | 54 |
| worst_state | Florida |
| worst_state_skill | -16 |
| top_feature | ly_0 |
| top_feature_share | 67 |
| runtime_min | 2.3 |
