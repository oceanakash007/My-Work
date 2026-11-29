**Synthetic sample - these numbers only show the code runs. They are not findings about retail demand.**

| Method | WRMSSE (mean) | Fold 1 | Fold 2 | Fold 3 | MAE | Bias | Change vs seasonal naive (95% CI) |
|---|---|---|---|---|---|---|---|
| LightGBM (global, direct) | 0.795 | 0.764 | 0.812 | 0.809 | 1.395 | -4.0% | -29.8% (-31.1% to -28.4%) |
| Moving average (28 days) | 0.840 | 0.805 | 0.859 | 0.856 | 1.462 | -5.1% | -25.8% (-27.0% to -24.5%) |
| Weekday mean (8 weeks) | 0.847 | 0.810 | 0.868 | 0.863 | 1.465 | -8.0% | -25.2% (-26.4% to -23.9%) |
| Seasonal naive (last week) | 1.132 | 1.075 | 1.149 | 1.171 | 1.901 | -0.0% | reference |
| Naive (last day) | 1.193 | 1.180 | 1.169 | 1.231 | 2.136 | +24.7% | +5.4% (+1.9% to +8.7%) |

3 folds of 28 days, test periods 2013-01-14 to 2013-04-07. WRMSSE = revenue-weighted RMSSE at store-item level (lower is better; not the official 12-level M5 score). Bias = total forecast / total actual - 1. Change = relative WRMSSE difference to seasonal naive (negative is better), interval from resampling series.

LightGBM against the best baseline (Moving average (28 days)): WRMSSE change -5.3% (95% CI -6.2% to -4.5%).

Upper quantile (target coverage 90%), fold 3 only:

| Method | Coverage | Pinball loss |
|---|---|---|
| LightGBM quantile | 88.4% | 0.3989 |
| Empirical quantile (56 days) | 90.4% | 0.4355 |
