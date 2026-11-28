**Synthetic sample - these numbers only show the code runs. They are not findings about New York demand.**

| Method | WAPE (mean) | Fold 1 | Fold 2 | Fold 3 | MAE | Bias | Change vs same hour last week (95% CI) |
|---|---|---|---|---|---|---|---|
| LightGBM (global, day-ahead) | 32.8% | 32.9% | 32.3% | 33.1% | 2.47 | -2.1% | -27.8% (-30.1% to -25.8%) |
| Same hour, mean of 4 weeks | 36.4% | 37.1% | 35.1% | 36.9% | 2.74 | -0.7% | -20.0% (-21.8% to -18.3%) |
| Same hour last week | 45.4% | 45.7% | 44.1% | 46.6% | 3.43 | -0.6% | reference |
| Same hour yesterday | 50.8% | 49.5% | 50.1% | 52.9% | 3.83 | -0.0% | +11.9% (+4.6% to +19.7%) |

3 folds of 14 days, test period 2024-05-20 to 2024-06-30, 40 zones. WAPE = sum of absolute errors / sum of pickups (lower is better). Bias = total forecast / total actual - 1. Change = relative WAPE difference (negative is better), interval from resampling the 42 test days.

LightGBM against the best baseline (Same hour, mean of 4 weeks): WAPE change -9.8% (95% CI -13.2% to -7.4%).

WAPE by zone size (all folds):

| Zones | Count | Mean pickups / hour | LightGBM | Same hour, mean of 4 weeks |
|---|---|---|---|---|
| Quiet third | 13 | 1.7 | 62.2% | 68.2% |
| Middle third | 13 | 4.7 | 40.3% | 45.0% |
| Busy third | 14 | 15.7 | 27.8% | 30.8% |

80% prediction interval, fold 3: 77.1% of zone-hours inside (11.3% below, 11.6% above), mean width 7.6 pickups.
