### Hedonic log-price model: price premium of each grade relative to the lowest grade, holding carat fixed

| Attribute | Level (vs worst) | Price premium (%) | 95% CI |
|---|---|---|---|
| Cut | Good | 8.9 | 7.6 to 10.3 |
| Cut | Very Good | 12.6 | 11.3 to 14.0 |
| Cut | Premium | 15.1 | 13.7 to 16.5 |
| Cut | Ideal | 17.6 | 16.2 to 19.0 |
| Color | I | 15.1 | 14.1 to 16.2 |
| Color | H | 30.1 | 29.0 to 31.2 |
| Color | G | 42.4 | 41.2 to 43.5 |
| Color | F | 51.9 | 50.6 to 53.1 |
| Color | E | 58.1 | 56.8 to 59.4 |
| Color | D | 67.2 | 65.7 to 68.8 |
| Clarity | SI2 | 51.6 | 48.3 to 55.0 |
| Clarity | SI1 | 78.9 | 75.0 to 82.8 |
| Clarity | VS2 | 108.2 | 103.7 to 112.8 |
| Clarity | VS1 | 122.6 | 117.8 to 127.6 |
| Clarity | VVS2 | 155.5 | 149.8 to 161.3 |
| Clarity | VVS1 | 173.0 | 166.9 to 179.3 |
| Clarity | IF | 201.2 | 194.0 to 208.5 |

_OLS of log price on log carat (elasticity 1.89) and grade indicators; HC1 CIs; R2 = 0.983._

### 90% prediction intervals for price on the test set (13,242 diamonds)

| Method | Coverage | Median width ($) | Median relative width | Worst carat-band coverage |
|---|---|---|---|---|
| Hedonic OLS, normal theory | 90.0% | 1,086 | 55% | 83.4% |
| Hedonic OLS, split conformal | 89.9% | 1,085 | 55% | 83.4% |
| LightGBM, split conformal | 89.8% | 659 | 31% | 76.2% |
| LightGBM, normalised conformal | 89.7% | 664 | 29% | 79.4% |
| LightGBM quantiles (uncalibrated) | 80.6% | 549 | 26% | 68.4% |
| LightGBM quantiles + CQR | 89.5% | 680 | 32% | 82.1% |

_Intervals constructed for log price and exponentiated. Calibration set used only for conformal methods. Carat bands: <0.5, 0.5-1, 1-1.5, 1.5-2, 2+._

### Coverage of 90% intervals by carat band

| Method | Coverage, <0.5 ct | Coverage, 0.5-1 ct | Coverage, 1-1.5 ct | Coverage, 1.5-2 ct | Coverage, 2+ ct |
|---|---|---|---|---|---|
| Hedonic OLS, normal theory | 86% | 95% | 90% | 92% | 83% |
| Hedonic OLS, split conformal | 86% | 95% | 90% | 92% | 83% |
| LightGBM, split conformal | 92% | 90% | 88% | 85% | 76% |
| LightGBM, normalised conformal | 90% | 92% | 89% | 85% | 79% |
| LightGBM quantiles (uncalibrated) | 79% | 83% | 82% | 76% | 68% |
| LightGBM quantiles + CQR | 91% | 90% | 89% | 86% | 82% |

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 53,940 |
| n_bad_dims | 23 |
| n_dup | 146 |
| n | 53,772 |
| price_med | 2,401 |
| price_max | 18,823 |
| n_train | 27,051 |
| n_cal | 13,479 |
| n_test | 13,242 |
| hed_r2 | 0.983 |
| elast_carat | 1.885 |
| elast_carat_ci | 1.885 (95% CI 1.882 to 1.889) |
| prem_if | 201 |
| prem_d | 67 |
| prem_ideal | 18 |
| r2drop_cut | 0.001 |
| r2drop_color | 0.016 |
| r2drop_clarity | 0.033 |
| r2_carat_only | 0.934 |
| rmse_hed | 0.134 |
| mape_hed | 10.4 |
| rmse_gbm | 0.087 |
| mape_gbm | 6.3 |
| cov_normal | 90.0 |
| w_normal | 1,086 |
| rw_normal | 55 |
| worst_normal | 83.4 |
| cov_hedsc | 89.9 |
| w_hedsc | 1,085 |
| rw_hedsc | 55 |
| worst_hedsc | 83.4 |
| cov_gbmsc | 89.8 |
| w_gbmsc | 659 |
| rw_gbmsc | 31 |
| worst_gbmsc | 76.2 |
| cov_gbmnc | 89.7 |
| w_gbmnc | 664 |
| rw_gbmnc | 29 |
| worst_gbmnc | 79.4 |
| cov_qraw | 80.6 |
| w_qraw | 549 |
| rw_qraw | 26 |
| worst_qraw | 68.4 |
| cov_cqr | 89.5 |
| w_cqr | 680 |
| rw_cqr | 32 |
| worst_cqr | 82.1 |
| runtime_min | 0.2 |
