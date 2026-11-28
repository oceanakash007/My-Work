### Day-ahead probabilistic forecast accuracy for 2014 (17,518 half-hours; 10 hot days)

| Model | Quantile score | Quantile score (hot days) | MAE of median | Coverage 50% (%) | Coverage 90% (%) | Coverage 90% hot (%) | Width 90% (GW) |
|---|---|---|---|---|---|---|---|
| Seasonal naive + empirical | 0.1393 | 0.7139 | 0.343 | 50.8 | 90.4 | 32.7 | 1.593 |
| Quantile regression (actual temp.) | 0.0771 | 0.1608 | 0.208 | 48.4 | 89.3 | 69.6 | 0.829 |
| LightGBM quantile (actual temp.) | 0.0511 | 0.1670 | 0.131 | 39.9 | 78.8 | 56.5 | 0.470 |
| Quantile regression (persistence temp.) | 0.0961 | 0.4175 | 0.260 | 48.4 | 89.3 | 63.7 | 1.024 |
| LightGBM quantile (persistence temp.) | 0.0819 | 0.5250 | 0.211 | 38.0 | 75.9 | 25.6 | 0.589 |

_Quantile score: pinball loss in GW averaged over 19 quantile levels (0.05 to 0.95); lower is better. Hot days: daily maximum temperature at least 35 degrees C. 'Actual temp.' uses observed temperature (an oracle weather forecast); 'persistence temp.' uses the previous day's temperature._

### Key quantities

| Quantity | Value |
|---|---|
| n_obs | 52,608 |
| first | 31 December 2011 |
| last | 31 December 2014 |
| mean_demand | 4.67 |
| max_demand | 9.35 |
| n_train | 34,754 |
| n_test | 17,518 |
| train_max_demand | 8.90 |
| train_max_temp | 40.6 |
| test_max_demand | 9.35 |
| n_hot_days | 10 |
| qs_snaive | 0.1393 |
| qshot_snaive | 0.7139 |
| mae_snaive | 0.343 |
| cov_snaive | 90.4 |
| covhot_snaive | 32.7 |
| covfifty_snaive | 50.8 |
| qs_qra | 0.0771 |
| qshot_qra | 0.1608 |
| mae_qra | 0.208 |
| cov_qra | 89.3 |
| covhot_qra | 69.6 |
| covfifty_qra | 48.4 |
| qs_qrp | 0.0961 |
| qshot_qrp | 0.4175 |
| mae_qrp | 0.260 |
| cov_qrp | 89.3 |
| covhot_qrp | 63.7 |
| covfifty_qrp | 48.4 |
| qs_gbma | 0.0511 |
| qshot_gbma | 0.1670 |
| mae_gbma | 0.131 |
| cov_gbma | 78.8 |
| covhot_gbma | 56.5 |
| covfifty_gbma | 39.9 |
| qs_gbmp | 0.0819 |
| qshot_gbmp | 0.5250 |
| mae_gbmp | 0.211 |
| cov_gbmp | 75.9 |
| covhot_gbmp | 25.6 |
| covfifty_gbmp | 38.0 |
| skill_qra | 45 |
| skill_qrp | 31 |
| skill_gbma | 63 |
| skill_gbmp | 41 |
| d_gbma_qra | -0.0261 |
| d_gbma_qra_ci | -0.0261 (95% CI -0.0299 to -0.0224) |
| d_gbmp_qrp | -0.0143 |
| d_gbmp_qrp_ci | -0.0143 (95% CI -0.0190 to -0.0093) |
| d_gbmp_gbma | +0.0308 |
| d_gbmp_gbma_ci | +0.0308 (95% CI +0.0238 to +0.0390) |
| pct_weather_cost | 60 |
| pct_weather_cost_hot | 214 |
| peak_day | 16 January 2014 |
| peak_tmax | 43.2 |
| runtime_min | 8.5 |
