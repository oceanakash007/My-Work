### Prediction of the average daily rate for arrivals from 2017-05-01 (4,380 bookings), models trained on earlier arrivals

| Model | MAE (EUR) | Lower 95% | Upper 95% | RMSE (EUR) | MAPE (%) |
|---|---|---|---|---|---|
| Last year's rate for the date (rescaled) | 39.09 | 36.63 | 41.25 | 52.50 | 27.7 |
| Ridge (log rate; one-hot + seasonal splines) | 21.25 | 19.73 | 22.90 | 28.18 | 15.1 |
| LightGBM (booking-time features) | 18.58 | 16.98 | 20.11 | 25.38 | 13.1 |
| LightGBM + post-booking fields (leaky) | 18.35 | 16.79 | 19.79 | 25.06 | 12.9 |

_Intervals: bootstrap over arrival dates. Post-booking fields: assigned room type and number of booking changes, unknown when a quote is made._

### Permutation importance on the test set (booking-time LightGBM), top ten features

| Feature | Increase in MAE (EUR) |
|---|---|
| historical_adr | 25.98 |
| reserved_room_type | 7.75 |
| lead_time | 7.51 |
| agent | 6.60 |
| meal | 5.77 |
| market_segment | 2.36 |
| adults | 1.86 |
| children | 0.83 |
| doy | 0.73 |
| required_car_parking_spaces | 0.31 |

### Key quantities

| Quantity | Value |
|---|---|
| n | 15,402 |
| first | 2016-07-02 |
| last | 2017-08-31 |
| adr_med | 82 |
| adr_p90 | 206 |
| pct_upgraded | 20 |
| n_train | 11,022 |
| n_test | 4,380 |
| hist_ratio | 1.099 |
| mae_hist | 39.09 |
| mae_hist_ci | 39.09 (95% CI 36.63 to 41.25) |
| mape_hist | 27.7 |
| mae_ridge | 21.25 |
| mae_ridge_ci | 21.25 (95% CI 19.73 to 22.90) |
| mape_ridge | 15.1 |
| mae_gbm | 18.58 |
| mae_gbm_ci | 18.58 (95% CI 16.98 to 20.11) |
| mape_gbm | 13.1 |
| mae_leak | 18.35 |
| mae_leak_ci | 18.35 (95% CI 16.79 to 19.79) |
| mape_leak | 12.9 |
| diff_gbm_ridge | -2.67 |
| diff_gbm_ridge_ci | -2.67 (95% CI -3.40 to -1.99) |
| mae_random | 9.40 |
| mape_random | 9.3 |
| top_feat | historical_adr |
| top_feat_imp | 26.0 |
| second_feat | reserved_room_type |
| runtime_min | 0.2 |
