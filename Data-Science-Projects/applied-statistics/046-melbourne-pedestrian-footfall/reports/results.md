### Week-ahead accuracy of hourly footfall forecasts (4 sensors, 26 weekly origins, July-December 2016)

| Method | MAE (counts) | RMSE (counts) | MASE | MASE (ordinary days) | MASE (holiday-affected days) |
|---|---|---|---|---|---|
| Same hour last week | 145 | 390 | 1.079 | 0.905 | 3.498 |
| Mean of last 4 weeks | 129 | 337 | 0.962 | 0.815 | 3.010 |
| LightGBM (no holiday features) | 125 | 306 | 0.914 | 0.837 | 1.971 |
| LightGBM (global, with holidays) | 122 | 301 | 0.881 | 0.826 | 1.644 |

_Holiday-affected days: public holidays, days one week after a public holiday (when the weekly lag is a holiday), and 24 December to 2 January. MASE scales by each sensor's 2015 mean absolute week-on-week change._

### MASE by sensor

| Sensor | Mean hourly count | Hours | Same hour last week | Mean of last 4 weeks | LightGBM (no holiday features) | LightGBM (global, with holidays) |
|---|---|---|---|---|---|---|
| Birrarung Marr | 435 | 3,430 | 0.655 | 0.587 | 0.573 | 0.563 |
| Bourke Street Mall (North) | 1,428 | 4,342 | 1.437 | 1.246 | 1.279 | 1.270 |
| QV Market-Elizabeth St (West) | 544 | 4,342 | 1.060 | 0.900 | 0.894 | 0.880 |
| Southern Cross Station | 548 | 4,342 | 1.077 | 1.037 | 0.836 | 0.743 |

### Key quantities

| Quantity | Value |
|---|---|
| n_obs | 66,037 |
| n_sensors | 4 |
| pct_missing | 5.9 |
| missing_birrarung | 17.0 |
| missing_bourke | 6.4 |
| missing_qv | 0.1 |
| missing_southern | 0.0 |
| n_test | 16,456 |
| n_special_days | 12 |
| mae_sn | 145 |
| mase_sn | 1.079 |
| maseord_sn | 0.905 |
| masehol_sn | 3.498 |
| mae_mean | 129 |
| mase_mean | 0.962 |
| maseord_mean | 0.815 |
| masehol_mean | 3.010 |
| mae_gbmnh | 125 |
| mase_gbmnh | 0.914 |
| maseord_gbmnh | 0.837 |
| masehol_gbmnh | 1.971 |
| mae_gbm | 122 |
| mase_gbm | 0.881 |
| maseord_gbm | 0.826 |
| masehol_gbm | 1.644 |
| sens_gbm_birrarung | 0.563 |
| sens_sn_birrarung | 0.655 |
| sens_mean_birrarung | 0.587 |
| count_birrarung | 435 |
| sens_gbm_bourke | 1.270 |
| sens_sn_bourke | 1.437 |
| sens_mean_bourke | 1.246 |
| count_bourke | 1,428 |
| sens_gbm_qv | 0.880 |
| sens_sn_qv | 1.060 |
| sens_mean_qv | 0.900 |
| count_qv | 544 |
| sens_gbm_southern | 0.743 |
| sens_sn_southern | 1.077 |
| sens_mean_southern | 1.037 |
| count_southern | 548 |
| d_gbm_mean | -0.084 |
| d_gbm_mean_ci | -0.084 (95% CI -0.160 to -0.022) |
| d_gbm_gbmnh | -0.035 |
| d_gbm_gbmnh_ci | -0.035 (95% CI -0.066 to -0.007) |
| d_gbm_gbmnh_hol | -0.350 |
| d_gbm_gbmnh_hol_ci | -0.350 (95% CI -0.724 to -0.043) |
| d_mean_sn | -0.120 |
| d_mean_sn_ci | -0.120 (95% CI -0.187 to -0.060) |
| runtime_min | 1.1 |
