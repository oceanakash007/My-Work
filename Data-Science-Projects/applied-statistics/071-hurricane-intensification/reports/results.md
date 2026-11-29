### 24-hour intensity-change forecasts for 4,593 test cases (2013-2024)

| Model | MAE (kt) | RMSE (kt) | Bias (kt) | MAE when RI (kt) |
|---|---|---|---|---|
| Persistence (no change) | 11.41 | 16.56 | +0.95 | 38.1 |
| Trend persistence (last 24 h) | 11.50 | 17.24 | +1.90 | 29.1 |
| Linear regression | 10.49 | 14.68 | +0.61 | 35.0 |
| LightGBM | 8.77 | 12.46 | -0.68 | 26.9 |

_Trend persistence: half of the previous 24-hour change. Models trained on 1975-2012._

### Rapid intensification (>= 30 kt in 24 h) probability forecasts

| Model | Brier score | Brier skill (%) | AUC | Detected at P>=0.3 (%) | False alarms at P>=0.3 (%) |
|---|---|---|---|---|---|
| Climatology | 0.0405 | 0 | 0.50 | 0 | 0 |
| Logistic regression | 0.0379 | 6 | 0.82 | 5 | 69 |
| LightGBM | 0.0363 | 10 | 0.86 | 16 | 61 |

### Key quantities

| Quantity | Value |
|---|---|
| n_storms | 631 |
| n_cases | 14,753 |
| n_test | 4,593 |
| n_test_storms | 191 |
| pct_ri | 4.2 |
| n_ri | 194 |
| mae_pers | 11.41 |
| maeri_pers | 38.1 |
| mae_trend | 11.50 |
| maeri_trend | 29.1 |
| mae_lin | 10.49 |
| maeri_lin | 35.0 |
| mae_gbm | 8.77 |
| maeri_gbm | 26.9 |
| d_gbm_lin | -1.72 |
| d_gbm_lin_ci | -1.72 (95% CI -2.16 to -1.23) |
| skill_gbm | 23 |
| auc_lr | 0.82 |
| bss_lr | 6 |
| pod_lr | 5 |
| far_lr | 69 |
| auc_gbm | 0.86 |
| bss_gbm | 10 |
| pod_gbm | 16 |
| far_gbm | 61 |
| top_feature | long |
| second_feature | lat |
| runtime_min | 0.1 |
