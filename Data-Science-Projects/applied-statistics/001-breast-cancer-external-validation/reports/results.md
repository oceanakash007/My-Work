### Characteristics of the development and validation cohorts

| Characteristic | Rotterdam (development) | GBSG (validation) |
|---|---|---|
| Patients | 1,546 | 686 |
| RFS events within 7 years | 965 (62.4%) | 299 (43.6%) |
| Age, years, median (IQR) | 56 (46-66) | 53 (46-61) |
| Postmenopausal | 59.4% | 57.7% |
| Tumour size 20-50 mm | 50.6% | 66.0% |
| Tumour size >50 mm | 16.9% | 7.7% |
| Grade 3 | 76.1% | 23.5% |
| Positive nodes, median (IQR) | 4 (2-7) | 3 (1-7) |
| Progesterone receptor, fmol/l, median (IQR) | 38 (5-187) | 32 (7-132) |
| Oestrogen receptor, fmol/l, median (IQR) | 65 (13-196) | 36 (8-114) |
| Hormonal therapy | 21.9% | 35.9% |
| Follow-up, days, median (IQR) | 1376 (587-2557) | 1084 (568-1685) |

### Five-fold cross-validated concordance of ridge-penalised Cox models on the development cohort

| Ridge penalty | CV concordance |
|---|---|
| 0 | 0.6767 |
| 0.01 | 0.6768 |
| 0.05 | 0.6771 |
| 0.1 | 0.6773 |
| 0.5 | 0.6756 |

### Hazard ratios of the full Cox model fitted on the Rotterdam cohort

| Predictor | Hazard ratio | Lower 95% | Upper 95% | p |
|---|---|---|---|---|
| Age (per 10 years above 55) | 0.97 | 0.89 | 1.06 | 0.523 |
| Age squared | 1.06 | 1.02 | 1.10 | <0.001 |
| Postmenopausal | 1.37 | 1.08 | 1.74 | 0.009 |
| Size 20-50 mm (vs <=20) | 1.23 | 1.05 | 1.44 | 0.010 |
| Size >50 mm (vs <=20) | 1.59 | 1.31 | 1.94 | <0.001 |
| Grade 3 | 1.29 | 1.09 | 1.51 | 0.002 |
| log(positive nodes) | 1.57 | 1.46 | 1.69 | <0.001 |
| log(1 + PgR) | 0.97 | 0.94 | 1.01 | 0.131 |
| log(1 + ER) | 0.96 | 0.92 | 1.00 | 0.027 |
| Hormonal therapy | 0.70 | 0.60 | 0.83 | <0.001 |

### External validation on GBSG: discrimination (95% bootstrap intervals)

| Model | Harrell C | Uno C (5 y) | AUC (5 y) |
|---|---|---|---|
| Nodes only (Cox) | 0.645 (0.616-0.676) | 0.644 (0.614-0.674) | 0.671 (0.622-0.721) |
| Cox (full) | 0.688 (0.659-0.717) | 0.688 (0.659-0.717) | 0.743 (0.691-0.789) |
| Ridge Cox | 0.688 (0.660-0.717) | 0.688 (0.659-0.717) | 0.742 (0.691-0.788) |
| Random survival forest | 0.683 (0.657-0.711) | 0.682 (0.656-0.711) | 0.728 (0.674-0.777) |

_Intervals from 500 bootstrap resamples of validation patients._

### External validation on GBSG: overall accuracy and calibration (95% bootstrap intervals)

| Model | Brier (5 y) | IBS (1-5 y) | O/E (5 y) | Calibration slope |
|---|---|---|---|---|
| Nodes only (Cox) | 0.131 (0.120-0.142) | 0.151 (0.142-0.161) | 0.928 (0.850-1.011) | 1.022 (0.814-1.253) |
| Cox (full) | 0.131 (0.119-0.142) | 0.144 (0.134-0.156) | 1.045 (0.955-1.136) | 1.106 (0.916-1.321) |
| Ridge Cox | 0.130 (0.118-0.140) | 0.145 (0.135-0.156) | 1.026 (0.938-1.116) | 1.272 (1.061-1.517) |
| Random survival forest | 0.128 (0.117-0.140) | 0.143 (0.133-0.153) | 0.999 (0.915-1.085) | 1.201 (0.979-1.465) |

_O/E: Kaplan-Meier observed 5-year risk divided by mean predicted risk (ideal 1). Calibration slope: Cox regression of the outcome on the model's linear predictor (ideal 1). IBS: integrated Brier score._

### Paired bootstrap differences against the full Cox model on GBSG

| Model | Measure | Difference vs full Cox | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Nodes only (Cox) | Uno C | -0.044 | -0.064 | -0.026 |
| Nodes only (Cox) | IBS | +0.007 | +0.003 | +0.011 |
| Ridge Cox | Uno C | -0.000 | -0.002 | +0.002 |
| Ridge Cox | IBS | +0.001 | -0.000 | +0.001 |
| Random survival forest | Uno C | -0.006 | -0.018 | +0.008 |
| Random survival forest | IBS | -0.002 | -0.005 | +0.002 |

_Positive differences in Uno C favour the comparator; negative differences in IBS favour the comparator._

### Calibration by risk quintile on GBSG: Cox (full)

| group | n | predicted | observed | obs_low | obs_high |
|---|---|---|---|---|---|
| 1 | 138 | 0.266 | 0.255 | 0.178 | 0.357 |
| 2 | 137 | 0.362 | 0.427 | 0.335 | 0.532 |
| 3 | 137 | 0.457 | 0.456 | 0.363 | 0.560 |
| 4 | 137 | 0.581 | 0.641 | 0.534 | 0.747 |
| 5 | 137 | 0.769 | 0.775 | 0.683 | 0.856 |

### Calibration by risk quintile on GBSG: Random survival forest

| group | n | predicted | observed | obs_low | obs_high |
|---|---|---|---|---|---|
| 1 | 138 | 0.286 | 0.298 | 0.215 | 0.404 |
| 2 | 137 | 0.395 | 0.412 | 0.323 | 0.515 |
| 3 | 137 | 0.487 | 0.455 | 0.361 | 0.560 |
| 4 | 137 | 0.619 | 0.604 | 0.500 | 0.710 |
| 5 | 137 | 0.761 | 0.785 | 0.694 | 0.865 |

### Key quantities

| Quantity | Value |
|---|---|
| ridge_penalty | 0.1 |
| internal_c_apparent | 0.682 |
| internal_c_optimism | 0.004 |
| internal_c_corrected | 0.678 |
| n_boot_valid | 500 |
| val_nodes_only_cox_harrell_c | 0.645 |
| val_nodes_only_cox_harrell_c_ci | 0.645 (95% CI 0.616 to 0.676) |
| val_nodes_only_cox_uno_c | 0.644 |
| val_nodes_only_cox_uno_c_ci | 0.644 (95% CI 0.614 to 0.674) |
| val_nodes_only_cox_auc_t | 0.671 |
| val_nodes_only_cox_auc_t_ci | 0.671 (95% CI 0.622 to 0.721) |
| val_nodes_only_cox_brier_t | 0.131 |
| val_nodes_only_cox_brier_t_ci | 0.131 (95% CI 0.120 to 0.142) |
| val_nodes_only_cox_ibs | 0.151 |
| val_nodes_only_cox_ibs_ci | 0.151 (95% CI 0.142 to 0.161) |
| val_nodes_only_cox_oe_ratio | 0.928 |
| val_nodes_only_cox_oe_ratio_ci | 0.928 (95% CI 0.850 to 1.011) |
| val_nodes_only_cox_cal_slope | 1.022 |
| val_nodes_only_cox_cal_slope_ci | 1.022 (95% CI 0.814 to 1.253) |
| val_cox_full_harrell_c | 0.688 |
| val_cox_full_harrell_c_ci | 0.688 (95% CI 0.659 to 0.717) |
| val_cox_full_uno_c | 0.688 |
| val_cox_full_uno_c_ci | 0.688 (95% CI 0.659 to 0.717) |
| val_cox_full_auc_t | 0.743 |
| val_cox_full_auc_t_ci | 0.743 (95% CI 0.691 to 0.789) |
| val_cox_full_brier_t | 0.131 |
| val_cox_full_brier_t_ci | 0.131 (95% CI 0.119 to 0.142) |
| val_cox_full_ibs | 0.144 |
| val_cox_full_ibs_ci | 0.144 (95% CI 0.134 to 0.156) |
| val_cox_full_oe_ratio | 1.045 |
| val_cox_full_oe_ratio_ci | 1.045 (95% CI 0.955 to 1.136) |
| val_cox_full_cal_slope | 1.106 |
| val_cox_full_cal_slope_ci | 1.106 (95% CI 0.916 to 1.321) |
| val_ridge_cox_harrell_c | 0.688 |
| val_ridge_cox_harrell_c_ci | 0.688 (95% CI 0.660 to 0.717) |
| val_ridge_cox_uno_c | 0.688 |
| val_ridge_cox_uno_c_ci | 0.688 (95% CI 0.659 to 0.717) |
| val_ridge_cox_auc_t | 0.742 |
| val_ridge_cox_auc_t_ci | 0.742 (95% CI 0.691 to 0.788) |
| val_ridge_cox_brier_t | 0.130 |
| val_ridge_cox_brier_t_ci | 0.130 (95% CI 0.118 to 0.140) |
| val_ridge_cox_ibs | 0.145 |
| val_ridge_cox_ibs_ci | 0.145 (95% CI 0.135 to 0.156) |
| val_ridge_cox_oe_ratio | 1.026 |
| val_ridge_cox_oe_ratio_ci | 1.026 (95% CI 0.938 to 1.116) |
| val_ridge_cox_cal_slope | 1.272 |
| val_ridge_cox_cal_slope_ci | 1.272 (95% CI 1.061 to 1.517) |
| val_random_survival_forest_harrell_c | 0.683 |
| val_random_survival_forest_harrell_c_ci | 0.683 (95% CI 0.657 to 0.711) |
| val_random_survival_forest_uno_c | 0.682 |
| val_random_survival_forest_uno_c_ci | 0.682 (95% CI 0.656 to 0.711) |
| val_random_survival_forest_auc_t | 0.728 |
| val_random_survival_forest_auc_t_ci | 0.728 (95% CI 0.674 to 0.777) |
| val_random_survival_forest_brier_t | 0.128 |
| val_random_survival_forest_brier_t_ci | 0.128 (95% CI 0.117 to 0.140) |
| val_random_survival_forest_ibs | 0.143 |
| val_random_survival_forest_ibs_ci | 0.143 (95% CI 0.133 to 0.153) |
| val_random_survival_forest_oe_ratio | 0.999 |
| val_random_survival_forest_oe_ratio_ci | 0.999 (95% CI 0.915 to 1.085) |
| val_random_survival_forest_cal_slope | 1.201 |
| val_random_survival_forest_cal_slope_ci | 1.201 (95% CI 0.979 to 1.465) |
| diff_nodes_uno_c | -0.044 |
| diff_nodes_uno_c_ci | -0.044 (95% CI -0.064 to -0.026) |
| diff_nodes_ibs | 0.007 |
| diff_nodes_ibs_ci | 0.007 (95% CI 0.003 to 0.011) |
| diff_ridge_uno_c | -0.000 |
| diff_ridge_uno_c_ci | -0.000 (95% CI -0.002 to 0.002) |
| diff_ridge_ibs | 0.001 |
| diff_ridge_ibs_ci | 0.001 (95% CI -0.000 to 0.001) |
| diff_random_uno_c | -0.006 |
| diff_random_uno_c_ci | -0.006 (95% CI -0.018 to 0.008) |
| diff_random_ibs | -0.002 |
| diff_random_ibs_ci | -0.002 (95% CI -0.005 to 0.002) |
| val_observed_risk | 0.508 |
| val_observed_risk_ci | 0.508 (95% CI 0.464 to 0.554) |
| dev_observed_risk | 0.560 |
| n_dev | 1,546 |
| n_val | 686 |
| events_dev | 965 |
| events_val | 299 |
| epp | 96 |
| nb_cox_20 | 0.385 |
| nb_all_20 | 0.385 |
| nb_rsf_20 | 0.383 |
| nb_cox_30 | 0.302 |
| nb_all_30 | 0.298 |
| nb_rsf_30 | 0.313 |
| nb_cox_40 | 0.219 |
| nb_all_40 | 0.181 |
| nb_rsf_40 | 0.223 |
| runtime_min | 2.7 |
