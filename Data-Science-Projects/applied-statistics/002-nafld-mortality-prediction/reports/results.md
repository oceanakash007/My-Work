### Baseline characteristics of people with NAFLD and their matched controls

| Characteristic | NAFLD | Matched controls |
|---|---|---|
| People | 3,514 | 14,004 |
| Age, median (IQR) | 52 (41-62) | 53 (43-63) |
| Male | 47.4% | 46.6% |
| BMI, median (IQR) | 33.0 (29.1-38.3) | 27.7 (24.4-32.0) |
| BMI missing | 14.9% | 31.7% |
| HDL mg/dl, median (IQR) | 44 (37-53) | 51 (42-64) |
| HDL missing | 18.0% | 49.0% |
| Diabetes | 28.2% | 9.9% |
| Hypertension | 44.3% | 24.7% |
| Dyslipidaemia | 71.3% | 43.8% |
| Cardiovascular disease | 23.8% | 14.8% |
| Follow-up, years, median | 5.9 | 5.9 |
| Deaths | 360 (10.2%) | 997 (7.1%) |

### Hazard ratio of death for NAFLD versus matched controls, stratified by matched set and pooled over 10 imputations

| Model | Hazard ratio | Lower 95% | Upper 95% |
|---|---|---|---|
| Matched (age, sex) | 1.61 | 1.41 | 1.84 |
| + BMI | 1.57 | 1.37 | 1.81 |
| + BMI, HDL, comorbidities | 1.37 | 1.18 | 1.59 |

### Discrimination for 10-year mortality on the held-out test set (95% intervals)

| Model | Harrell C | Uno C (10 y) | AUC (10 y) |
|---|---|---|---|
| M0: age, sex | 0.847 (0.824-0.867) | 0.847 (0.824-0.870) | 0.873 (0.846-0.900) |
| M1: + BMI, HDL, comorbidities | 0.863 (0.844-0.882) | 0.862 (0.839-0.885) | 0.888 (0.862-0.913) |
| M2: + NAFLD | 0.867 (0.848-0.886) | 0.863 (0.842-0.887) | 0.888 (0.862-0.914) |
| Random survival forest (M2 inputs) | 0.848 (0.824-0.868) | 0.847 (0.821-0.869) | 0.874 (0.848-0.898) |

_Test set of 5,252 people (464 deaths), disjoint matched sets from training. Intervals from 300 cluster-bootstrap resamples of matched sets._

### Overall accuracy and calibration for 10-year mortality on the held-out test set (95% intervals)

| Model | Brier (10 y) | O/E (10 y) | Calibration slope |
|---|---|---|---|
| M0: age, sex | 0.080 (0.069-0.091) | 1.233 (1.103-1.374) | 1.034 (0.977-1.100) |
| M1: + BMI, HDL, comorbidities | 0.075 (0.064-0.086) | 1.248 (1.115-1.386) | 1.012 (0.962-1.076) |
| M2: + NAFLD | 0.075 (0.064-0.086) | 1.249 (1.117-1.385) | 1.012 (0.959-1.077) |
| Random survival forest (M2 inputs) | 0.077 (0.066-0.089) | 1.243 (1.109-1.383) | 1.099 (1.027-1.180) |

_Test set of 5,252 people (464 deaths), disjoint matched sets from training. Intervals from 300 cluster-bootstrap resamples of matched sets._

### Incremental value: paired cluster-bootstrap differences on the test set

| Comparison | Measure | Difference | Lower 95% | Upper 95% |
|---|---|---|---|---|
| M1 vs M0 | Uno C | +0.0149 | +0.0057 | +0.0250 |
| M1 vs M0 | Brier | -0.0048 | -0.0075 | -0.0020 |
| M2 vs M1 | Uno C | +0.0012 | -0.0005 | +0.0033 |
| M2 vs M1 | Brier | -0.0001 | -0.0006 | +0.0004 |
| Random survival forest (M2 inputs) vs M2 | Uno C | -0.0166 | -0.0278 | -0.0068 |
| Random survival forest (M2 inputs) vs M2 | Brier | +0.0020 | -0.0003 | +0.0045 |

_Positive Uno C differences and negative Brier differences favour the first model._

### Sensitivity to the train/test partition: 20 repeated splits by matched set

| Quantity | Median | Minimum | Maximum |
|---|---|---|---|
| Uno C, M2 | 0.8417 | 0.8240 | 0.8661 |
| Uno C gain, M1 over M0 | 0.0179 | 0.0104 | 0.0257 |
| Uno C gain, M2 (NAFLD) over M1 | 0.0017 | -0.0007 | 0.0033 |
| O/E, M2 | 1.0107 | 0.9210 | 1.1016 |
| Calibration slope, M2 | 0.9997 | 0.9358 | 1.0456 |

### Hazard ratios in prediction model M2 (training set, single imputation)

| Term | HR | Lower 95% | Upper 95% |
|---|---|---|---|
| age10 | 1.98 | 1.79 | 2.18 |
| age10_sq | 1.06 | 1.03 | 1.09 |
| male | 1.21 | 1.05 | 1.40 |
| bmi5 | 0.90 | 0.84 | 0.97 |
| bmi5_sq | 1.05 | 1.04 | 1.07 |
| hdl10 | 0.94 | 0.89 | 1.00 |
| diabetes | 1.80 | 1.53 | 2.13 |
| htn | 1.01 | 0.86 | 1.19 |
| dyslipidemia | 0.67 | 0.57 | 0.80 |
| cvd | 2.01 | 1.72 | 2.35 |
| nafld | 1.32 | 1.12 | 1.55 |

### Key quantities

| Quantity | Value |
|---|---|
| chol_equals_hdl_pct | 100.0 |
| chol_hdl_pairs | 159,647 |
| sbp_implausible | 16 |
| sbp_records | 33,430 |
| n | 17,518 |
| n_nafld | 3,514 |
| n_controls | 14,004 |
| n_sets | 3,853 |
| deaths | 1,357 |
| bmi_missing_pct | 28.3 |
| hdl_missing_pct | 42.8 |
| median_fu_years | 5.9 |
| hr_matched | 1.61 |
| hr_matched_ci | 1.61 (95% CI 1.41 to 1.84) |
| hr_bmi | 1.57 |
| hr_bmi_ci | 1.57 (95% CI 1.37 to 1.81) |
| hr_full | 1.37 |
| hr_full_ci | 1.37 (95% CI 1.18 to 1.59) |
| logrank_p | 5.0e-09 |
| km10_nafld | 13.7 |
| km10_control | 10.3 |
| n_train | 12,266 |
| n_test | 5,252 |
| deaths_test | 464 |
| n_boot_ok | 300 |
| m0_harrell_c | 0.847 |
| m0_harrell_c_ci | 0.847 (95% CI 0.824 to 0.867) |
| m0_uno_c | 0.847 |
| m0_uno_c_ci | 0.847 (95% CI 0.824 to 0.870) |
| m0_auc_t | 0.873 |
| m0_auc_t_ci | 0.873 (95% CI 0.846 to 0.900) |
| m0_brier_t | 0.080 |
| m0_brier_t_ci | 0.080 (95% CI 0.069 to 0.091) |
| m0_oe_ratio | 1.233 |
| m0_oe_ratio_ci | 1.233 (95% CI 1.103 to 1.374) |
| m0_cal_slope | 1.034 |
| m0_cal_slope_ci | 1.034 (95% CI 0.977 to 1.100) |
| m1_harrell_c | 0.863 |
| m1_harrell_c_ci | 0.863 (95% CI 0.844 to 0.882) |
| m1_uno_c | 0.862 |
| m1_uno_c_ci | 0.862 (95% CI 0.839 to 0.885) |
| m1_auc_t | 0.888 |
| m1_auc_t_ci | 0.888 (95% CI 0.862 to 0.913) |
| m1_brier_t | 0.075 |
| m1_brier_t_ci | 0.075 (95% CI 0.064 to 0.086) |
| m1_oe_ratio | 1.248 |
| m1_oe_ratio_ci | 1.248 (95% CI 1.115 to 1.386) |
| m1_cal_slope | 1.012 |
| m1_cal_slope_ci | 1.012 (95% CI 0.962 to 1.076) |
| m2_harrell_c | 0.867 |
| m2_harrell_c_ci | 0.867 (95% CI 0.848 to 0.886) |
| m2_uno_c | 0.863 |
| m2_uno_c_ci | 0.863 (95% CI 0.842 to 0.887) |
| m2_auc_t | 0.888 |
| m2_auc_t_ci | 0.888 (95% CI 0.862 to 0.914) |
| m2_brier_t | 0.075 |
| m2_brier_t_ci | 0.075 (95% CI 0.064 to 0.086) |
| m2_oe_ratio | 1.249 |
| m2_oe_ratio_ci | 1.249 (95% CI 1.117 to 1.385) |
| m2_cal_slope | 1.012 |
| m2_cal_slope_ci | 1.012 (95% CI 0.959 to 1.077) |
| rsf_harrell_c | 0.848 |
| rsf_harrell_c_ci | 0.848 (95% CI 0.824 to 0.868) |
| rsf_uno_c | 0.847 |
| rsf_uno_c_ci | 0.847 (95% CI 0.821 to 0.869) |
| rsf_auc_t | 0.874 |
| rsf_auc_t_ci | 0.874 (95% CI 0.848 to 0.898) |
| rsf_brier_t | 0.077 |
| rsf_brier_t_ci | 0.077 (95% CI 0.066 to 0.089) |
| rsf_oe_ratio | 1.243 |
| rsf_oe_ratio_ci | 1.243 (95% CI 1.109 to 1.383) |
| rsf_cal_slope | 1.099 |
| rsf_cal_slope_ci | 1.099 (95% CI 1.027 to 1.180) |
| d_m1_vs_m0_uno_c | 0.015 |
| d_m1_vs_m0_uno_c_ci | 0.015 (95% CI 0.006 to 0.025) |
| d_m1_vs_m0_brier_t | -0.005 |
| d_m1_vs_m0_brier_t_ci | -0.005 (95% CI -0.008 to -0.002) |
| d_m2_vs_m1_uno_c | 0.001 |
| d_m2_vs_m1_uno_c_ci | 0.001 (95% CI -0.001 to 0.003) |
| d_m2_vs_m1_brier_t | -0.000 |
| d_m2_vs_m1_brier_t_ci | -0.000 (95% CI -0.001 to 0.000) |
| d_rsf_vs_m2_uno_c | -0.017 |
| d_rsf_vs_m2_uno_c_ci | -0.017 (95% CI -0.028 to -0.007) |
| d_rsf_vs_m2_brier_t | 0.002 |
| d_rsf_vs_m2_brier_t_ci | 0.002 (95% CI -0.000 to 0.004) |
| km10_train | 10.1 |
| km10_test | 13.1 |
| pred10_train_m2 | 10.3 |
| n_repeats | 20 |
| rep_oe_median | 1.01 |
| rep_oe_min | 0.92 |
| rep_oe_max | 1.10 |
| rep_dc_nafld_median | 0.0017 |
| rep_dc_nafld_max | 0.0033 |
| rep_dc_m1_median | 0.0179 |
| rep_dc_m1_min | 0.0104 |
| runtime_min | 8.1 |
