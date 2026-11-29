### Characteristics of NSW participants and the CPS comparison group

| Characteristic | NSW treated | NSW controls | CPS controls | SMD treated vs CPS |
|---|---|---|---|---|
| Age | 25.82 | 25.05 | 33.23 | -0.80 |
| Years of education | 10.35 | 10.09 | 12.03 | -0.68 |
| Black | 0.84 | 0.83 | 0.07 | 2.43 |
| Hispanic | 0.06 | 0.11 | 0.07 | -0.05 |
| Married | 0.19 | 0.15 | 0.71 | -1.23 |
| No high-school degree | 0.71 | 0.83 | 0.30 | 0.90 |
| Earnings 1974 ($) | 2,096 | 2,107 | 14,017 | -1.57 |
| Earnings 1975 ($) | 1,532 | 1,267 | 13,651 | -1.75 |

### Estimated effect of NSW on 1978 earnings (ATT, US$) using CPS controls; experimental benchmark $1,794

| Covariates | Common support trimming | Estimator | Estimate | Lower 95% | Upper 95% | Bias vs experiment |
|---|---|---|---|---|---|---|
| LaLonde covariates | no | Difference in means | -8,498 | -9,505 | -7,212 | -10,292 |
| LaLonde covariates | no | Regression adjustment | 699 | -329 | 2,176 | -1,095 |
| LaLonde covariates | no | Propensity score matching (1:1, caliper) | 2,011 | -42 | 3,172 | +216 |
| LaLonde covariates | no | Inverse probability weighting (ATT) | 503 | -603 | 2,061 | -1,291 |
| LaLonde covariates | no | Doubly robust (AIPW, ATT) | 1,245 | 58 | 2,795 | -550 |
| LaLonde covariates | no | Entropy balancing | 1,271 | 97 | 2,789 | -524 |
| LaLonde covariates | yes | Difference in means | 1,457 | 24 | 2,931 | -338 |
| LaLonde covariates | yes | Regression adjustment | 1,653 | 323 | 3,154 | -142 |
| LaLonde covariates | yes | Propensity score matching (1:1, caliper) | 1,881 | -185 | 3,928 | +86 |
| LaLonde covariates | yes | Inverse probability weighting (ATT) | 1,571 | 254 | 3,117 | -223 |
| LaLonde covariates | yes | Doubly robust (AIPW, ATT) | 1,693 | 321 | 3,151 | -102 |
| LaLonde covariates | yes | Entropy balancing | 1,681 | 362 | 3,192 | -113 |
| Dehejia-Wahba covariates | no | Difference in means | -8,498 | -9,480 | -7,260 | -10,292 |
| Dehejia-Wahba covariates | no | Regression adjustment | 1,402 | 100 | 2,867 | -393 |
| Dehejia-Wahba covariates | no | Propensity score matching (1:1, caliper) | 1,932 | -64 | 3,657 | +138 |
| Dehejia-Wahba covariates | no | Inverse probability weighting (ATT) | 1,009 | -528 | 2,770 | -786 |
| Dehejia-Wahba covariates | no | Doubly robust (AIPW, ATT) | 1,423 | -62 | 3,154 | -372 |
| Dehejia-Wahba covariates | no | Entropy balancing | 1,433 | -49 | 3,142 | -361 |
| Dehejia-Wahba covariates | yes | Difference in means | 1,839 | -37 | 3,517 | +45 |
| Dehejia-Wahba covariates | yes | Regression adjustment | 2,000 | 83 | 3,616 | +206 |
| Dehejia-Wahba covariates | yes | Propensity score matching (1:1, caliper) | 2,845 | 37 | 4,907 | +1,050 |
| Dehejia-Wahba covariates | yes | Inverse probability weighting (ATT) | 2,417 | 708 | 4,253 | +622 |
| Dehejia-Wahba covariates | yes | Doubly robust (AIPW, ATT) | 2,017 | 352 | 4,175 | +222 |
| Dehejia-Wahba covariates | yes | Entropy balancing | 2,027 | 305 | 4,163 | +232 |

_Trimming keeps observations with propensity score in [0.1, 0.9]. Percentile bootstrap (200 resamples, stratified by group, propensity score re-estimated)._

### Key quantities

| Quantity | Value |
|---|---|
| n_treated | 185 |
| n_exp_controls | 260 |
| n_cps | 15,992 |
| bench | 1,794 |
| bench_ci | 1,794 (95% CI 632 to 3,181) |
| bench_adj | 1,676 |
| max_smd | 2.4 |
| re75_tr | 1,532 |
| re75_cps | 13,651 |
| bench_trim_basic | 1,863 |
| bench_trim_basic_ci | 1,863 (95% CI 336 to 3,188) |
| n_bench_trim_basic | 342 |
| boot_fail_basic | 1 |
| bench_trim_dw | 2,479 |
| bench_trim_dw_ci | 2,479 (95% CI 1,111 to 4,428) |
| n_bench_trim_dw | 347 |
| pct_cps_low_ps | 92.0 |
| n_trim_treated | 138 |
| n_trim_controls | 236 |
| ps_median_tr | 0.43 |
| eb_imbalance | 5.9e-06 |
| boot_fail_dw | 5 |
| n_cover | 22 |
| n_est | 24 |
| naive_bn | -8,498 |
| naive_bn_ci | -8,498 (95% CI -9,505 to -7,212) |
| ols_bn | 699 |
| ols_bn_ci | 699 (95% CI -329 to 2,176) |
| psm_bn | 2,011 |
| psm_bn_ci | 2,011 (95% CI -42 to 3,172) |
| ipw_bn | 503 |
| ipw_bn_ci | 503 (95% CI -603 to 2,061) |
| aipw_bn | 1,245 |
| aipw_bn_ci | 1,245 (95% CI 58 to 2,795) |
| eb_bn | 1,271 |
| eb_bn_ci | 1,271 (95% CI 97 to 2,789) |
| naive_bt | 1,457 |
| naive_bt_ci | 1,457 (95% CI 24 to 2,931) |
| ols_bt | 1,653 |
| ols_bt_ci | 1,653 (95% CI 323 to 3,154) |
| psm_bt | 1,881 |
| psm_bt_ci | 1,881 (95% CI -185 to 3,928) |
| ipw_bt | 1,571 |
| ipw_bt_ci | 1,571 (95% CI 254 to 3,117) |
| aipw_bt | 1,693 |
| aipw_bt_ci | 1,693 (95% CI 321 to 3,151) |
| eb_bt | 1,681 |
| eb_bt_ci | 1,681 (95% CI 362 to 3,192) |
| naive_dn | -8,498 |
| naive_dn_ci | -8,498 (95% CI -9,480 to -7,260) |
| ols_dn | 1,402 |
| ols_dn_ci | 1,402 (95% CI 100 to 2,867) |
| psm_dn | 1,932 |
| psm_dn_ci | 1,932 (95% CI -64 to 3,657) |
| ipw_dn | 1,009 |
| ipw_dn_ci | 1,009 (95% CI -528 to 2,770) |
| aipw_dn | 1,423 |
| aipw_dn_ci | 1,423 (95% CI -62 to 3,154) |
| eb_dn | 1,433 |
| eb_dn_ci | 1,433 (95% CI -49 to 3,142) |
| naive_dt | 1,839 |
| naive_dt_ci | 1,839 (95% CI -37 to 3,517) |
| ols_dt | 2,000 |
| ols_dt_ci | 2,000 (95% CI 83 to 3,616) |
| psm_dt | 2,845 |
| psm_dt_ci | 2,845 (95% CI 37 to 4,907) |
| ipw_dt | 2,417 |
| ipw_dt_ci | 2,417 (95% CI 708 to 4,253) |
| aipw_dt | 2,017 |
| aipw_dt_ci | 2,017 (95% CI 352 to 4,175) |
| eb_dt | 2,027 |
| eb_dt_ci | 2,027 (95% CI 305 to 4,163) |
| mae_basic | 434 |
| mae_dw | 438 |
| range_dw_min | 1,009 |
| range_dw_max | 2,845 |
| runtime_min | 2.8 |
