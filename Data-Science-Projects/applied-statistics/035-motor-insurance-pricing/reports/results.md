### Out-of-sample risk ranking of pure-premium models (test set: 17,157 policies)

| Model | Gini | Lower 95% | Upper 95% | Predicted / observed losses | Top / bottom decile observed loss cost |
|---|---|---|---|---|---|
| GLM frequency x GLM severity | 0.082 | 0.020 | 0.145 | 1.02 | 2.1 |
| Tweedie GLM | 0.081 | 0.022 | 0.141 | 1.02 | 2.2 |
| LightGBM Tweedie | 0.070 | 0.009 | 0.129 | 0.89 | 1.1 |
| LightGBM frequency x GLM severity | 0.067 | 0.003 | 0.122 | 1.02 | 1.4 |

_Gini from the exposure-weighted ordered Lorenz curve of claim costs. Bootstrap over policies._

### Statistically significant frequency relativities from the Poisson GLM (training data)

| Factor level (vs reference) | Frequency relativity | 95% CI |
|---|---|---|
| veh_value_band=2.5-3.5 | 1.15 | 1.00 to 1.32 |
| veh_value_band=<1 | 0.86 | 0.77 to 0.96 |
| veh_body_g=COUPE | 1.42 | 1.08 to 1.87 |
| veh_body_g=UTE | 0.75 | 0.64 to 0.88 |
| agecat=1 | 1.28 | 1.14 to 1.44 |
| agecat=5 | 0.76 | 0.68 to 0.84 |
| agecat=6 | 0.79 | 0.69 to 0.90 |

_References: vehicle value $10,000-15,000, sedan, vehicle age 2, female, area C, driver age category 3. Only levels with p < 0.05 shown._

### Key quantities

| Quantity | Value |
|---|---|
| n | 67,856 |
| exposure | 31,801 |
| n_claims | 4,937 |
| freq | 0.155 |
| mean_sev | 1,887 |
| loss_cost | 293 |
| pct_claim | 6.8 |
| sev_p99 | 17,937 |
| sev_max | 55,922 |
| n_train | 50,699 |
| n_test | 17,157 |
| gini_glmfs | 0.082 |
| gini_glmfs_ci | 0.082 (95% CI 0.020 to 0.145) |
| ae_glmfs | 1.02 |
| gini_tweglm | 0.081 |
| gini_tweglm_ci | 0.081 (95% CI 0.022 to 0.141) |
| ae_tweglm | 1.02 |
| gini_gbm | 0.070 |
| gini_gbm_ci | 0.070 (95% CI 0.009 to 0.129) |
| ae_gbm | 0.89 |
| gini_gbmfs | 0.067 |
| gini_gbmfs_ci | 0.067 (95% CI 0.003 to 0.122) |
| ae_gbmfs | 1.02 |
| gini_diff | -0.011 |
| gini_diff_ci | -0.011 (95% CI -0.085 to +0.062) |
| dev_glm | 0.3652 |
| dev_gbm | 0.3648 |
| dev_null | 0.3660 |
| rel_age1 | 1.28 |
| rel_age6 | 0.79 |
| n_sig_rel | 7 |
| sev_n_sig | 4 |
| sev_n_par | 29 |
| runtime_min | 3.0 |
