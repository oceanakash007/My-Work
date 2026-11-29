### Nested logistic models of reported Trump vote among white respondents (n = 29,815; all include state fixed effects)

| Model | Parameters | McFadden R2 | CV AUC | CV log loss | AIC |
|---|---|---|---|---|---|
| Demographics | 55 | 0.059 | 0.657 | 0.652 | 38,870 |
| + Religiosity | 56 | 0.147 | 0.748 | 0.591 | 35,248 |
| + Partisanship and ideology | 58 | 0.530 | 0.934 | 0.327 | 19,466 |
| + Racial attitudes | 60 | 0.580 | 0.947 | 0.292 | 17,405 |
| LightGBM (all predictors) |  |  | 0.955 | 0.269 |  |

_Cross-validated (CV) metrics from 5-fold stratified cross-validation. Each block adds variables to the previous model._

### Odds ratios and average marginal effects (AME, percentage points) from the full model

| Predictor | Unit | Odds ratio | 95% CI | AME (pp) |
|---|---|---|---|---|
| Age | 1 SD (15.85) | 1.30 | 1.24-1.35 | +2.3 |
| Woman | yes vs no | 0.96 | 0.89-1.04 | -0.4 |
| College degree | yes vs no | 0.50 | 0.46-0.55 | -6.2 |
| Household income | 1 SD (3.10) | 0.97 | 0.93-1.01 | -0.2 |
| Religiosity | 1 SD (0.95) | 1.31 | 1.25-1.37 | +2.4 |
| Partisanship (Republican) | 1 SD (2.22) | 4.88 | 4.63-5.15 | +13.6 |
| Ideology (conservative) | 1 SD (1.12) | 1.96 | 1.84-2.08 | +5.8 |
| Cognitive racism (latent) | 1 SD (0.82) | 2.62 | 2.49-2.77 | +8.3 |
| Empathetic racism (latent) | 1 SD (0.48) | 1.40 | 1.34-1.46 | +2.9 |

_Continuous predictors standardised; SDs on the original scales in parentheses. State fixed effects included._

### Key quantities

| Quantity | Value |
|---|---|
| n_all | 64,600 |
| pct_vote_missing | 30 |
| n_white_voters | 34,679 |
| pct_missing_attitudes | 0 |
| pct_missing_income | 11 |
| pct_missing_pid | 1 |
| pct_missing_ideo | 3 |
| trump_share_excluded | 54 |
| n_analysis | 29,815 |
| trump_share | 47 |
| n_states | 51 |
| auc_demo | 0.657 |
| rtwo_demo | 0.059 |
| auc_relig | 0.748 |
| rtwo_relig | 0.147 |
| auc_party | 0.934 |
| rtwo_party | 0.530 |
| auc_race | 0.947 |
| rtwo_race | 0.580 |
| auc_gbm | 0.955 |
| dauc_race | +0.013 |
| dauc_race_ci | +0.013 (95% CI +0.012 to +0.014) |
| dauc_logit_gbm | -0.008 |
| dauc_logit_gbm_ci | -0.008 (95% CI -0.009 to -0.007) |
| auc_race_nopid | 0.877 |
| or_age | 1.30 |
| ame_age | +2.3 |
| or_female | 0.96 |
| ame_female | -0.4 |
| or_collegeed | 0.50 |
| ame_collegeed | -6.2 |
| or_famincr | 0.97 |
| ame_famincr | -0.2 |
| or_lrelig | 1.31 |
| ame_lrelig | +2.4 |
| or_pid7na | 4.88 |
| ame_pid7na | +13.6 |
| or_ideo | 1.96 |
| ame_ideo | +5.8 |
| or_lcograc | 2.62 |
| ame_lcograc | +8.3 |
| or_lemprac | 1.40 |
| ame_lemprac | +2.9 |
| orcol_demo | 0.46 |
| amecol_demo | -18.0 |
| orcol_relig | 0.44 |
| amecol_relig | -16.8 |
| orcol_party | 0.47 |
| amecol_party | -7.7 |
| orcol_race | 0.50 |
| amecol_race | -6.2 |
| raw_college_gap | -19 |
| runtime_min | 0.4 |
