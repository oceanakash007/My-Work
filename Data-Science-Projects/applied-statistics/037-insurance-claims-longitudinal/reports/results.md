### Predicting period-3 claim counts for 40,000 policies

| Predictor | Poisson deviance | Mean log score | Gini | Share of period-3 claims in top 10% |
|---|---|---|---|---|
| Overall mean | 1.1961 | -0.7772 | -0.029 | 11% |
| Rating factors only (Poisson GLM) | 1.1906 | -0.7744 | 0.077 | 13% |
| Past claims only (mean of periods 1-2) | 1.2499 | -0.8040 | 0.564 | 56% |
| Credibility: rating factors + claim history | 0.6790 | -0.5055 | 0.577 | 56% |

_Log score: Poisson predictive except for credibility, which uses the negative binomial posterior predictive._

### Experience-rating factors for a policy with median expected claims (0.45 over two periods)

| Claims in periods 1-2 | Premium factor (credibility) | Observed period-3 frequency / expected | Policies |
|---|---|---|---|
| 0 | 0.31 | 0.45 | 31,397 |
| 1 | 1.86 | 1.57 | 5,256 |
| 2 | 3.40 | 3.40 | 1,637 |
| 3 | 4.95 | 5.12 | 669 |
| 5 | 8.04 | 9.08 | 209 |

### Key quantities

| Quantity | Value |
|---|---|
| n_pol | 40,000 |
| n_rec | 120,000 |
| mean_claims | 0.242 |
| pct_any | 14.3 |
| max_claims | 43 |
| corr12 | 0.71 |
| corr23 | 0.73 |
| disp | 3.5 |
| spearman | 0.41 |
| k | 0.202 |
| cv_frailty | 2.23 |
| z_typ | 0.69 |
| dev_mean | 1.1961 |
| ls_mean | -0.7772 |
| gini_mean | -0.029 |
| top_mean | 11 |
| dev_glm | 1.1906 |
| ls_glm | -0.7744 |
| gini_glm | 0.077 |
| top_glm | 13 |
| dev_past | 1.2499 |
| ls_past | -0.8040 |
| gini_past | 0.564 |
| top_past | 56 |
| dev_cred | 0.6790 |
| ls_cred | -0.5055 |
| gini_cred | 0.577 |
| top_cred | 56 |
| gini_gain | 0.500 |
| gini_gain_ci | 0.500 (95% CI 0.471 to 0.520) |
| bm0 | 0.31 |
| bm1 | 1.86 |
| bm2 | 3.40 |
| obs0 | 0.45 |
| obs1 | 1.57 |
| pct_claimfree | 78 |
| agecat1_rr | n/a |
| runtime_min | 0.0 |
