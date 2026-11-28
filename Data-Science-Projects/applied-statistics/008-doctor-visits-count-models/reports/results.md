### Fit of six count models: in-sample information criteria and person-grouped cross-validated log score

| Model | Parameters | Log-likelihood | AIC | BIC | CV log score per obs | CV score vs NB2 |
|---|---|---|---|---|---|---|
| Poisson | 18 | -59,970 | 119,977 | 120,119 | -2.9824 | -0.8621 (-0.9501 to -0.7856) |
| Negative binomial (NB2) | 19 | -42,756 | 85,549 | 85,700 | -2.1203 | +0.0000 (+0.0000 to +0.0000) |
| Zero-inflated Poisson | 36 | -53,548 | 107,167 | 107,452 | -2.6657 | -0.5454 (-0.6194 to -0.4786) |
| Zero-inflated NB2 | 37 | -42,459 | 84,991 | 85,284 | -2.1076 | +0.0127 (+0.0098 to +0.0160) |
| Hurdle NB2 | 37 | -42,260 | 84,593 | 84,886 | -2.0973 | +0.0230 (+0.0194 to +0.0270) |
| Latent class NB2 (2 classes) | 39 | -42,213 | 84,503 | 84,812 | -2.0954 | +0.0249 (+0.0205 to +0.0293) |

_5-fold cross-validation grouped by reconstructed person; interval from 300 cluster-bootstrap resamples of persons. Higher log score is better._

### Observed and expected frequencies of physician visits

| Visits | Observed | Poisson | Negative binomial (NB2) | Zero-inflated Poisson | Zero-inflated NB2 | Hurdle NB2 | Latent class NB2 (2 classes) |
|---|---|---|---|---|---|---|---|
| 0 | 6,308 | 2,162 | 6,419 | 6,306 | 6,651 | 6,309 | 6,303 |
| 1 | 3,815 | 3,901 | 3,857 | 1,307 | 3,452 | 4,068 | 4,043 |
| 2 | 2,795 | 4,231 | 2,580 | 2,230 | 2,504 | 2,575 | 2,694 |
| 3 | 1,884 | 3,545 | 1,804 | 2,648 | 1,837 | 1,772 | 1,830 |
| 4 | 1,345 | 2,519 | 1,298 | 2,466 | 1,359 | 1,270 | 1,271 |
| 5 | 968 | 1,600 | 953 | 1,927 | 1,014 | 935 | 906 |
| 6-7 | 1,220 | 1,479 | 1,248 | 2,154 | 1,338 | 1,232 | 1,160 |
| 8-10 | 901 | 571 | 976 | 927 | 1,034 | 974 | 906 |
| 11-15 | 558 | 152 | 648 | 203 | 654 | 654 | 633 |
| 16-20 | 187 | 20 | 226 | 16 | 208 | 227 | 239 |
| 21+ | 205 | 5 | 176 | 2 | 136 | 170 | 201 |

### Predicted annual physician visits under free care and 95% coinsurance, averaged over the sample

| Model | Mean visits, free care | Mean visits, 95% coinsurance | Change (%) | 95% CI (%) |
|---|---|---|---|---|
| Poisson | 3.16 | 2.55 | -19.2 | -33.1 to -4.3 |
| Negative binomial (NB2) | 3.25 | 2.51 | -23.0 | -34.5 to -7.6 |
| Zero-inflated Poisson | 3.13 | 2.57 | -18.0 | not computed |
| Zero-inflated NB2 | 3.06 | 2.56 | -16.4 | not computed |
| Hurdle NB2 | 3.13 | 2.58 | -17.6 | -30.4 to -1.6 |
| Latent class NB2 (2 classes) | 3.21 | 2.52 | -21.6 | not computed |

_Intervals from 100 cluster-bootstrap resamples of persons (computed for three models)._

### Selected coefficients of the hurdle NB2 model (zero part and truncated count part)

| Parameter | Estimate | SE |
|---|---|---|


### Key quantities

| Quantity | Value |
|---|---|
| n | 20,186 |
| n_persons | 7,160 |
| pct_size_3_5 | 62 |
| pct_zero | 31.2 |
| mean_y | 2.86 |
| var_y | 20.3 |
| max_y | 77 |
| best_bic | Latent class NB2 (2 classes) |
| lc_pi_low | 48 |
| lc_mean_low | 1.61 |
| lc_mean_high | 4.02 |
| best_cv | Latent class NB2 (2 classes) |
| cvdiff_pois | -0.8621 |
| cvdiff_pois_ci | -0.8621 (95% CI -0.9501 to -0.7856) |
| bic_pois | 120,119 |
| cv_pois | -2.9824 |
| cvdiff_nb | +0.0000 |
| cvdiff_nb_ci | +0.0000 (95% CI +0.0000 to +0.0000) |
| bic_nb | 85,700 |
| cv_nb | -2.1203 |
| cvdiff_zip | -0.5454 |
| cvdiff_zip_ci | -0.5454 (95% CI -0.6194 to -0.4786) |
| bic_zip | 107,452 |
| cv_zip | -2.6657 |
| cvdiff_zinb | +0.0127 |
| cvdiff_zinb_ci | +0.0127 (95% CI +0.0098 to +0.0160) |
| bic_zinb | 85,284 |
| cv_zinb | -2.1076 |
| cvdiff_hnb | +0.0230 |
| cvdiff_hnb_ci | +0.0230 (95% CI +0.0194 to +0.0270) |
| bic_hnb | 84,886 |
| cv_hnb | -2.0973 |
| cvdiff_lcnb | +0.0249 |
| cvdiff_lcnb_ci | +0.0249 (95% CI +0.0205 to +0.0293) |
| bic_lcnb | 84,812 |
| cv_lcnb | -2.0954 |
| vuong_hnb_zinb | 6.82 |
| vuong_lc_hnb | 1.58 |
| obs_zero | 6,308 |
| pois_zero | 2,162 |
| policy_min | -23.0 |
| policy_max | -16.4 |
| policy_pois | -19.2 |
| policy_pois_ci | -19.2 (95% CI -33.1 to -4.3) |
| policy_nb | -23.0 |
| policy_nb_ci | -23.0 (95% CI -34.5 to -7.6) |
| policy_hnb | -17.6 |
| policy_hnb_ci | -17.6 (95% CI -30.4 to -1.6) |
| n_boot_policy | 100 |
| runtime_min | 17.4 |
