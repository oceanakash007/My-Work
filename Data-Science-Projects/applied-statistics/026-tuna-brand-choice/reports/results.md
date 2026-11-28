### Brand choice models (household-clustered standard errors)

| Model | Parameters | Log-likelihood | AIC | Price coefficient | Price SE | Loyalty coefficient | Holdout log score | Holdout hit rate | Notes |
|---|---|---|---|---|---|---|---|---|---|
| MNL: price only | 5 | -11,146 | 22,303 | -5.70 | 0.23 |  | -1.491 | 44.8% |  |
| MNL: price + loyalty | 6 | -6,184 | 12,380 | -6.59 | 0.21 | 2.99 | -1.095 | 56.2% |  |
| Nested logit (water/oil): price + loyalty | 8 | -6,164 | 12,344 | -6.13 | 0.21 | 2.79 | -1.087 | 56.6% | lambda water = 0.82, oil = 1.00 |

_Price in dollars per can. Holdout: last purchase of households with at least three purchases. Constants for each brand are included (reference: StarKist water)._

### Average price elasticities of choice shares from the nested logit model (row: share; column: price)

| Share of / price of | StarKist water | Chicken of the Sea water | Private label water | StarKist oil | Chicken of the Sea oil |
|---|---|---|---|---|---|
| StarKist water | -1.15 | 0.32 | 0.16 | 0.32 | 0.22 |
| Chicken of the Sea water | 0.76 | -1.67 | 0.18 | 0.37 | 0.31 |
| Private label water | 1.17 | 0.57 | -2.19 | 0.59 | 0.32 |
| StarKist oil | 0.73 | 0.38 | 0.18 | -1.48 | 0.22 |
| Chicken of the Sea oil | 0.89 | 0.56 | 0.17 | 0.41 | -1.80 |

### Key quantities

| Quantity | Value |
|---|---|
| n | 13,705 |
| n_hh | 3,093 |
| share_skw | 44.2 |
| price_skw | 69 |
| share_cosw | 16.3 |
| price_cosw | 75 |
| share_pw | 7.7 |
| price_pw | 63 |
| share_sko | 17.8 |
| price_sko | 73 |
| share_coso | 14.0 |
| price_coso | 70 |
| pct_repeat | 74 |
| n_train | 9,017 |
| n_test | 1,595 |
| lam_water | 0.82 |
| lam_oil | 1.00 |
| beta_p | -5.70 |
| beta_se_p | 0.23 |
| ll_p | -11,146 |
| hit_p | 44.8 |
| score_p | -1.491 |
| beta_pl | -6.59 |
| beta_se_pl | 0.21 |
| ll_pl | -6,184 |
| hit_pl | 56.2 |
| score_pl | -1.095 |
| beta_nl | -6.13 |
| beta_se_nl | 0.21 |
| ll_nl | -6,164 |
| hit_nl | 56.6 |
| score_nl | -1.087 |
| loyalty | 2.99 |
| loyalty_or | 19.8 |
| lr_nl | 40.2 |
| lr_nl_p | 1.8e-09 |
| hit_base | 8.0 |
| hm_stat | 145.1 |
| hm_p | 3.1e-32 |
| beta_restricted | -6.37 |
| own_mnl_skw | -1.12 |
| own_mnl_cosw | -1.69 |
| own_mnl_pw | -2.16 |
| own_mnl_sko | -1.47 |
| own_mnl_coso | -1.81 |
| own_nl_skw | -1.15 |
| own_nl_cosw | -1.67 |
| own_nl_pw | -2.19 |
| own_nl_sko | -1.48 |
| own_nl_coso | -1.80 |
| cross_nl_cosw_skw | 0.76 |
| cross_nl_sko_skw | 0.73 |
| cross_nl_pw_skw | 1.17 |
| runtime_min | 0.1 |
