### Food budget share regressions (share as a proportion)

| Model | Term | Coefficient | Lower 95% | Upper 95% |
|---|---|---|---|---|
| Working-Leser (linear in ln x) | ln total expenditure | -0.1540 | -0.1573 | -0.1506 |
| Working-Leser (linear in ln x) | ln household size | 0.1080 | 0.1037 | 0.1124 |
| Working-Leser (linear in ln x) | Age of head (per 10 years) | 0.0158 | 0.0146 | 0.0171 |
| Working-Leser (linear in ln x) | Female head | -0.0108 | -0.0166 | -0.0049 |
| Quadratic in ln x | ln total expenditure | -0.1598 | -0.1627 | -0.1569 |
| Quadratic in ln x | (ln total expenditure)^2 | -0.0173 | -0.0203 | -0.0143 |
| Quadratic in ln x | ln household size | 0.1059 | 0.1015 | 0.1102 |
| Quadratic in ln x | Age of head (per 10 years) | 0.0172 | 0.0159 | 0.0184 |
| Quadratic in ln x | Female head | -0.0067 | -0.0125 | -0.0009 |

_ln total expenditure centred at its median. Both models also include town-size indicators. HC1 robust CIs._

### Food share and expenditure elasticity along the expenditure distribution (quadratic model; household of four, age 50, male head, town size 4)

| Expenditure percentile | Predicted food share (%) | Expenditure elasticity of food |
|---|---|---|
| 10 | 53.5 | 0.77 |
| 25 | 46.1 | 0.69 |
| 50 | 38.8 | 0.59 |
| 75 | 31.8 | 0.45 |
| 90 | 25.2 | 0.26 |

### Engel equivalence scales implied by the Working-Leser model, compared with per-capita and OECD-modified scales

| Household size | Engel scale (relative to 2 persons) | Per-capita scale | OECD-modified (all adults) |
|---|---|---|---|
| 1 | 0.61 | 0.50 | 0.67 |
| 2 | 1.00 | 1.00 | 1.00 |
| 3 | 1.33 | 1.50 | 1.33 |
| 4 | 1.63 | 2.00 | 1.67 |
| 5 | 1.90 | 2.50 | 2.00 |
| 6 | 2.16 | 3.00 | 2.33 |

_The OECD-modified column treats every additional member as an adult (0.5), an upper bound for that scale._

### Key quantities

| Quantity | Value |
|---|---|
| n_raw | 23,972 |
| n | 23,911 |
| mean_share | 37.9 |
| share_p10 | 53 |
| share_p90 | 22 |
| median_size | 4 |
| r2_wl | 0.416 |
| r2_q | 0.423 |
| b_lnx | -15.40 |
| b_lnx_ci | -15.40 (95% CI -15.73 to -15.06) |
| b_size | 10.80 |
| b_size_ci | 10.80 (95% CI 10.37 to 11.24) |
| b_lnx2 | -1.73 |
| b_lnx2_ci | -1.73 (95% CI -2.03 to -1.43) |
| b_age | 1.58 |
| b_age_ci | 1.58 (95% CI 1.46 to 1.71) |
| b_woman | -1.08 |
| b_woman_ci | -1.08 (95% CI -1.66 to -0.49) |
| p_quad | 1.3e-29 |
| el_p10 | 0.77 |
| el_p50 | 0.59 |
| el_p90 | 0.26 |
| el_wl | 0.59 |
| el_wl_ci | 0.59 (95% CI 0.58 to 0.60) |
| rob_size | 10.75 |
| rob_size_ci | 10.75 (95% CI 10.32 to 11.18) |
| np_dev_lin | 2.8 |
| np_dev_quad | 1.1 |
| scale_four | 1.63 |
| scale_one | 0.61 |
| scale_elast | 0.70 |
| runtime_min | 0.2 |
