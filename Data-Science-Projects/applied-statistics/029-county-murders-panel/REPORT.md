# Report · 029 County murders and executions

| Model | β (murders/10k per execution) | 95% CI |
|---|---|---|
| Pooled OLS | 0.228 | 0.166, 0.289 |
| FE, county clusters | −0.061 | −0.114, −0.008 |
| FE, state clusters | −0.061 | −0.101, −0.022 (wild bootstrap p = 0.113) |
| FE, state executions | −0.010 | −0.016, −0.004 |
| First differences | 0.009 | −0.052, 0.070 |
| Poisson FE | −5.2% per execution | −6.9, −3.4 |
| Placebo lead | −0.015 | −0.066, 0.036 |

Interpretation: sign and significance depend on specification; conventional
clustered SEs overstate precision with few treated clusters.
