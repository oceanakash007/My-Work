### Association of executions with the county murder rate (murders per 10,000)

| Model | Executions (t-1) | SE | Lower 95% | Upper 95% | n | Inference |
|---|---|---|---|---|---|---|
| Pooled OLS | 0.228 | 0.031 | 0.166 | 0.289 | 32,952 | clustered by county |
| County and year fixed effects | -0.061 | 0.027 | -0.114 | -0.008 | 32,952 | clustered by county |
| County and year fixed effects | -0.061 | 0.020 | -0.101 | -0.022 | 32,952 | clustered by state |
| Fixed effects: state executions (t-1) | -0.010 | 0.003 | -0.016 | -0.004 | 32,952 | clustered by state |
| First differences | 0.009 | 0.031 | -0.052 | 0.070 | 30,755 | clustered by state |
| Poisson fixed effects (murder counts) | -0.053 | 0.009 | -0.072 | -0.035 | 31,725 | clustered by county; log rate ratio |
| Fixed effects with lead (placebo: executions t+1) | -0.015 | 0.026 | -0.066 | 0.036 | 32,952 | clustered by state; coefficient on lead |

_Controls: age structure, percent Black and male, log real income per capita, unemployment insurance and income maintenance per capita, log density; fixed-effects models include county and year effects. The Poisson row reports a log rate ratio per execution._

### Key quantities

| Quantity | Value |
|---|---|
| n | 32,952 |
| n_counties | 2,197 |
| n_states | 46 |
| n_exec_years | 205 |
| total_execs | 256 |
| n_exec_counties | 134 |
| n_exec_states | 24 |
| mean_rate | 0.51 |
| pooled | 0.228 |
| pooled_ci | 0.228 (95% CI 0.166 to 0.289) |
| fe_county | -0.061 |
| fe_county_ci | -0.061 (95% CI -0.114 to -0.008) |
| fe_state | -0.061 |
| fe_state_ci | -0.061 (95% CI -0.101 to -0.022) |
| p_wild | 0.113 |
| t_state | -3.13 |
| p_county | 0.023 |
| fe_stateexec | -0.010 |
| fe_stateexec_ci | -0.010 (95% CI -0.016 to -0.004) |
| fd | 0.009 |
| fd_ci | 0.009 (95% CI -0.052 to 0.070) |
| ppml_rr | -5.2 |
| ppml_rr_ci | -5.2 (95% CI -6.9 to -3.4) |
| lead | -0.015 |
| lead_ci | -0.015 (95% CI -0.066 to 0.036) |
| se_ratio | 0.8 |
| fe_effect_pct | -12.1 |
| lincome_fe | 0.36 |
| runtime_min | 0.1 |
