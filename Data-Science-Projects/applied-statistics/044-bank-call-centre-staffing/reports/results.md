### Day-ahead forecast accuracy and staffing outcomes (40 test days, mean-based staffing)

| Method | RMSE (5-min) | MAPE half-hour (%) | Bias half-hour (%) | Mean service level (%) | Half-hours meeting target (%) | Agent-hours vs required (%) |
|---|---|---|---|---|---|---|
| Same weekday last week | 30.1 | 10.2 | +1.4 | 61.0 | 52 | +0.2 |
| Mean of last 4 same weekdays | 23.4 | 8.0 | +1.6 | 68.6 | 62 | +0.6 |
| Daily total x profile | 23.0 | 8.2 | +0.9 | 59.7 | 49 | +0.1 |
| Poisson GLM | 21.8 | 7.2 | +0.3 | 64.7 | 54 | -0.5 |

_Staffing by Erlang C for an assumed 240-second handling time and a target of 80\% of calls answered within 20 seconds. Required agent-hours are those an oracle knowing actual volumes would schedule._

### Staffing from Poisson GLM forecasts: mean versus negative binomial quantiles

| Staffing plan | Mean service level (%) | Half-hours meeting target (%) | Half-hours below 50% (%) | Agent-hours vs required (%) |
|---|---|---|---|---|
| Forecast mean | 64.7 | 54.0 | 30.0 | -0.5 |
| 50th percentile | 64.5 | 53.8 | 30.2 | -0.5 |
| 75th percentile | 75.5 | 68.1 | 19.6 | +2.3 |
| 90th percentile | 82.6 | 79.0 | 13.6 | +4.9 |

### Key quantities

| Quantity | Value |
|---|---|
| n_days | 164 |
| n_slots | 168 |
| first | 03 March 2003 |
| last | 24 October 2003 |
| mean_daily | 32,392 |
| n_missing_days | 6 |
| n_test | 40 |
| glm_disp | 2.2 |
| nb_alpha | 0.0062 |
| cover_eighty | 54 |
| rmse_lastweek | 30.1 |
| mape_lastweek | 10.2 |
| sl_lastweek | 61.0 |
| meet_lastweek | 52 |
| ah_lastweek | +0.2 |
| rmse_avgfour | 23.4 |
| mape_avgfour | 8.0 |
| sl_avgfour | 68.6 |
| meet_avgfour | 62 |
| ah_avgfour | +0.6 |
| rmse_profile | 23.0 |
| mape_profile | 8.2 |
| sl_profile | 59.7 |
| meet_profile | 49 |
| ah_profile | +0.1 |
| rmse_glm | 21.8 |
| mape_glm | 7.2 |
| sl_glm | 64.7 |
| meet_glm | 54 |
| ah_glm | -0.5 |
| best_rmse | Poisson GLM |
| d_glm_avgfour | -1.7 |
| d_glm_avgfour_ci | -1.7 (95% CI -2.7 to -0.6) |
| d_glm_profile | -1.3 |
| d_glm_profile_ci | -1.3 (95% CI -4.2 to +1.6) |
| qsl_mean | 64.7 |
| qmeet_mean | 54 |
| qlow_mean | 30.0 |
| qah_mean | -0.5 |
| qsl_q50 | 64.5 |
| qmeet_q50 | 54 |
| qlow_q50 | 30.2 |
| qah_q50 | -0.5 |
| qsl_q75 | 75.5 |
| qmeet_q75 | 68 |
| qlow_q75 | 19.6 |
| qah_q75 | +2.3 |
| qsl_q90 | 82.6 |
| qmeet_q90 | 79 |
| qlow_q90 | 13.6 |
| qah_q90 | +4.9 |
| typ_calls | 1,280 |
| typ_agents | 180 |
| sl_minus_one | 79 |
| sl_minus_three | 69 |
| runtime_min | 7.7 |
