# Report · 050 Australian inbound tourism

| Method | MASE all | LNY markets | LNY Jan–Feb | Other | Other Jan–Feb |
|---|---|---|---|---|---|
| Seasonal naive | 1.293 | 1.405 | 2.058 | 1.253 | 1.172 |
| Holt-Winters (damped) | 1.033 | 1.116 | 1.544 | 1.004 | 0.791 |
| Airline SARIMA | 0.954 | 1.116 | 1.323 | 0.896 | 0.720 |
| Airline SARIMA + LNY | **0.921** | **0.999** | **0.817** | **0.893** | **0.713** |

LNY effects (95% CI): HK +61 (+40,+86), China +49 (+42,+56), Singapore +36, Malaysia +30, S. Korea −11 (−17,−5).
Decision log: 2020 months excluded (travel ban from 1 Feb 2020); MASE scale bug (np.diff order vs lag) found and fixed before reporting.
