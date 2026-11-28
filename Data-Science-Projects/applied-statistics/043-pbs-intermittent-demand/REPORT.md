# Report · 043 PBS intermittent demand

| Method | MASE all | RMSSE all | MASE int./lumpy | Median MASE int./lumpy | RMSSE int./lumpy | Bias int./lumpy |
|---|---|---|---|---|---|---|
| Zero | 7.170 | 4.772 | 7.885 | 0.269 | 2.051 | −7.885 |
| Naive | 2.134 | 1.554 | **2.859** | 0.307 | **1.040** | −1.968 |
| Seasonal naive | 1.213 | 0.816 | 5.263 | **0.251** | 1.444 | −4.491 |
| SES | 2.195 | 1.584 | 3.511 | 0.342 | 1.152 | −2.895 |
| Damped ETS (seasonal) | **1.031** | **0.699** | 4.248 | 0.299 | 1.176 | +1.186 |
| Croston | 2.407 | 1.520 | 7.107 | 0.369 | 1.775 | −6.458 |
| SBA | 2.469 | 1.569 | 7.138 | 0.356 | 1.783 | −6.530 |
| TSB | 2.355 | 1.507 | 6.188 | 0.354 | 1.546 | −5.482 |

Classes: 426 smooth, 431 erratic, 30 intermittent, 20 lumpy. TSB − SBA RMSSE −0.237 (−0.694 to +0.005).
Decision log: whole-history classification initially labelled newly listed and recovering series as intermittent;
switched to trimming leading zeros and classifying on the last 36 months (see DECISIONS.md).
