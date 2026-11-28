# Report · 044 Call-centre staffing

| Method | RMSE (5-min) | MAPE ½h (%) | Mean SL (%) | ½h meeting 80/20 (%) | Agent-hours vs oracle |
|---|---|---|---|---|---|
| Same weekday last week | 30.1 | 10.2 | 61.0 | 52 | +0.2% |
| Mean of last 4 same weekdays | 23.4 | 8.0 | 68.6 | 62 | +0.6% |
| Daily total × profile | 23.0 | 8.2 | 59.7 | 49 | +0.1% |
| Poisson GLM | **21.8** | **7.2** | 64.7 | 54 | −0.5% |

Quantile staffing (GLM): mean 54% → q75 68% → q90 79% of half-hours meeting target; +2.3% / +4.9% agent-hours.
NB 80% intervals cover 54% (in-sample dispersion misses day-level variation).
Typical ½h load 1,280 calls → 180 agents; −1 agent → SL 79%, −3 → 69%.
