# 044 · Bank call-centre arrivals: day-ahead forecasts → Erlang C staffing → service level

Five-minute call arrivals (164 weekdays, Mar–Oct 2003), forecast one day ahead for the last 40 days
with four methods; half-hourly staffing by Erlang C (assumed AHT 240 s, 80/20 target); realised service
level from actual volumes; quantile staffing from negative binomial predictive distributions.

**Real data** (R `fpp3::bank_calls` via Rdatasets). `make run` takes ~7.5 minutes.

## Main findings (uncertainty, not accuracy, drives service)

- Poisson GLM most accurate (RMSE 21.8 / 5 min, half-hour MAPE 7.2%), −1.7 (−2.7 to −0.6) vs 4-week mean.
- Staffing to any point forecast meets the 80/20 target in only ~50–60% of half-hours.
- Arrivals overdispersed (dispersion 2.2); nominal 80% intervals cover 54%.
- Staffing to the 90th percentile: 79% of half-hours meet target for +4.9% agent-hours.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p044/erlang.py` | Erlang B/C, service level, agents needed |
| `src/p044/forecast.py` | Same-weekday baselines, Poisson GLM with NB dispersion, NB quantiles |
| `src/p044/pipeline.py` | Rolling day-ahead evaluation, staffing simulation, figures |
| `tests/` | Erlang C textbook values, monotonicity, minimal staffing, GLM recovery |
| `paper/` | Manuscript |

Assumptions: handling time and service target are not in the data and are stated in `config.yaml`.
