# 043 · Intermittent demand in Australian PBS prescriptions: Croston, SBA, TSB vs standard methods

336 monthly PBS series (concession × payment type × ATC2, 1991–2008), 3 origins × 12 months.
Leading structural zeros trimmed, ended series excluded, Syntetos–Boylan–Croston classes on the last 36 months.
Nine methods (zero, naive, seasonal naive, 12-month mean, SES, damped seasonal ETS, Croston, SBA, TSB)
compared by MASE, RMSSE and scaled bias with series-clustered bootstrap CIs.

**Real data** (R `tsibbledata::PBS` via Rdatasets). `make run` takes ~1.3 minutes.

## Main findings (a "check your zeros first" result)

- Only 6% of 907 series-origins are intermittent/lumpy once structural zeros (new listings, ended series) are removed; 62% of those are safety-net series with a designed annual cycle.
- Seasonal ETS best overall (MASE 1.031, RMSSE 0.699).
- On intermittent/lumpy cases Croston/SBA/TSB are worse than naive/SES/ETS and strongly under-forecast.
- Zero forecast has the lowest MASE in 34% of intermittent/lumpy cases but lowest RMSSE in only 14% — MAE rewards useless forecasts.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p043/intermittent.py` | Croston, SBA, TSB, SES, SBC classification, MASE/RMSSE/bias |
| `src/p043/pipeline.py` | Structural-zero handling, rolling origins, evaluation, bootstrap, figure |
| `tests/` | Method behaviour on known patterns, classification, error measures |
| `paper/` | Manuscript |
