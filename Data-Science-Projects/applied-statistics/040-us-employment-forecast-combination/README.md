# 040 · Do simple forecast combinations beat the best method? 145 US employment series

Monthly BLS employment (1995–2019), 12-month forecasts from 3 origins:
seasonal naive, damped ETS, airline SARIMA, Theta, mean/median combinations
and an ex-ante selection rule. MASE on the log scale.

**Real data** (R `fpp3::us_employment` via Rdatasets). `make run` takes ~3.5 minutes.

## Main findings

- MASE: SARIMA **0.324**, selection 0.356, mean combination 0.372, ETS 0.392, Theta 0.512, seasonal naive 0.739.
- The combination beats the worst component 100% of the time but the best (SARIMA) only 39%
  (+0.048 MASE): equal weights dilute a clearly superior method.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p040/models.py` | Seasonal naive, damped ETS, airline SARIMA, Theta, MASE |
| `src/p040/pipeline.py` | Rolling origins, combinations, selection, bootstrap, horizon figure |
| `tests/` | MASE and baseline checks; models beat naive on synthetic series |
| `paper/` | Manuscript |
