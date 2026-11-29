# 041 · Global vs local models for 148 Australian retail turnover series

12-month forecasts from 3 origins: seasonal naive, per-series damped ETS and
airline SARIMA, a direct multi-horizon global LightGBM on normalised lag windows,
and an ETS + LightGBM average.

**Real data** (R `tsibbledata::aus_retail` via Rdatasets). `make run` takes ~3.5 minutes.

## Main findings (a "global isn't automatically better" result)

- MASE: SARIMA 0.545, ETS 0.554, ETS+GBM 0.548, **global LightGBM 0.635**, seasonal naive 0.672.
- Global loses to ETS by +0.082 (0.055–0.109); helps most for small series (wins 41% vs 27% for large).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p041/global_model.py` | Direct multi-horizon window construction for a global model |
| `src/p041/local.py` | Seasonal naive, ETS, SARIMA, MASE (shared with project 040) |
| `src/p041/pipeline.py` | Rolling origins, models, comparisons by size/volatility, figure |
| `tests/` | Window and target construction without look-ahead |
| `paper/` | Manuscript |
