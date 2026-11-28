# 032 · Forecasting next year's GDP growth in 200 economies

World Bank data (217 economies after removing 46 aggregates), expanding-window
one-year-ahead forecasts for 1991–2017 (4,358 forecasts). Random walk,
historical mean, country AR(1), pooled panel AR, pooled LightGBM and a combination.

**Real data** (R `tsibbledata::global_economy` via Rdatasets). `make run` takes ~1 minute.

## Main findings

- MAE: mean 3.15, random walk 3.09, country AR 2.85, panel AR 2.87,
  **LightGBM 2.69**, combination 2.72 pp (~15% better than benchmarks; DM −7.3).
- Same ranking for low- and high-volatility countries.
- 2009 was missed: forecasts 3.7 pp too high on average.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p032/growth.py` | Aggregate filter, winsorised panel, lagged and world features |
| `src/p032/pipeline.py` | Rolling origins, six models, accuracy, DM tests, volatility terciles, figure |
| `tests/` | Aggregate filter, lag/world construction |
| `paper/` | Manuscript |
