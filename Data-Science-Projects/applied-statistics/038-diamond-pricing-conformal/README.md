# 038 · Hedonic diamond pricing with conformal prediction intervals

53,772 diamonds (ggplot2, after removing 23 impossible-dimension records and
146 duplicates). Hedonic log-price model for the four Cs, LightGBM, and 90%
intervals from split, normalised and quantile (CQR) conformal methods.

**Real data** (R `ggplot2::diamonds` via Rdatasets). `make run` takes ~1 minute.

## Main findings

- Carat elasticity 1.89; carat alone R² 0.93, full hedonic 0.98.
- Premiums vs worst grade: IF clarity +201%, colour D +67%, ideal cut only +18%.
- LightGBM MAPE 6.3% vs 10.4% hedonic.
- Conformal intervals hit ~90% marginally; LightGBM intervals ~40% narrower.
- 2+ carat stones under-covered; CQR improves worst-band coverage 76% → 82%.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p038/conformal.py` | Finite-sample conformal quantile, split, normalised, CQR, coverage |
| `src/p038/pipeline.py` | Cleaning, hedonic model, LightGBM, interval comparison, figure |
| `tests/` | Exact quantile rank; marginal coverage under heteroskedasticity |
| `paper/` | Manuscript |
