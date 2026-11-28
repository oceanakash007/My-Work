# 046 · Week-ahead hourly footfall forecasting from Melbourne pedestrian sensors

Four City of Melbourne sensors (2015–2016), hourly counts forecast one week ahead from 26 weekly
origins (Jul–Dec 2016): same hour last week, 4-week mean, global LightGBM (Poisson) with and without
Victorian holiday features.

**Real data** (R `tsibble::pedestrian` via Rdatasets; holidays from the `holidays` package). `make run` ~1 minute.

## Main findings (ML pays off on the days routines break)

- MASE: LightGBM+holidays 0.881 < no-holidays 0.914 < 4-week mean 0.962 < last week 1.079.
- Ordinary days: 4-week mean (0.815) ≈ models (0.826/0.837).
- Holiday-affected days: baselines 3.0–3.5, LightGBM+holidays 1.644 (−0.350 vs no-holiday model).
- Largest gain at Southern Cross Station (commuter hub); none at Bourke Street Mall.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p046/features.py` | Complete hourly grid, clock-based lags, holiday features |
| `src/p046/pipeline.py` | Weekly origins, global model + ablation, evaluation, figure |
| `tests/` | Gap handling and lag/holiday correctness |
| `paper/` | Manuscript |
