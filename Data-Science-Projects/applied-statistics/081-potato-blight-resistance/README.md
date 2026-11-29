# 081 · Measuring potato late-blight resistance: AUDPC vs single-date scores (Pukekohe, 1983–2005)

14,570 scores, 337 genotypes, 11 trials. Per-plot standardised AUDPC; within-year repeatability of AUDPC vs
each single date; row/column effects; across-year genotype and genotype×year variance.

**Real data** (R `agridat::lee.potatoblight`). `make run` ~3 seconds.

## Main findings

- Median plot repeatability: AUDPC 0.87, best single date 0.90, last date 0.88; entry-mean reliability 0.97.
- Row/column effects explain a median 42% of residual variation → spatial models worthwhile.
- Across years σ²g 1.07 vs σ²gy 0.47 (repeatability 0.70); Russet Burbank most susceptible.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p081/audpc.py` | Standardised trapezoidal AUDPC |
| `src/p081/pipeline.py` | Reliability by year, spatial share, mixed model, figure |
| `tests/` | AUDPC arithmetic and ordering |
| `paper/` | Manuscript |
