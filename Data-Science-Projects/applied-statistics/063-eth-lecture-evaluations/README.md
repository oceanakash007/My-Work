# 063 · Raters, ratees and noise: crossed random effects in ETH Zurich lecture evaluations

73,421 ratings (1–5), 2,972 students × 1,128 lecturers. Unbiased U-statistic moment estimators for crossed
random effects (Gao & Owen 2017), BLUP-style backfitting with covariates, reliability and rank uncertainty.

**Real data** (R `lme4::InstEval` via Rdatasets). `make run` ~10 seconds.

## Main findings

- Variance: lecturers 16.2% (13.3–18.6), students 7.0%, residual 76.8%.
- Reliability 0.66 with 10 ratings, 0.83 with 25; ~21 ratings for 0.8 (66% of lecturers reach it).
- 67% of lecturers with 50+ ratings differ from average, but the median rank interval spans 23% of ranks.
- Service courses rated lower (adjusted −0.07).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p063/crossed.py` | Crossed-RE moment estimators; backfitting with covariates |
| `src/p063/pipeline.py` | Components, bootstrap, reliability, rankings, figure |
| `tests/` | Recovery of simulated components and effects |
| `paper/` | Manuscript |
