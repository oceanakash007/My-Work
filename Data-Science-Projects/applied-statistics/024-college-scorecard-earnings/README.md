# 024 · How stable are college earnings outcomes? (College Scorecard)

31,190 institution-years (6,249 institutions, 2007–2014). Variance components,
a sampling-noise model, rank stability, and out-of-sample prediction of each
institution's 2014 earnings.

**Real data** (R `causaldata::scorecard` via Rdatasets). `make run` takes seconds.

## Main findings

- Single-year reliability **0.91–0.96**: persistent institutional differences dominate.
- Year-to-year SD ≈ 18% for cohorts of 50 vs 5% for 2,000+ (noise ∝ 1/n).
- Consecutive-year rank correlation 0.97–0.99; 93% of top-decile 4-year colleges stay there.
- The latest year predicts best (MAE 0.036), ahead of shrunk (0.043), empirical
  Bayes (0.053) and multi-year mean (0.057): outcomes drift.
- **Scope change:** the catalogue question (institution vs intake) needs intake
  variables this extract lacks, so it is discussed but not estimated (see DECISIONS.md).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p024/stability.py` | Preparation, unbalanced one-way variance components, noise model, empirical Bayes |
| `src/p024/pipeline.py` | Components by type, rank stability, prediction comparison, figure |
| `tests/` | Simulated panel with known between/within/noise variances |
| `paper/` | Manuscript |
