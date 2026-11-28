# 016 · Health insurance and self-rated health: how much is selection?

The NHIS 2009 married-adults sample from *Mastering 'Metrics* (18,790 people).
Insured adults report better health, but they also have more education and
income. Five survey-weighted estimators and an Oster coefficient-stability
analysis show how much of the gap survives.

**Real data** (R `stevedata` via Rdatasets). Every number is produced by `make run` (under a minute).

## Main findings

- Unadjusted gap: **0.31** (husbands) and **0.39** (wives) on a 1–5 scale,
  reproducing Table 1.1 of the book.
- Doubly robust (AIPW): **0.03** (−0.07 to 0.13) husbands, **0.13**
  (0.01 to 0.24) wives. Covariates explain 90% and 68% of the gap.
- Regression and weighting disagree for wives (0.05 vs 0.13–0.14), consistent
  with regression's implicit weighting toward low-income families.
- Oster's δ=1 bias-adjusted effects are negative (−0.15, −0.07), so the
  residual association is fragile.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p016/causal.py` | Weighted regression, IPW, AIPW, entropy balancing (dual BFGS), SMD, Oster δ, bootstrap |
| `src/p016/pipeline.py` | Selection table, estimators, balance, sensitivity, subgroups, figures |
| `tests/` | Recovery of a known effect under confounding, entropy-balance constraints, Oster behaviour |
| `paper/` | Manuscript |
