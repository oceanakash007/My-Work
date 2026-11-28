# 037 · Experience rating from longitudinal claims: Poisson–gamma credibility

40,000 policies × 3 periods (de Jong & Heller's **simulated** `ClaimsLong`).
How much does claims history improve period-3 predictions over rating factors?

**Data** (R `insuranceData::ClaimsLong` via Rdatasets; documented as simulated). `make run` takes seconds.

## Main findings

- Frailty shape k = 0.20 → typical credibility weight on own history 0.69.
- Rating factors alone: Gini 0.077; credibility (factors + history): **0.577**;
  deviance 1.19 → 0.68.
- Premium factors: 0.31 after two claim-free periods, 1.86 after one claim, 3.40 after two — close to observed.
- Gains are illustrative because the data are simulated with strong heterogeneity.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p037/credibility.py` | NB shape MLE, posterior mean, NB predictive, deviance, Gini |
| `src/p037/pipeline.py` | GLM, credibility, comparison, bonus–malus table, calibration figure |
| `tests/` | Shape recovery and gains on simulated Poisson–gamma data |
| `paper/` | Manuscript |
