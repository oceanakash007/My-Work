# 029 · Executions and county murder rates: specification and inference

32,952 county-years (2,197 counties, 1980–1996). Pooled OLS, two-way fixed
effects, first differences and Poisson FE, with county vs state clustering, a
wild cluster bootstrap, state-level executions and a placebo lead.

**Real data** (R `wooldridge::countymurders` via Rdatasets). `make run` takes seconds.

## Main findings (a fragility result)

- Pooled OLS: +0.228 murders/10k per execution; county+year FE: **−0.061**.
- State-clustered SE *smaller* than county-clustered (t = −3.1), but the
  **wild cluster bootstrap gives p = 0.11**.
- First differences: +0.009 (null); placebo lead −0.015 (null).
- Only 134 counties in 24 states carried out executions → few treated clusters.
- Conclusion: no robust evidence of deterrence (consistent with the NRC 2012 review).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p029/panel.py` | Two-way demeaning, CR1 cluster SEs, wild cluster bootstrap-t, Poisson FE (concentrated likelihood) |
| `src/p029/pipeline.py` | All specifications, placebo, figure |
| `tests/` | FE recovery with correlated effects, bootstrap null, Poisson FE recovery |
| `paper/` | Manuscript |
