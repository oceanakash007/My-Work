# 023 · Benchmarking observational estimators against the NSW experiment

185 NSW participants (Dehejia–Wahba subsample) vs 15,992 CPS men. Six ATT
estimators × two covariate sets × with/without overlap trimming, compared with
the experimental benchmark ($1,794).

**Real data** (R `causaldata` via Rdatasets). `make run` takes about 3 minutes.

## Main findings

- Unadjusted CPS comparison: **−$8,498** (massive selection bias).
- All adjusted estimators land within ~$1,300 of the benchmark; 22/24 intervals cover it.
- Trimming to propensity [0.1, 0.9] matters more than estimator choice: even
  the raw difference becomes $1,457.
- But the benchmark itself is imprecise ($632–$3,181), so agreement is a weak
  test; the trimmed experimental subpopulation effect is $2,479 (DW).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p023/estimators.py` | Features (LaLonde, DW), propensity, OLS, NN caliper matching, IPW-ATT, AIPW-ATT, entropy balancing |
| `src/p023/pipeline.py` | Benchmark, covariate table, estimator grid, stratified bootstrap, trimmed benchmark, figures |
| `tests/` | Recovery of a known ATT under strong selection |
| `paper/` | Manuscript |
