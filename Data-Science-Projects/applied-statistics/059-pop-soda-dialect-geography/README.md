# 059 · The geography of pop, soda and coke

374,250 volunteer responses, 51 states. Regional tabulation, empirical-Bayes beta-binomial shrinkage,
between/within-region variance decomposition, k-means dialect clusters vs Census regions (adjusted Rand).

**Real data** (R `bayesrules::pop_vs_soda` via Rdatasets). `make run` ~2 seconds.

## Main findings

- Pop: Midwest 64%; soda: Northeast 66%, West 56%; coke: South 49%.
- Region explains 57% of between-state variance in logit pop share.
- Samples are so large that shrinkage moves no state by more than 0.1 pp.
- Data-driven clusters agree only moderately with Census regions (ARI 0.20; 22 states "out of region").

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p059/eb.py` | Beta-binomial moment estimator and shrinkage |
| `src/p059/pipeline.py` | Tables, decomposition, clustering, figure |
| `tests/` | Shrinkage reduces MSE on simulated small groups |
| `paper/` | Manuscript |
