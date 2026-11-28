# 026 · Canned tuna brand choice: price elasticities, loyalty and substitution

13,705 purchases by 3,093 households (Kim, Blattberg & Rossi 1995). Conditional
logit, conditional logit with brand loyalty, and nested logit (water/oil), with
household-clustered SEs, a Hausman–McFadden IIA test and holdout prediction.

**Real data** (R `Ecdat::Tuna` via Rdatasets). `make run` takes seconds.

## Main findings

- 74% of purchases repeat the previous product; loyalty multiplies odds ×19.8.
- Adding loyalty: log-likelihood −11,146 → −6,184; holdout hit rate 44.8% → 56.2%;
  price coefficient −5.70 → −6.59.
- IIA rejected (χ² = 145); nested logit better (LR = 40.2; λ_water = 0.82).
- Own elasticities −1.15 (StarKist water) to −2.19 (private label); private
  label gains most when StarKist water's price rises (+1.17).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p026/logit.py` | Conditional and nested logit likelihoods, clustered sandwich, probabilities, elasticities |
| `src/p026/pipeline.py` | Sample construction, models, IIA test, holdout, elasticity heatmap |
| `tests/` | Parameter recovery, nested→MNL limit, elasticity signs |
| `paper/` | Manuscript |
