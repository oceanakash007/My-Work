# 051 · Correlates of the 2016 Trump vote among white CCES respondents

29,815 white respondents (2016 CCES teaching extract). Nested logits with state fixed effects
(demographics → religiosity → party/ideology → latent cognitive/empathetic racism), cross-validated AUC,
average marginal effects, education-gap attenuation on the probability scale, LightGBM benchmark.

**Real data** (R `stevedata::TV16` via Rdatasets). `make run` ~30 seconds. Associations only — not causal; unweighted.

## Main findings

- CV AUC: demographics 0.657 → +religiosity 0.748 → +party/ideology 0.934 → +racial attitudes 0.947 (+0.013, +0.012 to +0.014).
- AMEs (1 SD): partisanship +13.6 pp, cognitive racism +8.3 pp, ideology +5.8 pp; college −6.2 pp.
- College gap: −18.0 pp (demographics) → −7.7 (party/ideology) → −6.2 (racial attitudes).
- LightGBM AUC 0.955 — little missed structure.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p051/nested.py` | Cross-validated logit AUC/log loss, AMEs |
| `src/p051/pipeline.py` | Sample construction, nested models, effects, bootstrap, figure |
| `tests/` | AUC gains only for true predictors; AME magnitudes on simulated data |
| `paper/` | Manuscript |
