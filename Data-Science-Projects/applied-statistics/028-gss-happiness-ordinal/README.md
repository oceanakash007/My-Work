# 028 · Income, marital status and happiness: ordered vs generalised ordered logit (GSS)

14,735 GSS respondents, 1994–2006 (Wooldridge `happiness` data). Ordered logit,
cutpoint-specific logits, a Brant-type bootstrap Wald test, and marginal effects.

**Real data** (R `wooldridge::happiness` via Rdatasets). `make run` takes ~20 s.

## Main findings

- Proportional odds rejected (χ²₂₁ = 118); 7 covariates depart at |z| > 1.96.
- Low income (< $10k): ordered OR 0.52, but **0.40** for being at least pretty
  happy vs **0.67** for being very happy — income guards against misery more than it buys bliss (odds scale).
- Unemployment OR 0.53; weekly religious attendance 1.39; married/widowed 2.08.
- Caveats: income is nominal and 65% top-coded at $25k+; marital status inferred from the divorce item.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p028/ordinal.py` | Recoding, design, ordered logit, cutpoint logits, Brant-type bootstrap test, AMEs |
| `src/p028/pipeline.py` | Models, tables, figure |
| `tests/` | Recovery of common and threshold-specific effects |
| `paper/` | Manuscript |
