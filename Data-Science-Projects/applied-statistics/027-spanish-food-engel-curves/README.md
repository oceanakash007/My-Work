# 027 · Engel curves for food in Spanish households

23,911 households from a 1980 Spanish budget survey. Working–Leser and
quadratic Engel curves, a Robinson partially linear model, expenditure
elasticities along the distribution, and Engel equivalence scales.

**Real data** (R `Ecdat::BudgetFood` via Rdatasets). `make run` takes seconds.

## Main findings

- Food share 53% (poorest decile) → 22% (richest); slope −15.4 points per log unit.
- Mild concavity (quadratic −1.7); nonparametric curve within 2.8 points of a line.
- Food elasticity 0.77 (p10) → 0.59 (median) → 0.26 (p90).
- Engel scale: a family of four needs 1.63× a couple's expenditure (OECD-modified ≈ 1.67).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p027/engel.py` | Preparation, Working–Leser/quadratic, Robinson double-residual estimator, elasticities, Engel scales |
| `src/p027/pipeline.py` | Models, elasticity table, bootstrap, scales, figure |
| `tests/` | Parameter recovery on simulated Engel data, scale formula |
| `paper/` | Manuscript |
