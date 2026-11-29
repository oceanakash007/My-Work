# 006 · Obesity through childhood: GEE versus mixed models (Muscatine study)

4,856 school children in Muscatine, Iowa, surveyed for obesity up to three
times (1977, 1979, 1981) between ages 6 and 18. Compares population-averaged
(GEE) and child-specific (random-intercept logistic) models and examines
whether missing surveys depend on earlier obesity.

**Real data** (R `geepack` package via Rdatasets). Every number is produced by `make run`.

## Main findings

- Obesity is highly persistent within children: random-intercept SD 3.62 on
  the logit scale (latent intraclass correlation 0.80).
- So every GEE coefficient is about **0.43×** its mixed-model counterpart,
  exactly as the Zeger–Liang–Albert approximation predicts (observed 0.41–0.46).
- Population prevalence peaks at about 25% in early adolescence; a "typical"
  child (random effect 0) has under 7% risk at every age.
- Obesity at survey 2 predicts missing survey 3 (OR 1.24, 1.03–1.48): not
  MCAR. Complete-case analysis under-estimates prevalence in girls.

## Run it

```bash
make install && make run && make test && make paper     # run takes under 30 seconds
```

## Layout

| Path | Content |
|---|---|
| `src/p006/models.py` | GEE wrappers; random-intercept logistic model by Gauss–Hermite quadrature (own implementation); attenuation factor |
| `src/p006/pipeline.py` | Missing-data patterns and mechanism, model comparison, prevalence curves |
| `tests/` | Mixed model recovers simulated parameters; reduces to logistic regression; marginal attenuation |
| `paper/` | Manuscript |
