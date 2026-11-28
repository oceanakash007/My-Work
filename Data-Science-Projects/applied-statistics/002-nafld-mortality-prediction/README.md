# 002 · NAFLD and mortality: associated but not predictive

A community cohort of 3,514 people with non-alcoholic fatty liver disease and
14,004 matched controls (1,357 deaths). Asks two separate questions: is NAFLD
associated with death, and does knowing about it improve the prediction of
death beyond age, sex and metabolic risk factors?

**Real data** (public, de-identified 90% sample of the Olmsted County NAFLD
study, R `survival` package). Every number is produced by `make run`.

## Main findings

- **Associated:** matched hazard ratio 1.61 (1.41–1.84); 1.37 (1.18–1.59)
  after adjusting for BMI, HDL and comorbidities.
- **Not predictive:** adding NAFLD to the metabolic model changed 10-year
  Uno C by +0.0012 (−0.0005 to +0.0033). Across 20 repeated partitions the
  gain never exceeded 0.0033. Metabolic factors added +0.015 to age and sex.
- A random survival forest was worse than Cox (−0.017 in Uno C).
- **Data quality:** `chol` equals `hdl` in 100% of 159,647 paired records in
  this release; blood pressure has impossible values. Both excluded.
- **Robustness:** a repeated-partition check found the default Cox fitter
  diverging in some partitions; all fits now use damped steps and any
  non-convergence stops the run.

## Run it

```bash
make install && make run && make test && make paper     # run takes about 8 minutes
```

## Layout

| Path | Content |
|---|---|
| `src/p002/data.py` | Cohort assembly from three files, baseline comorbidity and HDL, data-quality checks |
| `src/p002/analysis.py` | Imputation (with/without outcome), matched stratified Cox, Rubin's rules, prediction models and measures |
| `src/p002/pipeline.py` | Association, prediction with cluster bootstrap, repeated partitions, figures |
| `tests/` | Cohort rules, quality checks, imputation leakage, matched-HR recovery |
| `paper/` | Manuscript |
