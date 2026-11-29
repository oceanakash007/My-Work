# 005 · Impossible zeros in the Pima diabetes data

768 women, 8 measurements, diabetes outcome. In 49% of records at least one
of glucose, blood pressure, skinfold, insulin or BMI is recorded as **zero**,
which is physiologically impossible and means "not measured". Compares five
ways of handling this and checks them in a plasmode simulation where the
truth is known.

**Real data** (public UCI mirror). Every number is produced by `make run`.

## Main findings

- Missingness is not completely at random: missing insulin is tied to age,
  pedigree, glucose and BMI.
- Strong predictors (glucose, BMI, pedigree) barely change across strategies;
  weak or heavily missing ones do. Zeros-as-values creates a spurious
  protective effect of blood pressure (OR 0.88 → 0.92 under MI).
- **Prediction hardly cares** (AUC 0.829–0.836), so bad handling goes unnoticed
  if you only check accuracy.
- **Inference does:** in simulation, 95% intervals for insulin covered the
  target 70% of the time (zeros as values), 76% (mean imputation), 78%
  (missing indicator), 83% (complete cases) and 97% (multiple imputation).

## Run it

```bash
make install && make run && make test && make paper     # run takes about 7 minutes
```

## Layout

| Path | Content |
|---|---|
| `src/p005/methods.py` | Zero recoding, five strategies for estimation and for prediction, Rubin's rules |
| `src/p005/pipeline.py` | Mechanism, odds ratios, repeated CV, plasmode simulation, figures |
| `tests/` | Strategies agree without missing data; MI recovers known effects; no outcome leakage in prediction |
| `paper/` | Manuscript |
