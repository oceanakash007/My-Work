# 007 · Pharmacy visits in Vietnam: clustering and within/between-commune effects

27,765 people in 194 communes (Vietnam Living Standards Survey, 1997). Models
the number of direct pharmacy visits with Poisson, negative binomial,
commune fixed effects, a Poisson random-intercept model and a Mundlak
within/between decomposition.

**Real data** (R `Ecdat` package via Rdatasets). Every number is produced by `make run`.

> The originally planned project (two-part models for medical *expenditure*)
> was changed: the dataset's "log medical expenditure" variable is positive for
> every person and behaves like log *household* expenditure. See `../../DECISIONS.md`.

## Main findings

- Strong overdispersion (mean 0.51, variance 1.73; 74% zeros).
- Clustering by commune roughly **triples** standard errors (median factor 2.96).
- Commune rates vary 2.3-fold between the 25th and 75th percentile communes.
- **Household resources reverse sign:** within communes, richer households
  make *fewer* visits (IRR 0.89, 0.82–0.97); between communes, richer
  communes make *more* (IRR 1.42, 1.20–1.68). The pooled estimate mixes both.
- Insured people make fewer pharmacy visits (fixed-effects IRR 0.85, 0.77–0.93).

## Run it

```bash
make install && make run && make test && make paper     # run takes about 20 seconds
```

## Layout

| Path | Content |
|---|---|
| `src/p007/models.py` | Poisson/NB, fixed effects, Mundlak, Poisson random intercept (Gauss–Hermite), overdispersion test, expected count frequencies |
| `src/p007/pipeline.py` | All models, tables and figures |
| `tests/` | Recovery of within/between effects and commune variance on simulated data |
| `paper/` | Manuscript |
