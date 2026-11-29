# 061 · Small classes and early achievement: Tennessee Project STAR reanalysis

26,796 student-year records (K–3), 80 schools, 1,387 teachers. School fixed effects (within-school
randomisation), teacher-clustered SEs, balance checks, kindergarten subgroup effects.

**Real data** (R `mlmRev::star` via Rdatasets). `make run` ~10 seconds.

## Main findings

- Small-class effect (average score, SD): K +0.19, G1 +0.31, G2 +0.24, G3 +0.20.
- Balanced in K; from G1 small classes have 3–4 pp fewer free-lunch pupils (entry/transfers).
- K subgroups: Black +0.25 vs other +0.16 (p = 0.37); free lunch +0.23 vs +0.16 (p = 0.56).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p061/effects.py` | Reference-group standardisation; school-FE estimator with teacher clustering |
| `src/p061/pipeline.py` | Effects by grade, balance, heterogeneity, figure |
| `tests/` | Recovery of planted effect in a simulated within-school design |
| `paper/` | Manuscript |
