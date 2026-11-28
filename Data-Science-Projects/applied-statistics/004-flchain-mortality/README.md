# 004 · Serum free light chains and all-cause mortality

Population study of 7,874 residents of Olmsted County, Minnesota, aged 50+
(2,169 deaths, median follow-up 11.8 years). Asks whether the polyclonal
serum free light chain (FLC) level is associated with mortality beyond age,
sex and kidney function, what shape the relation takes, whether it fades over
time, whether it is specific to a cause of death, and whether it improves
individual prediction.

**Real data** (public, de-identified, age/sex-stratified half sample from the
R `survival` package). Every number is produced by `make run`.

## Main findings

| | Hazard ratio (95% CI) |
|---|---|
| Top FLC decile, adjusted for age, sex, creatinine, MGUS | 1.95 (1.74–2.18) |
| Per doubling of FLC, same adjustment | 1.74 (1.60–1.88) |
| Top decile, years 0–2 / 2–5 / 5–15 | 2.67 / 1.88 / 1.73 |
| Circulatory / neoplasm / respiratory / other deaths | 1.90 / 1.85 / 1.89 / 2.14 |

- Creatinine explains little of the association (2.13 → 1.95).
- The relation is graded and non-linear (spline vs linear, P < 0.001).
- Cross-validated 10-year Uno C: 0.787 → 0.798 with FLC (+0.011, 95% CI
  +0.009 to +0.014). Real but modest.

## Run it

```bash
make install && make run && make test && make paper     # run takes about 4 minutes
```

## Layout

| Path | Content |
|---|---|
| `src/p004/analysis.py` | Data preparation, spline bases, imputation, Cox fitting, Rubin's rules, spline curves, LR test |
| `src/p004/pipeline.py` | Association, dose-response, period and cause-specific HRs, cross-validated prediction, figures |
| `tests/` | Effect recovery on simulated data, spline reference, imputation, Rubin's rules |
| `paper/` | Manuscript |
