# 017 · Correlates of daily physical activity among US high school students

13,583 students from a YRBSS extract. The outcome (days active in the past
week, 0–7) is U-shaped, so binomial models fail; beta-binomial and
proportional-odds models are compared, and missing data are handled by
multiple imputation (20 imputations, chained equations).

**Real data** (R `openintro::yrbss` via Rdatasets). Every number is produced by `make run` (about 4 minutes).

## Main findings

- 16% report 0 days and 27% report 7 days. Binomial dispersion is 3.6 and it
  predicts 93 students with 0 days vs 1,698 observed; the beta-binomial
  (ρ = 0.45) and ordinal models fit well.
- Girls: OR **0.48** (0.45–0.50) for the mean share of active days; **0.36** for all 7 days.
- Lower activity in higher grades, among Black, Hispanic and Asian students,
  with higher BMI and more TV; more sleep → more activity (OR 1.11 per hour).
- MI and complete-case results agree (max difference 0.06 on the log-odds scale).
- Race was missing for 57% of Hispanic students; a combined race/ethnicity
  variable reduces missingness from 20.7% to 6.2%.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p017/models.py` | Variable recoding, beta-binomial MLE with Hessian SEs, PMF, chained-equations imputation (PMM + multinomial), Rubin's rules |
| `src/p017/pipeline.py` | Model comparison, expected frequencies, MI analysis, figures |
| `tests/` | Recoding, beta-binomial parameter recovery, Rubin identities, MICE plausibility |
| `paper/` | Manuscript |

## Caveat

The extract has no survey weights or year: results describe this sample, not US students.
