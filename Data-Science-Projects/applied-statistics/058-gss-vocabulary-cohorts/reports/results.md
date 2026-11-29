### Vocabulary score, education and age by survey period

| Period | Respondents | Mean vocabulary (0-10) | Mean years of education | 16+ years of education (%) | Mean age |
|---|---|---|---|---|---|
| 1978-89 | 8,125 | 5.86 | 12.5 | 18 | 43.8 |
| 1990-99 | 7,841 | 6.09 | 13.3 | 26 | 45.1 |
| 2000-09 | 5,278 | 6.08 | 13.5 | 29 | 46.5 |
| 2010-16 | 6,164 | 6.00 | 13.7 | 31 | 48.4 |

### Period trends and two-factor age-period-cohort models (all two-factor models adjust for sex, nativity and education)

| Model | Period trend per decade | 95% CI | R2 | AIC |
|---|---|---|---|---|
| Raw | +0.040 | +0.019 to +0.062 | 0.000 |  |
| + age, sex, nativity | +0.049 | +0.027 to +0.071 | 0.035 |  |
| + education | -0.118 | -0.137 to -0.098 | 0.271 |  |
| Age + period (no cohort) |  |  | 0.273 | 109,927 |
| Age + cohort (no period) |  |  | 0.273 | 109,917 |
| Period + cohort (no age) |  |  | 0.272 | 109,974 |

_Trend models: OLS with robust SEs. Because cohort = period - age, only two of the three can enter freely; comparing two-factor fits is informative only under the assumption that the omitted dimension has no effect._

### Key quantities

| Quantity | Value |
|---|---|
| n | 27,408 |
| n_years | 20 |
| cohort_min | 1889 |
| cohort_max | 1998 |
| dep_check | 6.8e-12 |
| mean_vocab | 6.00 |
| sd_vocab | 2.10 |
| educ_first | 12.5 |
| educ_last | 13.7 |
| vocab_first | 5.86 |
| vocab_last | 6.00 |
| trend_raw | +0.040 |
| trendci_raw | +0.019 to +0.062 |
| trend_demo | +0.049 |
| trendci_demo | +0.027 to +0.071 |
| trend_educ | -0.118 |
| trendci_educ | -0.137 to -0.098 |
| rtwo_educ | 0.271 |
| best_two | Age + cohort (no period) |
| daic_ap_ac | +10 |
| daic_pc_ac | +57 |
| cohort_adj_first | 6.71 |
| cohort_adj_last | 5.48 |
| cohort_first | 1925 |
| cohort_last | 1985 |
| runtime_min | 0.0 |
