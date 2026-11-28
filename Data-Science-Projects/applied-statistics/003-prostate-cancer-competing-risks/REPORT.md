# Technical report 003: competing risks in prostate cancer

## Question

When most older men with localised prostate cancer die of something else,
how wrong is the usual Kaplan–Meier estimate of cancer death, and how do
cause-specific and Fine–Gray regression differ?

## Data

14,294 men aged 66+ managed without curative treatment: 799 prostate cancer
deaths, 3,240 other deaths (ratio 4.1 to 1), follow-up to 119 months.
**Simulated** from published SEER–Medicare competing-risk curves; suitable for
methods work, not for clinical numbers.

## Method

- Aalen–Johansen cumulative incidence vs naive 1 − KM, overall and in 24
  grade × stage × age cells, at 5 and 9 years; bootstrap intervals.
- Cause-specific Cox models for both causes; Fine–Gray model for cancer
  death, implemented as a weighted Cox model on counting-process data with
  censoring weights, aggregated for speed; bootstrap intervals (200 refits).
- Implementation verified by tests: matches an independent Aalen–Johansen;
  CIFs plus survival sum to one; Fine–Gray equals Cox without competing events.

## Results

| | 5 years | 9 years |
|---|---|---|
| Cancer death, Aalen–Johansen | 7.3% | 11.9% (11.0–12.9) |
| Cancer death, naive 1 − KM | 8.6% | 16.6% (15.1–18.2) |
| Other death, Aalen–Johansen | 28.5% | 50.9% |

| Covariate | CS HR, cancer | CS HR, other | Fine–Gray SHR, cancer |
|---|---|---|---|
| Poorly differentiated | 4.15 (3.60–4.78) | 1.21 (1.11–1.31) | 3.91 (3.49–4.52) |
| Stage T2 vs T1a/b | 1.14 (0.95–1.35) | 0.80 (0.74–0.87) | 1.21 (1.02–1.46) |
| Age 80+ vs 66–69 | 3.38 (2.39–4.80) | 2.70 (2.33–3.13) | 2.82 (2.04–3.89) |

Overstatement by naive KM ranged from 8% to 96% across cells and grew with
other-cause mortality (ρ = 0.72). Fine–Gray predictions agreed with cell-level
Aalen–Johansen estimates to within 3.6 percentage points on average.

## What this means

Report cumulative incidence, not 1 − KM, whenever competing deaths are common.
Present cause-specific and subdistribution results together and say which
question each answers.

## Limitations

Simulated data; small cells are imprecise; no follow-up beyond 9.9 years;
Fine–Gray intervals by bootstrap rather than sandwich variance.
