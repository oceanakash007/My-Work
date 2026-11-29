# Technical report 004: free light chains and mortality

## Question

Is a high serum free light chain (FLC) level a marker of death risk in older
adults, independent of kidney function, and does it help predict who dies?

## Data

7,874 people aged 50+ from Olmsted County, Minnesota; 2,169 deaths; median
follow-up 11.8 years. FLC = kappa + lambda. Creatinine missing for 17.1%
(multiply imputed, 10 imputations).

## Method

Cox models with spline terms for age and FLC; adjustment for creatinine and
MGUS; dose-response curve pooled across imputations; separate hazard ratios
for years 0–2, 2–5 and 5–15; cause-specific hazard ratios with Holm
correction; 10-fold cross-validated comparison of 10-year mortality models
with and without FLC.

## Results

- Top FLC decile: HR 2.13 (age/sex) → 1.95 (+ creatinine) → 1.95 (+ MGUS).
- Per doubling: HR 1.74 (1.60–1.88), fully adjusted. Non-linear (P < 0.001).
- 90th vs 50th percentile of FLC: HR 1.54 (1.44–1.64).
- Strongest early (years 0–2: 2.67) but persistent (years 5–15: 1.73).
- Similar for all causes of death (HR 1.85 to 2.14).
- Prediction: Uno C 0.787 → 0.798 (+0.011, CI +0.009 to +0.014); both
  models well calibrated (O/E about 1.02).

## What this means

FLC behaves like a general marker of physiological reserve, not a disease-
specific or kidney-driven signal. It adds a little to risk prediction; the
association is far stronger than the gain in discrimination.

## Limitations

Public half sample without dates; creatinine is a crude kidney measure (no
eGFR or cystatin C); no data on inflammation, comorbidity or smoking; mostly
European-ancestry population; cause of death only by ICD-9 chapter.
