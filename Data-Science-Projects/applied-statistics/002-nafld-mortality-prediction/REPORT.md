# Technical report 002: NAFLD and 10-year mortality

## Question

People with fatty liver disease die sooner. But if we already know a
person's age, sex, weight, HDL and diagnoses, does knowing they have NAFLD
tell us anything more about their risk of dying?

## Data

3,514 people with NAFLD and 14,004 matched controls in 3,853 matched sets;
1,357 deaths; median follow-up 5.9 years. BMI missing 28%, HDL 43% (multiply
imputed).

Data-quality checks found cholesterol duplicated from HDL (excluded), and
blood pressure and smoking too sparse and partly implausible (excluded).

## Method

- Association: Cox models stratified by matched set, progressively adjusted,
  10 imputations including the outcome, Rubin's rules.
- Prediction: 70/30 split by matched set; imputation without outcomes,
  fitted on training data; nested Cox models M0 (age, sex), M1 (+ BMI, HDL,
  comorbidities), M2 (+ NAFLD); random survival forest; 10-year horizon;
  300 cluster-bootstrap resamples; 20 repeated partitions.

## Results

| | Estimate (95% CI) |
|---|---|
| HR for NAFLD, matched | 1.61 (1.41–1.84) |
| HR, + BMI, HDL, comorbidities | 1.37 (1.18–1.59) |
| Uno C, M0 / M1 / M2 | 0.847 / 0.862 / 0.863 |
| Gain from NAFLD (M2 − M1) | +0.0012 (−0.0005 to +0.0033) |
| Gain from metabolic factors (M1 − M0) | +0.0149 (+0.0057 to +0.0250) |
| Forest − Cox | −0.0166 (−0.0278 to −0.0068) |

Calibration slope about 1. The O/E ratio of 1.25 in the main test partition
reflects that partition's higher observed mortality; across 20 partitions
the median O/E was 1.01 (range 0.92–1.10).

## What this means

A real association does not make a useful predictor. NAFLD's excess risk
overlaps with information already in the record.

## Limitations

90% de-identified sample without dates; NAFLD by clinical diagnosis (controls
may include undiagnosed cases); no usable blood pressure or smoking; cause of
death unavailable.
