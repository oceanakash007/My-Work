# 003 · Competing risks in conservatively managed prostate cancer

How much does treating deaths from other causes as "censored" overstate the
risk of dying from prostate cancer? Compares naive 1 − Kaplan–Meier with the
Aalen–Johansen cumulative incidence, and cause-specific Cox with Fine–Gray
subdistribution models, in 14,294 men aged 66+.

> **The data are simulated.** The dataset is generated from the published
> competing-risk curves of a SEER–Medicare study (Lu-Yao et al., JAMA 2009)
> and distributed with Moore's *Applied Survival Analysis Using R*. Results
> illustrate methods; they are not clinical estimates. The paper says so.

## Main findings

- 9-year risk of prostate cancer death: **11.9%** (Aalen–Johansen) vs
  **16.6%** (naive 1 − KM), a **39% overstatement** (95% CI 36–43%).
- In 22 grade–stage–age cells the overstatement ranged from 8% to 96%, and
  it rose with competing mortality (Spearman ρ = 0.72).
- Stage T2: cause-specific HR 1.14 (0.95–1.35) but subdistribution HR 1.21
  (1.02–1.46), because T2 men die less often of other causes. The two scales
  answer different questions.

## Run it

```bash
make install && make run && make test && make paper     # run takes under a minute
```

## Layout

| Path | Content |
|---|---|
| `src/p003/competing.py` | Aalen–Johansen, naive KM, censoring KM, Fine–Gray (weighted counting process, aggregated), Breslow baseline, cause-specific Cox |
| `src/p003/pipeline.py` | Analysis, bootstrap intervals, figures, tables |
| `tests/` | Estimators checked against identities and an independent implementation |
| `paper/` | Manuscript source and PDF |

## Data

`rd:asaur/prostateSurvival` (Rdatasets mirror). Status 0 = censored, 1 =
prostate cancer death, 2 = other death; time in months (max 119).
