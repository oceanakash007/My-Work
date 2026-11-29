# 009 · Cost sharing and medical care: reanalysis of the RAND Health Insurance Experiment

The only large randomised trial of health insurance cost sharing (1974–1982):
20,190 person-years from 5,912 people at 6 US sites, randomised to free care,
25%, 50% or 95% coinsurance, or an individual-deductible plan.

**Real data** (public-use extract, R `sampleSelection` package). Every number
is produced by `make run`.

## Main findings (95% coinsurance vs free care)

- Any use of care: **−19.7 percentage points** (−22.2 to −17.2).
- Physician visits: rate ratio **0.65** (0.58–0.73).
- Any hospital admission: −2.5 points (−3.9 to −1.1).
- Predicted mean spending: $198 → $129, **−35%** (−46% to −25%).
- Arc elasticity (25% vs 95% plans): **−0.20** (−0.38 to −0.04), reproducing
  the classic RAND figure, with a wide interval.

## Run it

```bash
make install && make run && make test && make paper     # run takes about 3 minutes
```

## Layout

| Path | Content |
|---|---|
| `src/p009/hie.py` | Plan coding, design matrix with site/year fixed effects, clustered plan effects, two-part models, arc elasticity |
| `src/p009/pipeline.py` | Descriptives, plan effects, two-part predictions with person bootstrap, figures |
| `tests/` | Plan coding, recovery of simulated plan effects, two-part predictions, elasticity formula |
| `paper/` | Manuscript |
