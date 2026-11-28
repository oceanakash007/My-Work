# 019 · Veterans' mortgage subsidies and home ownership: RD vs kink

214,144 men by quarter of birth around the Korean War service cutoff (Fetter
2013 data, from *The Effect*). Fuzzy regression discontinuity estimates the
effect of veteran status (and GI Bill mortgage eligibility) on home ownership;
a regression kink design checks it.

**Real data** (R `causaldata::mortgages` via Rdatasets). Every number is produced by `make run` (seconds).

## Main findings (a cautionary result)

- First stage −12.1 pp (−17.3 to −7.0); reduced form −2.3 pp.
- Fuzzy RD: veteran status raises ownership by **18.6 pp** (4.7–32.6); 15.9–18.6
  for bandwidths ≥ 12 quarters.
- But: the first stage is mostly a **slope change**, narrow bandwidths blow up
  (71 pp at h = 4), and the **regression kink design finds ≈ 3 pp** (−17 to 23).
- Balance (race) and density checks pass; 2 of 7 placebo cutoffs show small jumps.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p019/rdd.py` | Kernel-weighted local polynomial RD, fuzzy RD with stacked delta-method SEs, regression kink |
| `src/p019/pipeline.py` | Main estimates, robustness, bandwidths, placebos, RKD, figures |
| `tests/` | Recovery of known jumps, fuzzy ratios and kinks in simulated data |
| `paper/` | Manuscript |
