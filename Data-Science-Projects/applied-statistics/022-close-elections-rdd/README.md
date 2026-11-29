# 022 · Do voters affect or elect policies? Close US House elections RDD

Reanalysis of Lee, Moretti & Butler (2004): 13,566 representative-terms,
1948–1990. Local linear regression discontinuity at 50% Democratic vote share,
the elect/affect decomposition with cluster-bootstrap intervals, bandwidth
sensitivity and validity checks.

**Real data** (R `causaldata::close_elections_lmb` via Rdatasets). Runs in seconds via `make run`.

## Main findings

- Party effect on ADA liberalism score: **+46.6** points (42.4–50.3).
- Incumbency: +42.4 pp chance of winning next time; +9.5 pp vote share.
- Next-term effect 18.3 = elect **19.8** + affect **−1.5** (−4.5 to 1.1):
  voters *elect*, they don't *affect*. Stable over bandwidths 0.02–0.50 and eras.
- **Validity warning:** lagged Democratic vote share (+3.0 pp) and lagged win
  (+9.3 pp) jump at the threshold, echoing Caughey & Sekhon (2011). The density test passes.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p022/rdd.py` | Local polynomial RD (shared design with project 019) |
| `src/p022/decompose.py` | LMB decomposition, district cluster bootstrap, density check |
| `src/p022/pipeline.py` | Estimates, sensitivity, eras, placebo outcomes, figures |
| `tests/` | Simulated elect-only and affect scenarios |
| `paper/` | Manuscript |
