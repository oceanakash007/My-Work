# 020 · Returns to schooling and the racial wage gap across the wage distribution

28,155 men from the March 1988 CPS. Mincer quantile regressions at 11
quantiles, bootstrap tests of differences between quantiles, credential
effects, and a Machado–Mata decomposition of the Black–white gap.

**Real data** (R `AER::CPS1988` via Rdatasets). Every number is produced by `make run` (about 2 minutes).

## Main findings

- OLS return 8.4 log points per year. Quantile returns rise from 8.1 (p10) to
  8.9 (median) and stay flat (8.7 at p90): 90–10 difference +0.6 (0.1–1.2),
  90–50 difference −0.2 (−0.5 to 0.2). The answer to "larger at the top?" is **no**.
- Credential premiums at the median: high school +8.0%, college +11.2%.
- African American men earn ~20% less than comparable white men at **every** quantile.
- Machado–Mata: 63–77% of the gap is in coefficients (unexplained) rather than characteristics.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p020/qr.py` | Mincer design, quantile regression, pairs bootstrap, Machado–Mata simulation |
| `src/p020/pipeline.py` | Coefficient profiles, tests, sheepskin effects, decomposition, figures |
| `tests/` | Heteroskedastic simulation with known quantile slopes; MM identity check |
| `paper/` | Manuscript |
