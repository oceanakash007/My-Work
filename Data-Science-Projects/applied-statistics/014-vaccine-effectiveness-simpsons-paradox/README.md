# 014 · Simpson's paradox in COVID-19 case fatality by vaccination status

268,166 Delta-variant cases in England (PHE Technical Briefing 20). The crude
death rate is **higher** among vaccinated cases, but **lower** within every age
group. This project measures the reversal, decomposes it, and tests whether
residual confounding could change the conclusion.

**Real data** (R `openintro` package via Rdatasets). Every number is produced by `make run`.

## Main findings

- Crude risk ratio (vaccinated vs unvaccinated) **2.45** (2.11–2.85).
- Under 50: **0.72** (0.43–1.20). 50 and over: **0.28** (0.24–0.33).
  Mantel–Haenszel **0.32** (0.28–0.38).
- Cause: 23.3% of vaccinated cases were aged 50+, versus 2.3% of unvaccinated.
  Kitagawa decomposition: +0.24 points crude = −0.56 (within-age) + 0.80 (composition).
- Bias analysis: residual age confounding within the 50+ band makes the
  protective association *stronger*. To explain it away, vaccinated cases
  would need to be 9 years *younger*.
- Caveat stated in the paper: these are risks among infected people, so they
  are not vaccine effectiveness against death (which is larger).

## Run it

```bash
make install && make run && make test && make paper     # under a minute
```

## Layout

| Path | Content |
|---|---|
| `src/p014/strat.py` | 2×2×K tables, Katz RR, Mantel–Haenszel (Greenland–Robins), Cochran Q, direct standardisation, Kitagawa, age-shift bias correction, E-value, simulation |
| `src/p014/pipeline.py` | Full analysis, tables and figures |
| `tests/` | Known-value checks, decomposition identity, paradox reproduction |
| `paper/` | Manuscript |
