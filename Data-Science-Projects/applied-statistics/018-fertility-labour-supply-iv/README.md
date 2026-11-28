# 018 · A third child and mothers' labour supply (sibling-sex IV)

Reanalysis of Angrist & Evans (1998): 254,654 married women aged 21–35 in the
1980 US Census. Whether the first two children are the same sex instruments
for having a third child.

**Real data** (R `AER::Fertility` via Rdatasets). Every number is produced by `make run` (under a minute).

## Main findings

- First stage: same-sex pair raises P(third child) by **6.8 pp** (robust F = 1,290).
- 2SLS: a third child cuts work by **5.8 weeks** (3.4–8.3) and the probability
  of working by **13.0 pp** (7.4–18.6); OLS is similar (Hausman p = 0.74).
- Anderson–Rubin 95% interval −8.24 to −3.38 weeks.
- **Warning sign:** two boys → −8.6 weeks, two girls → −3.6 weeks;
  overidentification p = 0.05 (weeks), 0.01 (any work). Either exclusion fails
  or effects are heterogeneous.
- Compliers: 6.8% of mothers; older and less often African American.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p018/iv.py` | Data preparation, 2SLS, robust first-stage F, Anderson–Rubin inversion, complier means, Wald estimator |
| `src/p018/pipeline.py` | Balance, first stage, OLS/2SLS, overidentification, compliers, subgroups, figures |
| `tests/` | Simulated confounded data: IV recovers the effect, AR interval covers it |
| `paper/` | Manuscript |
