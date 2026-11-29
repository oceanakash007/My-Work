# 021 · The US gender income gap, 1974–2018: Oaxaca–Blinder by period

23,908 full-time workers aged 25–64 in the General Social Survey. Twofold
Oaxaca–Blinder decompositions (pooled/Neumark reference) for five periods,
with and without occupation, plus detailed contributions and year-by-year gaps.

**Real data** (R `stevedata::gss_wages` via Rdatasets). Every number is produced by `make run` (under a minute).

## Main findings

- Gap in log annual income: **0.70** (1974–79) → **0.34** (2010–18), i.e. women
  earning ~51% → ~29% less.
- Measured characteristics explain little at any time (11% at most); the
  narrowing came mainly from the **unexplained** part (−27 log points).
- Education flipped from widening (+0.008) to narrowing (−0.032) the gap as
  women overtook men in degrees (41% vs 36%).
- Caveats: income is bracketed and annual (includes hours); occupation has only 11 groups.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p021/oaxaca.py` | Sample, design matrix, pooled twofold decomposition with detailed groups, bootstrap |
| `src/p021/pipeline.py` | Period decompositions, changes, yearly gaps, figures |
| `tests/` | Additivity and recovery of a known unexplained gap |
| `paper/` | Manuscript |
