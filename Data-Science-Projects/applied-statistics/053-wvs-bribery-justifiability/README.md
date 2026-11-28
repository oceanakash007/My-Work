# 053 · When can countries be ranked on an ordinal scale? Bribe-taking justifiability (WVS)

330,664 answers, 97 countries, 235 country-waves (1981–2014). Distributional summaries, pairwise
first-order stochastic dominance (exact and with sampling tolerance), and mean rankings under
concave vs convex monotone rescorings (Bond & Lang 2019 logic).

**Real data** (R `stevedata::wvs_justifbribe` via Rdatasets). `make run` ~5 seconds.

## Main findings

- 74% answer "never justifiable"; median = 1 in 94% of country-waves; heaping at 5 and 10.
- 55% of 4,656 country pairs ordered by exact dominance (80% allowing for sampling error).
- 11% of significantly different means are not dominance-ordered.
- Mean order flips under rescoring for 24% of pairs (0 among exactly dominance-ordered pairs); El Salvador moves rank 92 → 22.
- 31% of wave-to-wave changes: "any" vs "6–10" shares move in opposite directions.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p053/ordinal.py` | Empirical CDFs, dominance with tolerance, rescored means |
| `src/p053/pipeline.py` | Summaries, pairwise analysis, within-country changes, figure |
| `tests/` | Dominance detection; reversal under rescoring only without dominance |
| `paper/` | Manuscript |
