# 085 · Sixty years of presidential addresses: stable NMF topics and their trends

The corpus is NLTK `state_union`: 65 addresses by 11 presidents, 1945–2006, about 400k words and 4,683 paragraphs. The method is TF-IDF followed by NMF. The number of topics k is chosen by cross-seed stability (Hungarian matching, 8 initialisations). Address-level topic shares are regressed on year and party with president-clustered standard errors and BH control.

**Real data** (NLTK `state_union`). `make run` takes about 35 seconds.

## Main findings

- Stability is not monotone in k (k=6: 0.96, k=10: 0.84, k=20: 0.92). k=20 is selected, and 14 of its 20 topics have stability ≥ 0.9.
- 8 of 20 topics have significant linear trends (q<0.05).
  - Declining: labour, farm prices and production (−1.6 pp/decade); trade among free nations; national programmes and energy; peace and the Middle East.
  - Rising: a conversational register, "know, right, want, say" (+1.7 pp/decade); schools and children; taxation.
- Trend slopes are reproducible across seeds (mean r = 0.94; signs agree 89%).
- Only 2 topics differ by party after clustering by president: federal–local programmes and national programmes, both more prominent under Republican presidents. Apparent Democratic emphasis on education and welfare reform is not significant once clustering is accounted for.
- Data audit: the corpus includes several non-annual joint-session speeches (April 1945; second speeches in 1965, 1991 and 2001).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p085/topics.py` | NMF fit, Hungarian topic matching, stability, shares, top terms, BH |
| `src/p085/pipeline.py` | Paragraph corpus, k grid, trend and party regressions, seed robustness, heat map |
| `tests/` | Planted-topic recovery, matching, shares, BH |
| `paper/` | Manuscript |
