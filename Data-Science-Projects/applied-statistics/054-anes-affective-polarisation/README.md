# 054 · Affective polarisation in the US, 1978–2012 (ANES party thermometers)

27,199 partisans (incl. leaners), 16 ANES surveys. In-party vs out-party ratings, respondent-clustered trends,
Kitagawa shift-share decomposition (partisan-strength composition vs within-group change), heterogeneity
by education/interest/age, and panel stability.

**Real data** (R `stevedata::anes_partytherms` via Rdatasets). `make run` ~15 seconds.

## Main findings

- Gap +16.3 points (1978–82 → 2008–12); out-party −17.0, in-party −0.7 → negative partisanship.
- Out-party rated ≤20: 12% → 41%.
- Composition (more strong partisans) explains only 19% of the rise; gaps widen within every strength group.
- Faster growth among the politically interested (+1.4/decade); no college difference. Panel r = 0.50.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p054/polar.py` | Partisan coding, in/out-party gap, shift-share decomposition |
| `src/p054/pipeline.py` | Trends, decomposition + bootstrap, heterogeneity, panel, figure |
| `tests/` | Coding of in/out party; decomposition identities |
| `paper/` | Manuscript |
