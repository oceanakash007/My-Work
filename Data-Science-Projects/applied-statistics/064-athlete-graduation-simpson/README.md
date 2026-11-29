# 064 · Athletes, race and graduation: a Simpson's paradox

214,555 male students (3,823 football/basketball athletes), six-year graduation. Crude vs race-stratified
differences, Mantel–Haenszel RD/OR, standardisation, heterogeneity tests.

**Real data** (R `Stat2Data::AthleteGrad`, derived from Matheson 2007). `make run` ~2 seconds.

## Main findings

- Crude: athletes 53.8% vs 57.3% (−3.5 pp).
- Within race: Black 46.7% vs 35.0% (+11.7); White 62.3% vs 60.0% (+2.3).
- MH risk difference +7.2 pp (5.6–8.8); OR 1.35; larger advantage for Black athletes (p < 0.001).
- Driver: 54% of athletes vs 11% of non-athletes are Black.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p064/strat.py` | Cell tables, standardised and MH risk differences |
| `src/p064/pipeline.py` | Tables, estimators, heterogeneity, figure |
| `tests/` | Paradox construction and exact adjusted RD |
| `paper/` | Manuscript |
