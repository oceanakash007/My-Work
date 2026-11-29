# 068 · How much do wins cost? Payroll and winning in MLB, 1985–2016

890 team-seasons (1994 strike season excluded). Win% on log relative payroll by era, with/without franchise
FE; efficiency (residual wins) and persistence; Pythagorean check.

**Real data** (R `Lahman::Salaries`, `Lahman::Teams`). `make run` ~2 seconds.

## Main findings

- Doubling relative payroll: +3.8 wins (1985–94), +9.3 (1995–2005), +7.0 (2006–16); R² ≤ 0.20.
- Within-franchise slopes smaller. Efficiency persistence r = 0.32; Oakland most efficient (+5.9 wins/season).
- Payroll doesn't buy "luck" beyond run differential.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p068/payroll.py` | Team payroll, relative payroll, Pythagorean expectation |
| `src/p068/pipeline.py` | Era models, efficiency, figure |
| `tests/` | Relative payroll arithmetic |
| `paper/` | Manuscript |
