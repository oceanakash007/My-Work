# 079 · Removing a keystone competitor: kangaroo rat exclosures at Portal, 1977–2002

34,247 rodent captures; 4 long-term kangaroo rat exclosures vs 8 controls; quasi-Poisson with year FE and
plot clustering in three periods; compensation index.

**Real data** (R `ratdat::surveys`, `plots`, `species`). `make run` ~2 seconds.

## Main findings

- Kangaroo rats reduced >90% on exclosures (RR 0.04–0.09).
- Other rodents more abundant on exclosures (RR 1.5–2.0).
- Compensation in captures 22% (1977–87) → 58% (1997–2002), after *C. baileyi* (PB) arrived in 1995.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p079/community.py` | Plot-year summaries, Shannon diversity |
| `src/p079/pipeline.py` | Treatment effects by period, compensation, figure |
| `tests/` | Diversity and aggregation |
| `paper/` | Manuscript |
