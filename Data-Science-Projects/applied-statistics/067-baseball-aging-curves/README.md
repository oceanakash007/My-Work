# 067 · When do hitters peak? MLB aging curves and survivor bias

14,723 qualifying player-seasons (1980–2025). OPS aging curves by cross-section, delta method and
within-player fixed effects; selection model for continuing careers.

**Real data** (R `Lahman::Batting`, `Lahman::People`). `make run` ~5 seconds.

## Main findings

- Cross-section peaks at 35 (survivor bias); delta and fixed effects peak at 26.
- Decline to 35: delta −0.118 OPS vs fixed effects −0.045 (threshold-induced regression to the mean).
- Continuation strongly selected on OPS (OR 2.60 per 0.1); 80% at 30 vs 63% at 35.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p067/aging.py` | Season construction (PA, OPS, baseball age), delta-method curve |
| `src/p067/pipeline.py` | Three estimators, selection model, figure |
| `tests/` | Delta method on simulated careers; OPS/age arithmetic |
| `paper/` | Manuscript |
