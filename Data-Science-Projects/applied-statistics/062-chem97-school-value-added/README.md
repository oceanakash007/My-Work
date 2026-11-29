# 062 · School value-added in A-level chemistry: how much can league tables tell us?

31,022 pupils, 2,410 schools (England, 1997). REML random-intercept models: raw, value-added (prior GCSE),
contextual; BLUPs with posterior SDs; rank uncertainty by simulation.

**Real data** (R `mlmRev::Chem97` via Rdatasets). `make run` ~10 seconds.

## Main findings

- School ICC 25.3% raw → 18.8% value-added.
- Raw vs value-added rank correlation 0.74; top-10% overlap only 31%.
- Only 19% of schools (43% of schools with 20+ pupils) distinguishable from average; median rank interval spans 47% of the table.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p062/va.py` | Random-intercept fit, BLUPs and posterior SDs |
| `src/p062/pipeline.py` | Three models, ranking comparisons, uncertainty, figure |
| `tests/` | Variance-component and BLUP recovery on simulated schools |
| `paper/` | Manuscript |
