# 074 · Extreme daily rainfall return levels: POT (GPD) vs annual maxima (GEV)

17,531 daily totals (48 years, SW England; Coles 2001). Threshold diagnostics, GPD above 30 mm (with/without
declustering), GEV on annual maxima, year-block bootstrap intervals.

**Real data** (R `texmex::rain`). `make run` ~2.5 minutes.

## Main findings

- GPD: ξ = +0.184, σ = 7.44 (152 exceedances); exponential tail rejected (p = 0.032).
- 100-year daily rainfall: GPD 106 mm (78–149), GEV 102 mm (78–167); GEV interval 1.3× wider.
- Declustering changes little (145 clusters).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p074/evt.py` | Runs declustering, GPD fit, return levels, mean excess |
| `src/p074/pipeline.py` | Threshold table, POT and GEV fits, bootstrap, figure |
| `tests/` | GPD recovery, return-level identity, declustering |
| `paper/` | Manuscript |
