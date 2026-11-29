# 080 · Genotype, environment and stability in unbalanced Texas maize trials, 2000–2010

14,247 plots, 847 hybrids, 107 environments. REML variance components on cell means, entry-mean heritability,
model-based environment index, Finlay–Wilkinson stability for 12 widely tested hybrids.

**Real data** (R `agridat::barrero.maize`). `make run` ~5 seconds.

## Main findings

- 40% of hybrids tested in one environment only (median 2).
- σ²g 0.60, σ²ge 0.28, plot error 0.90 → h² 0.55 (1 env), 0.92 (10 env).
- Environment effects span 14.8 Mg/ha; location explains 66%, year 9%.
- FW slopes 0.94–1.12 with a model-based index; a naive index is 38% too narrow and inflates slopes.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p080/fw.py` | Environment index and Finlay–Wilkinson regression |
| `src/p080/pipeline.py` | Mixed model, heritability, index decomposition, stability, figure |
| `tests/` | FW slope recovery |
| `paper/` | Manuscript |
