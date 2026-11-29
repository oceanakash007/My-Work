# 077 · Linear, not asymptotic: otolith growth of juvenile inanga and non-identifiable von Bertalanffy curves

86,739 daily increments from 494 juvenile *Galaxias maculatus* (Hutt and Wainuiomata rivers). Per-fish VB fits,
model-free growth measures, mixed model of increment width, river comparison.

**Real data** (R `fishdata::juvenile_growth`, `fishdata::juveniles`). `make run` ~15 seconds.

## Main findings

- Growth is near-linear (~1.6–1.7 µm/day); VB L∞ hits the bound for 51% of fish; L∞–k Spearman −0.91.
- No river difference in radius at day 100 (169.5 vs 169.2 µm, p 0.29) or growth decline.
- Recommendation: report growth rates, not VB parameters, for juvenile series.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p077/vb.py` | Bounded von Bertalanffy fitting |
| `src/p077/pipeline.py` | Per-fish fits, river comparisons, mixed model, figure |
| `tests/` | VB parameter recovery |
| `paper/` | Manuscript |
