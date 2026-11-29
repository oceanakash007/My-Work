# 069 · Predicting Bundesliga results: Poisson, Dixon–Coles and Elo

14,018 matches (1963–2008); 2,754 test matches 2000–2008 forecast round by round with only earlier data.
Base rates, Elo + ordered logit, time-weighted Poisson attack/defence, Dixon–Coles. Scored by RPS, log loss, accuracy.

**Real data** (R `vcd::Bundesliga`). `make run` ~30 seconds.

## Main findings

- RPS: Elo 0.2084 < Poisson 0.2145 ≈ Dixon–Coles 0.2146 < base rates 0.2240.
- Elo beats Dixon–Coles by 0.0062 (0.0034–0.0088); DC correction adds nothing (ρ ≈ −0.01).
- DC draw probabilities over-dispersed (predicted 0.17–0.32 vs observed 0.21–0.26).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p069/football.py` | Score matrix with DC adjustment, outcome probabilities, RPS, Elo expectation |
| `src/p069/pipeline.py` | Elo history, rolling refits, evaluation, figure |
| `tests/` | Probability sums, DC draw effect, RPS bounds, Elo symmetry |
| `paper/` | Manuscript |
