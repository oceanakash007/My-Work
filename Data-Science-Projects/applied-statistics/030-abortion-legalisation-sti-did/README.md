# 030 · Early abortion repeal and teenage gonorrhoea: event-study DiD with five treated states

Reanalysis of Cunningham & Cornwell (2013): state-year gonorrhoea rates
1985–2000. Event-study difference-in-differences for Black women 15–19, a
triple difference against women 25–29, and few-cluster inference.

**Real data** (R `causaldata::abortion` via Rdatasets). `make run` takes ~1 minute.

## Main findings

- DiD coefficients negative in all 7 exposure years (1986–92), peaking in 1989,
  then fading after 1992 — the predicted rise-and-fall.
- Pooled 1986–92 DiD −0.46 log points (≈ −37%); DDD −0.29 (≈ −25%).
- **Inference is fragile with 5 treated states:** wild cluster bootstrap p =
  0.40 (DiD) and 0.07 (DDD); randomisation inference p = 0.07.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p030/panel.py` | Weighted multi-way demeaning, cluster SEs, wild cluster bootstrap |
| `src/p030/pipeline.py` | Event study, pooled DiD, DDD, randomisation inference, figure |
| `tests/` | Three-way FE recovery |
| `paper/` | Manuscript |
