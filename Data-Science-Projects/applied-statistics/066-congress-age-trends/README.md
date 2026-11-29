# 066 · The ageing of the US Congress, 1947–2013: older entrants or longer careers?

18,631 member–Congress records, 80th–113th Congress. Mean ages, newcomer ages, prior service,
member-clustered trend models.

**Real data** (R `fivethirtyeight::congress_age`). `make run` ~2 seconds.

## Main findings

- House 52.1 → 56.4; Senate 56.8 → 61.7 (1947–57 vs 2005–13). Senate 70+: 13% → 22%.
- Trend +0.57 years/decade (0.39–0.75).
- House entrants 46.0 → 49.2; Senate entrants unchanged (53.8 → 53.3) → Senate ageing is longer careers.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p066/tenure.py` | Prior service, newcomer and left-censoring flags |
| `src/p066/pipeline.py` | Summaries, trend models, figure |
| `tests/` | Service counting |
| `paper/` | Manuscript |
