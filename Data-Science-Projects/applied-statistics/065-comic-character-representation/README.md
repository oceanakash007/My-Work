# 065 · Gender representation among Marvel and DC characters, 1935–2013

21,821 characters (fan-wiki census). Female share of new characters over time; villain status, death and
appearances by gender, adjusted for era and publisher.

**Real data** (R `openintro::comics`, FiveThirtyEight). `make run` ~2 seconds.

## Main findings

- 26% female overall; new characters 15% female in the 1960s → 32% in the 2000s, then flat.
- Female characters: villain OR 0.43, deceased OR 0.75, appearances RR 1.42.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p065/dates.py` | Parser for mixed Marvel/DC first-appearance formats |
| `src/p065/pipeline.py` | Trend and outcome models, tables, figure |
| `tests/` | Date parsing incl. century pivot |
| `paper/` | Manuscript |
