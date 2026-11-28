# 060 · Weekday, holiday and seasonal effects in 70 million US births, 1969–1988

7,305 daily national counts. Quasi-Poisson model: year effects, decade-specific weekday effects,
10 Fourier pairs, and 13 special-day indicators (holidays via the `holidays` package).

**Real data** (R `mosaicData::Birthdays` via Rdatasets). `make run` ~5 seconds.

## Main findings

- Sunday deficit −16.4% (1970s) → −19.9% (1980s); Saturday −11.3% → −16.5%.
- Holidays −12% to −20% (Thanksgiving −19.7%, Christmas −18.0%); 26–31 Dec +5.2%.
- Friday the 13th −2.7%, Halloween −2.5%, Valentine's Day +4.2%.
- Seasonal peak in September (amplitude 13.7%).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p060/calendar.py` | Fourier terms and special-day indicators |
| `src/p060/pipeline.py` | Quasi-Poisson model, weekday/special-day tables, figure |
| `tests/` | Holiday and Friday-13th indicators on known dates |
| `paper/` | Manuscript |
