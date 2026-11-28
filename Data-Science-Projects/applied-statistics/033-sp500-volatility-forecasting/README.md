# 033 · S&P 500 volatility and one-day Value-at-Risk, 1990–2018

Daily S&P 500 returns from 1950. Out-of-sample 99% and 95% VaR for 7,292 days
from historical simulation, EWMA, GARCH-t, GJR-GARCH-t and a HAR model on the
high–low range with filtered historical simulation.

**Real data** (R `openintro::sp500_1950_2018` via Rdatasets). `make run` takes ~10 s.

## Main findings

- 99% violations: HS 1.55%, EWMA 2.08%, GARCH 1.54%, GJR 1.36%, HAR 1.22% (only HAR passes Kupiec).
- HS and EWMA violations cluster (Christoffersen fails); GARCH-family do not.
- GJR-GARCH-t: best 99% tick loss and QLIKE; HAR best at 95%.
- Sept 2008–Mar 2009: HS violated on 11% of days vs 2.1% for GJR.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p033/var.py` | Parkinson variance, EWMA, HAR design, Kupiec/Christoffersen tests, tick and QLIKE losses |
| `src/p033/pipeline.py` | Rolling re-estimation, VaR forecasts, backtests, crisis window, figure |
| `tests/` | Test sizes/power, tick-loss optimality, HAR construction |
| `paper/` | Manuscript |
