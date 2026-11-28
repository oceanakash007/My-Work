# 034 · Market regimes in 138 years of the Dow Jones: hidden Markov models

7,220 weekly DJIA returns (1885–2023). Gaussian HMMs with 1–4 states (own
Baum–Welch/Viterbi implementation), BIC, and out-of-sample predictive log
scores for 1980–2023 with parameters frozen at 1979.

**Real data** (R `stevedata::DJIA` via Rdatasets). `make run` takes ~5 minutes.

## Main findings

- BIC and out-of-sample scores both pick **3 regimes**.
- Calm (10% vol, 40-week duration, 51% of weeks), normal (18%, 24 weeks),
  turbulent (40% vol, −0.83%/week mean, 14 weeks, 6% of weeks).
- Turbulent weeks: 42% of the 1930s, 0% of the 1950s; also 1974, 1987, 2000–01, 2008–09, 2020.
- Out of sample, the 3-state HMM beats an i.i.d. Student t by 0.049 log points per week (z = 7.1).

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p034/hmm.py` | Scaled forward–backward, EM with restarts, Viterbi, predictive log density |
| `src/p034/pipeline.py` | Weekly returns, model selection, regime table, timeline figure |
| `tests/` | Parameter and path recovery on a simulated 2-state chain; BIC/predictive selection |
| `paper/` | Manuscript |
