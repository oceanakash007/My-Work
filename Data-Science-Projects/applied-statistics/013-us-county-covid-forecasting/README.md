# 013 · County-level COVID-19 case forecasting at scale

Weekly cases for **3,221 US counties** (NYT data, 2.5M county-days). A single
global LightGBM model is compared with naive, four-week-mean and
state-growth-trend baselines over 10 rolling origins (257,631 out-of-sample
forecasts, Oct 2020 – May 2022), with analyses of *where* forecasts fail.

**Real data.** Every number is produced by `make run` (about 2 minutes).

## Main findings (a deliberately honest negative result)

- Every method is inaccurate: naive MAE 0.681 on the log scale (≈ 90% typical error).
- LightGBM improves on naive by only 0.033 (95% CI 0.000–0.062; DM p = 0.20)
  and **does not beat a one-line state-growth trend** (difference +0.003).
- Failures concentrate in small counties (MAE 0.75 vs 0.53), counties with
  intermittent reporting (0.77 vs 0.64) and Omicron (0.83).
- 80% intervals cover only 69% (55% during Omicron).
- Summed to states, the state-growth trend is the best method.

## Run it

```bash
make install && make run && make test && make paper
```

## Layout

| Path | Content |
|---|---|
| `src/p013/forecast.py` | Cumulative → weekly counts with correction handling, county/state/national features, baselines |
| `src/p013/pipeline.py` | Rolling origins, accuracy, failure analyses, bottom-up state evaluation, figures |
| `tests/` | Weekly differencing, hierarchy features without look-ahead, baselines |
| `paper/` | Manuscript |
