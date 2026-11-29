### The six most frequently inspected business names: reported number of locations versus inspection records

| Business name | Inspections in data | Reported 'number of locations' | Years observed |
|---|---|---|---|
| MCDONALD'S | 349 | 646 | 15 |
| SICILY'S PIZZA | 187 | 323 | 15 |
| PEKING WOK | 162 | 271 | 13 |
| GALLO'S MEXICAN RESTAURANT | 161 | 274 | 14 |
| DING HOW RESTAURANT | 125 | 196 | 13 |
| DRAGON RESTAURANT | 124 | 191 | 13 |

### Score changes after a business-year compared with the change expected from regression to the mean

| Group | Business-years | Current mean | Next mean | Observed change | Change expected from regression to the mean | Excess improvement | Lower 95% | Upper 95% |
|---|---|---|---|---|---|---|---|---|
| Poor year (mean < 90) | 770 | 86.3 | 91.8 | +5.52 | +1.51 | +4.01 | +3.64 | +4.39 |
| Other years | 8,321 | 97.4 | 96.9 | -0.50 | -1.63 | +1.13 | +1.04 | +1.22 |
| All | 9,091 | 96.5 | 96.5 | +0.01 | -1.36 | +1.38 | +1.30 | +1.45 |

_Expected next mean = next year's overall mean + reliability-shrunk current deviation, reliability = between / (between + within / n). Bootstrap over businesses._

### Key quantities

| Quantity | Value |
|---|---|
| n | 27,178 |
| n_bus | 1,618 |
| years | 2000-2019 |
| missing_years | 2010, 2011, 2012, 2013, 2014 |
| pct_perfect | 28 |
| mean_score | 93.6 |
| pct_below90 | 23.1 |
| min_score | 66 |
| n_weekend | 210 |
| corr_nloc_rows | 0.97 |
| ratio_nloc_rows | 1.55 |
| mcd_rows | 349 |
| mcd_nloc | 646 |
| single_site_median_nloc | 38 |
| mean_early | 93.5 |
| mean_late | 93.8 |
| perfect_early | 28 |
| perfect_late | 27 |
| vc_between_sd | 4.26 |
| vc_within_sd | 4.39 |
| icc | 0.49 |
| rel_one | 0.49 |
| rel_five | 0.83 |
| weekend | -0.08 |
| weekend_ci | -0.08 (95% CI -1.28 to 1.11) |
| weekend_raw | 2.10 |
| n_pairs | 9,091 |
| n_poor | 770 |
| poor_obs | 5.5 |
| poor_pred | 1.5 |
| poor_excess | 4.01 |
| poor_excess_ci | 4.01 (95% CI 3.64 to 4.39) |
| pct_rtm | 27 |
| other_excess | 1.13 |
| excess_diff | 2.88 |
| excess_diff_ci | 2.88 (95% CI 2.47 to 3.31) |
| runtime_min | 0.4 |
