### Mean absolute error of annual sunspot-number forecasts (73 origins, 1900-1972)

| Method | MAE h=1 | MAE h=3 | MAE h=6 | MAE h=11 | MAE (all h) | Skill vs climatology (%) |
|---|---|---|---|---|---|---|
| Climatology | 36.2 | 35.9 | 36.4 | 41.3 | 37.7 | +0 |
| Naive | 20.9 | 53.1 | 67.9 | 23.6 | 45.9 | -22 |
| Cycle naive (11 years earlier) | 23.6 | 23.3 | 22.1 | 23.6 | 23.1 | +39 |
| AR (AIC) | 12.0 | 18.8 | 20.5 | 24.8 | 20.3 | +46 |
| Harmonic + AR(2) | 13.2 | 24.0 | 27.1 | 30.9 | 26.0 | +31 |
| NNAR | 11.5 | 19.9 | 19.7 | 24.6 | 20.2 | +46 |
| Analog (nearest neighbours) | 16.8 | 22.1 | 23.6 | 32.0 | 24.4 | +35 |
| Combination (AR, harmonic, NNAR) | 11.4 | 19.1 | 20.1 | 24.9 | 20.4 | +46 |

_Models fitted to square-root annual means and back-transformed. Skill: percentage reduction in MAE relative to the training-period mean._

### Key quantities

| Quantity | Value |
|---|---|
| n_months | 2,820 |
| first_year | 1749 |
| last_year | 1983 |
| mean_annual | 51.3 |
| max_annual | 189.8 |
| max_year | 1957 |
| spec_period | 11.2 |
| n_origins | 73 |
| ar_order_median | 9 |
| mae_clim | 37.7 |
| maeone_clim | 36.2 |
| maesix_clim | 36.4 |
| maeeleven_clim | 41.3 |
| skill_clim | +0 |
| mae_naive | 45.9 |
| maeone_naive | 20.9 |
| maesix_naive | 67.9 |
| maeeleven_naive | 23.6 |
| skill_naive | -22 |
| mae_cyc | 23.1 |
| maeone_cyc | 23.6 |
| maesix_cyc | 22.1 |
| maeeleven_cyc | 23.6 |
| skill_cyc | +39 |
| mae_ar | 20.3 |
| maeone_ar | 12.0 |
| maesix_ar | 20.5 |
| maeeleven_ar | 24.8 |
| skill_ar | +46 |
| mae_harm | 26.0 |
| maeone_harm | 13.2 |
| maesix_harm | 27.1 |
| maeeleven_harm | 30.9 |
| skill_harm | +31 |
| mae_nnar | 20.2 |
| maeone_nnar | 11.5 |
| maesix_nnar | 19.7 |
| maeeleven_nnar | 24.6 |
| skill_nnar | +46 |
| mae_analog | 24.4 |
| maeone_analog | 16.8 |
| maesix_analog | 23.6 |
| maeeleven_analog | 32.0 |
| skill_analog | +35 |
| mae_comb | 20.4 |
| maeone_comb | 11.4 |
| maesix_comb | 20.1 |
| maeeleven_comb | 24.9 |
| skill_comb | +46 |
| best | NNAR |
| useful_h | 11 |
| first_nonsig_h | 12 |
| skill_comb_h1 | +68 |
| skill_comb_h1_ci | +68 (95% CI +48 to +97) |
| skill_comb_h3 | +47 |
| skill_comb_h3_ci | +47 (95% CI +38 to +61) |
| skill_comb_h5 | +46 |
| skill_comb_h5_ci | +46 (95% CI +38 to +59) |
| skill_comb_h8 | +40 |
| skill_comb_h8_ci | +40 (95% CI +32 to +52) |
| skill_comb_h11 | +40 |
| skill_comb_h11_ci | +40 (95% CI +30 to +50) |
| d_comb_ar | +0.1 |
| d_comb_ar_ci | +0.1 (95% CI -0.5 to +0.6) |
| skillcyc_comb_h1 | +51 |
| skillcyc_comb_h1_ci | +51 (95% CI +25 to +71) |
| skillcyc_comb_h5 | +12 |
| skillcyc_comb_h5_ci | +12 (95% CI -25 to +49) |
| skillcyc_comb_h11 | -6 |
| skillcyc_comb_h11_ci | -6 (95% CI -32 to +47) |
| d_nnar_ar | -0.1 |
| d_nnar_ar_ci | -0.1 (95% CI -1.0 to +0.8) |
| runtime_min | 1.7 |
