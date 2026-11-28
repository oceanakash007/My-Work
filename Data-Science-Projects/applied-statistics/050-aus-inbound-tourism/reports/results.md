### Seasonality, trend, growth and Lunar New Year effect by country of residence, 2005-2019

| Country | Seasonal strength | Trend strength | Peak month | Growth 2010-19 (%/yr) | LNY effect (%) | LNY 95% CI |
|---|---|---|---|---|---|---|
| Hong Kong | 0.71 | 0.84 | Dec | +8.6 | +61 | +40 to +86 |
| China | 0.88 | 0.97 | Feb | +13.7 | +49 | +42 to +56 |
| Singapore | 0.93 | 0.92 | Dec | +6.8 | +36 | +27 to +45 |
| Malaysia | 0.83 | 0.92 | Dec | +6.1 | +30 | +13 to +49 |
| Other Asia | 0.76 | 0.98 | Dec | +11.7 | +14 | +8 to +20 |
| New Zealand | 0.94 | 0.86 | Oct | +2.5 | +0 | -4 to +5 |
| Other world | 0.94 | 0.95 | Dec | +4.2 | -1 | -9 to +8 |
| Indonesia | 0.81 | 0.86 | Jun | +6.9 | -1 | -18 to +20 |
| USA | 0.95 | 0.97 | Dec | +6.1 | -1 | -6 to +4 |
| MENA | 0.96 | 0.91 | Jul | +1.8 | -1 | -10 to +8 |
| Germany | 0.98 | 0.85 | Dec | +2.5 | -1 | -6 to +4 |
| Japan | 0.91 | 0.91 | Aug | +2.6 | -2 | -8 to +4 |
| Canada | 0.98 | 0.90 | Dec | +3.8 | -3 | -9 to +3 |
| Other Europe | 0.98 | 0.85 | Dec | +3.1 | -3 | -9 to +2 |
| France | 0.97 | 0.97 | Dec | +3.3 | -4 | -11 to +4 |
| India | 0.90 | 0.99 | Dec | +12.5 | -5 | -9 to +1 |
| Thailand | 0.91 | 0.75 | Apr | +3.6 | -5 | -13 to +3 |
| United Kingdom | 0.98 | 0.31 | Dec | +0.7 | -5 | -17 to +9 |
| South Korea | 0.80 | 0.80 | Dec | +2.8 | -11 | -17 to -5 |

_Strengths from robust STL decomposition of log arrivals. LNY effect: percentage change in arrivals for a month containing the whole 15-day Spring Festival window, from an airline SARIMA model with the regressor._

### 12-month-ahead forecast accuracy (19 countries, 4 origins)

| Method | MASE (all) | MASE (LNY markets) | MASE (LNY markets, Jan-Feb) | MASE (other markets) | MASE (other, Jan-Feb) |
|---|---|---|---|---|---|
| Seasonal naive | 1.293 | 1.405 | 2.058 | 1.253 | 1.172 |
| Holt-Winters (damped) | 1.033 | 1.116 | 1.544 | 1.004 | 0.791 |
| Airline SARIMA | 0.954 | 1.116 | 1.323 | 0.896 | 0.720 |
| Airline SARIMA + Lunar New Year | 0.921 | 0.999 | 0.817 | 0.893 | 0.713 |

_MASE scaled by in-sample seasonal naive error. LNY markets: China, Hong Kong, Singapore, Malaysia, South Korea._

### Key quantities

| Quantity | Value |
|---|---|
| n_countries | 19 |
| n_purposes | 6 |
| first | January 2005 |
| last | December 2019 |
| total_2019 | 9.5 |
| china_share_2019 | 15 |
| lny_china | +49 |
| lnyci_china | +49 |
| lnyci_china_ci | +49 (95% CI +42 to +56) |
| growth_china | +13.7 |
| lny_hong | +61 |
| lnyci_hong | +61 |
| lnyci_hong_ci | +61 (95% CI +40 to +86) |
| growth_hong | +8.6 |
| lny_japan | -2 |
| lnyci_japan | -2 |
| lnyci_japan_ci | -2 (95% CI -8 to +4) |
| growth_japan | +2.6 |
| lny_malaysia | +30 |
| lnyci_malaysia | +30 |
| lnyci_malaysia_ci | +30 (95% CI +13 to +49) |
| growth_malaysia | +6.1 |
| lny_new | +0 |
| lnyci_new | +0 |
| lnyci_new_ci | +0 (95% CI -4 to +5) |
| growth_new | +2.5 |
| lny_singapore | +36 |
| lnyci_singapore | +36 |
| lnyci_singapore_ci | +36 (95% CI +27 to +45) |
| growth_singapore | +6.8 |
| lny_south | -11 |
| lnyci_south | -11 |
| lnyci_south_ci | -11 (95% CI -17 to -5) |
| growth_south | +2.8 |
| lny_usa | -1 |
| lnyci_usa | -1 |
| lnyci_usa_ci | -1 (95% CI -6 to +4) |
| growth_usa | +6.1 |
| lny_united | -5 |
| lnyci_united | -5 |
| lnyci_united_ci | -5 (95% CI -17 to +9) |
| growth_united | +0.7 |
| n_lny_sig | 6 |
| n_lny_sig_markets | 4 |
| n_lny_markets | 5 |
| seas_max_country | Other Europe |
| seas_min_country | Hong Kong |
| seas_max | 0.98 |
| seas_min | 0.71 |
| mase_all_snaive | 1.293 |
| mase_lnym_snaive | 1.405 |
| mase_lnyjf_snaive | 2.058 |
| mase_oth_snaive | 1.253 |
| mase_othjf_snaive | 1.172 |
| mase_all_hw | 1.033 |
| mase_lnym_hw | 1.116 |
| mase_lnyjf_hw | 1.544 |
| mase_oth_hw | 1.004 |
| mase_othjf_hw | 0.791 |
| mase_all_sarima | 0.954 |
| mase_lnym_sarima | 1.116 |
| mase_lnyjf_sarima | 1.323 |
| mase_oth_sarima | 0.896 |
| mase_othjf_sarima | 0.720 |
| mase_all_lny | 0.921 |
| mase_lnym_lny | 0.999 |
| mase_lnyjf_lny | 0.817 |
| mase_oth_lny | 0.893 |
| mase_othjf_lny | 0.713 |
| best_all | Airline SARIMA + Lunar New Year |
| d_lny_sarima_lnyjf | -0.507 |
| d_lny_sarima_lnyjf_ci | -0.507 (95% CI -0.959 to -0.086) |
| d_lny_sarima_othjf | -0.007 |
| d_lny_sarima_othjf_ci | -0.007 (95% CI -0.053 to +0.034) |
| d_lny_sarima_lnym | -0.117 |
| d_lny_sarima_lnym_ci | -0.117 (95% CI -0.237 to +0.017) |
| d_sarima_snaive | -0.339 |
| d_sarima_snaive_ci | -0.339 (95% CI -0.474 to -0.216) |
| china_corr | 0.96 |
| runtime_min | 0.7 |
