### Inaugural addresses by era: length and complexity

| Era | Addresses | Median words | Words per sentence | Words per clause | Flesch-Kincaid grade | Words with 3+ syllables (%) | MATTR | We/us/our per 1,000 words |
|---|---|---|---|---|---|---|---|---|
| 1789--1849 | 16 | 1,948 | 43.2 | 32.9 | 20.2 | 17.3 | 0.509 | 17.6 |
| 1850--1899 | 12 | 2,662 | 31.5 | 28.8 | 15.4 | 15.9 | 0.503 | 18.3 |
| 1900--1949 | 13 | 1,881 | 23.5 | 21.0 | 11.7 | 14.1 | 0.491 | 44.9 |
| 1950--1999 | 12 | 1,964 | 20.6 | 18.1 | 9.4 | 10.7 | 0.486 | 59.7 |
| 2000--2025 | 7 | 2,107 | 18.9 | 16.2 | 9.2 | 12.0 | 0.503 | 62.9 |

_Clauses split additionally at semicolons and colons. MATTR: moving-average type-token ratio, window 500 words; addresses shorter than the window are excluded from MATTR._

### Trends in complexity measures over 1789--2025: rank correlation with year and a continuous broken-line fit

| Measure | Spearman rho | Break year | Approx. 95% set | Slope before (per century) | Slope after (per century) | R2 linear | R2 broken |
|---|---|---|---|---|---|---|---|
| Words per sentence | -0.88 | 1937 | 1820--1972 | -18.23 | -2.73 | 0.68 | 0.72 |
| Words per clause | -0.85 | 1953 | 1820--1990 | -10.14 | -5.62 | 0.67 | 0.68 |
| Flesch-Kincaid grade | -0.89 | 1954 | 1820--1990 | -7.74 | -0.63 | 0.71 | 0.74 |
| Words with 3+ syllables (%) | -0.65 | 1989 | 1820--1990 | -3.70 | +3.48 | 0.42 | 0.44 |
| MATTR | -0.26 | 1973 | 1930--1990 | -0.02 | +0.05 | 0.08 | 0.18 |
| We/us/our per 1,000 words | +0.83 | 1865 | 1828--1903 | +9.73 | +32.56 | 0.72 | 0.74 |

_Break year estimated by profile least squares; the approximate 95% set contains years whose likelihood-ratio statistic is below 3.84 (indicative only, as standard asymptotics do not hold for change points)._

### Key quantities

| Quantity | Value |
|---|---|
| n_addr | 60 |
| year_min | 1789 |
| year_max | 2025 |
| n_words | 140,978 |
| syl_cov | 99.5 |
| syl_agree | 95.6 |
| fk_corr | 1.000 |
| msl_first | 43 |
| fk_first | 20 |
| we_first | 18 |
| mslc_first | 33 |
| msl_last | 19 |
| fk_last | 9 |
| we_last | 63 |
| mslc_last | 16 |
| rho_len | +0.01 |
| n_short | 1 |
| rho_msl | -0.88 |
| tau_msl | 1937 |
| taulo_msl | 1820 |
| tauhi_msl | 1972 |
| before_msl | -18.2 |
| after_msl | -2.7 |
| rho_fk | -0.89 |
| tau_fk | 1954 |
| taulo_fk | 1820 |
| tauhi_fk | 1990 |
| before_fk | -7.7 |
| after_fk | -0.6 |
| rho_mslc | -0.85 |
| tau_mslc | 1953 |
| taulo_mslc | 1820 |
| tauhi_mslc | 1990 |
| before_mslc | -10.1 |
| after_mslc | -5.6 |
| rho_mattr | -0.26 |
| tau_mattr | 1973 |
| taulo_mattr | 1930 |
| tauhi_mattr | 1990 |
| before_mattr | -0.0 |
| after_mattr | +0.1 |
| rho_we | +0.83 |
| tau_we | 1865 |
| taulo_we | 1828 |
| tauhi_we | 1903 |
| before_we | +9.7 |
| after_we | +32.6 |
| rho_poly | -0.65 |
| tau_poly | 1989 |
| taulo_poly | 1820 |
| tauhi_poly | 1990 |
| before_poly | -3.7 |
| after_poly | +3.5 |
| p_mattr | 0.04 |
| msl_max | 63 |
| msl_min | 16 |
| msl_max_year | 1797 |
| msl_min_year | 2021 |
| runtime_min | 0.0 |
