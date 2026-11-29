### Topic stability across 8 NMF initialisations

| Topics (k) | Mean stability | Min stability | Topics with stability of 0.9 or more |
|---|---|---|---|
| 6 | 0.957 | 0.840 | 5 |
| 8 | 0.892 | 0.647 | 5 |
| 10 | 0.838 | 0.182 | 5 |
| 12 | 0.891 | 0.345 | 9 |
| 15 | 0.905 | 0.685 | 8 |
| 20 | 0.920 | 0.368 | 14 |
| 25 | 0.893 | 0.105 | 18 |

_Stability: cosine similarity of each topic's term vector to its optimally matched topic in the reference run, averaged over runs._

### The 20 NMF topics: stability, average share of an address, linear trend and party difference

| Topic (top terms) | Stability | Share (%) | Trend (pp/decade) | q (trend) | R minus D (pp) | q (party) | Peak decade |
|---|---|---|---|---|---|---|---|
| labor, farm, prices, production | 0.87 | 4.9 | -1.65 | 0.000 | -0.19 | 0.891 | 1940s |
| nations, free, trade, international | 0.99 | 6.9 | -1.20 | 0.000 | -0.21 | 0.891 | 1950s |
| program, national, energy, shall | 0.97 | 3.8 | -0.90 | 0.000 | +1.32 | 0.024 | 1950s |
| federal, local, programs, governments | 1.00 | 5.1 | -0.72 | 0.068 | +3.09 | 0.001 | 1970s |
| peace, east, middle, strong | 0.97 | 5.4 | -0.58 | 0.000 | -0.17 | 0.891 | 1940s |
| defense, military, forces, nuclear | 0.99 | 6.5 | -0.46 | 0.478 | +1.49 | 0.777 | 1950s |
| dollars, fiscal, million, billion | 1.00 | 2.1 | -0.43 | 0.000 | -0.03 | 0.932 | 1940s |
| freedom, rights, democracy, free | 0.86 | 6.7 | -0.21 | 0.777 | +0.30 | 0.891 | 2000s |
| war, ii, end, cold | 0.75 | 4.2 | -0.01 | 0.976 | -0.47 | 0.891 | 1940s |
| union, state, report, soviet | 1.00 | 3.8 | +0.00 | 0.976 | +1.19 | 0.254 | 1970s |
| economy, economic, jobs, growth | 0.93 | 5.6 | +0.06 | 0.777 | +0.53 | 0.891 | 1980s |
| history, today, come, future | 0.37 | 9.4 | +0.24 | 0.687 | +0.64 | 0.891 | 1970s |
| percent, rate, crime, inflation | 0.87 | 3.4 | +0.32 | 0.182 | -0.45 | 0.891 | 1980s |
| security, social, retirement, benefits | 1.00 | 3.6 | +0.34 | 0.301 | +0.41 | 0.891 | 2000s |
| tax, income, taxes, rates | 0.99 | 3.3 | +0.34 | 0.000 | +0.27 | 0.891 | 1980s |
| health, care, insurance, medical | 1.00 | 2.6 | +0.40 | 0.057 | -0.94 | 0.380 | 2000s |
| budget, spending, deficit, billion | 1.00 | 3.6 | +0.52 | 0.057 | +0.86 | 0.380 | 1980s |
| work, welfare, reform, hard | 1.00 | 5.0 | +0.79 | 0.065 | -2.20 | 0.094 | 1990s |
| children, school, schools, parents | 1.00 | 5.5 | +1.43 | 0.004 | -2.84 | 0.144 | 1990s |
| know, right, want, say | 0.86 | 8.7 | +1.72 | 0.002 | -2.62 | 0.197 | 1990s |

_Trend: OLS slope of address-level topic share on year (per decade); party: Republican minus Democratic share adjusted for linear year. Standard errors clustered by president (11 clusters); q: Benjamini-Hochberg across topics._

### Key quantities

| Quantity | Value |
|---|---|
| n_addr | 65 |
| n_para | 4,683 |
| n_pres | 11 |
| n_words | 399,822 |
| year_min | 1945 |
| year_max | 2006 |
| n_terms | 3,873 |
| k | 20 |
| n_trend_sig | 8 |
| n_party_sig | 2 |
| n_stable | 14 |
| stab_mean | 0.92 |
| up_slope | +1.7 |
| down_slope | -1.6 |
| sign_agree | 89 |
| slope_corr | 0.94 |
| runtime_min | 0.6 |
