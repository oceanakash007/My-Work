# Applied Statistics & Econometrics Studies

Eighty-nine reproducible studies on public datasets in health, economics, insurance, forecasting and social science. Each study has a pipeline in `src/`, tests, a LaTeX paper (`paper/main.tex` + PDF), a `REPORT.md` and machine-readable metrics. All studies share one small helper library in [`core/`](core/).

**89 projects.** Every project folder has its own README with setup and usage.

**Run a study:** `cd NNN-study && make install && make all` (installs `../core` plus the study; data is fetched from the public source named in `data/MANIFEST.json`).

| # | Project | What it does |
|---|---|---|
| 001 | [Breast cancer recurrence model: development and external validation](001-breast-cancer-external-validation/) | Develops models for 5-year recurrence-free survival in node-positive breast cancer on the Rotterdam tumour bank (1,546 patients, 965 events) and validates them, unchanged, on the German Breast Cancer Study Group trial (686 patients, 299… |
| 002 | [NAFLD and mortality: associated but not predictive](002-nafld-mortality-prediction/) | A community cohort of 3,514 people with non-alcoholic fatty liver disease and 14,004 matched controls (1,357 deaths). |
| 003 | [Competing risks in conservatively managed prostate cancer](003-prostate-cancer-competing-risks/) | How much does treating deaths from other causes as "censored" overstate the risk of dying from prostate cancer? |
| 004 | [Serum free light chains and all-cause mortality](004-flchain-mortality/) | Population study of 7,874 residents of Olmsted County, Minnesota, aged 50+ (2,169 deaths, median follow-up 11.8 years). |
| 005 | [Impossible zeros in the Pima diabetes data](005-pima-diabetes-missing-data/) | 768 women, 8 measurements, diabetes outcome. |
| 006 | [Obesity through childhood: GEE versus mixed models (Muscatine study)](006-muscatine-obesity-longitudinal/) | 4,856 school children in Muscatine, Iowa, surveyed for obesity up to three times (1977, 1979, 1981) between ages 6 and 18. |
| 007 | [Pharmacy visits in Vietnam: clustering and within/between-commune effects](007-vietnam-medical-expenditure/) | 27,765 people in 194 communes (Vietnam Living Standards Survey, 1997). |
| 008 | [Does the choice of count model matter? Physician visits in the RAND HIE](008-doctor-visits-count-models/) | 20,186 person-years (7,160 reconstructed persons) from the RAND Health Insurance Experiment. |
| 009 | [Cost sharing and medical care: reanalysis of the RAND Health Insurance Experiment](009-rand-hie-cost-sharing/) | The only large randomised trial of health insurance cost sharing (1974–1982): 20,190 person-years from 5,912 people at 6 US sites, randomised to free care, 25%, 50% or 95% coinsurance, or an individual-deductible plan. |
| 010 | [Airbags and crash deaths: confounding, positivity and collider bias](010-airbags-crash-fatality/) | 26,004 front-seat occupants of towed vehicles in US crashes, 1997–2002 (NASS CDS public extract; 1,180 deaths). |
| 011 | [The 1963 measles vaccine: interrupted time series with control diseases](011-measles-vaccine-interrupted-time-series/) | State-by-year reported cases from Project Tycho (US, 1928–1980). |
| 012 | [Two-week-ahead forecasting of national COVID-19 hospital occupancy](012-covid-national-hospital-forecasting/) | Weekly hospital occupancy per million for 31 countries (Our World in Data, July 2021 – April 2023). |
| 013 | [County-level COVID-19 case forecasting at scale](013-us-county-covid-forecasting/) | Weekly cases for 3,221 US counties (NYT data, 2.5M county-days). |
| 014 | [Simpson's paradox in COVID-19 case fatality by vaccination status](014-vaccine-effectiveness-simpsons-paradox/) | 268,166 Delta-variant cases in England (PHE Technical Briefing 20). |
| 015 | [Gene–disease link prediction, and why this network fools it](015-gene-disease-link-prediction/) | 1,018,047 gene–disease links (3,659 genes × 8,250 diseases) from the R MedDataSets::edgar_df dataset. |
| 016 | [Health insurance and self-rated health: how much is selection?](016-nhis-insurance-and-health/) | The NHIS 2009 married-adults sample from Mastering 'Metrics (18,790 people). |
| 017 | [Correlates of daily physical activity among US high school students](017-youth-risk-behaviour/) | 13,583 students from a YRBSS extract. |
| 018 | [A third child and mothers' labour supply (sibling-sex IV)](018-fertility-labour-supply-iv/) | Reanalysis of Angrist & Evans (1998): 254,654 married women aged 21–35 in the 1980 US Census. |
| 019 | [Veterans' mortgage subsidies and home ownership: RD vs kink](019-gi-bill-home-ownership/) | 214,144 men by quarter of birth around the Korean War service cutoff (Fetter 2013 data, from The Effect). |
| 020 | [Returns to schooling and the racial wage gap across the wage distribution](020-cps-wage-quantile-regression/) | 28,155 men from the March 1988 CPS. |
| 021 | [The US gender income gap, 1974–2018: Oaxaca–Blinder by period](021-gss-gender-pay-gap/) | 23,908 full-time workers aged 25–64 in the General Social Survey. |
| 022 | [Do voters affect or elect policies? Close US House elections RDD](022-close-elections-rdd/) | Reanalysis of Lee, Moretti & Butler (2004): 13,566 representative-terms, 1948–1990. |
| 023 | [Benchmarking observational estimators against the NSW experiment](023-lalonde-estimator-benchmark/) | 185 NSW participants (Dehejia–Wahba subsample) vs 15,992 CPS men. |
| 024 | [How stable are college earnings outcomes? (College Scorecard)](024-college-scorecard-earnings/) | 31,190 institution-years (6,249 institutions, 2007–2014). |
| 025 | [Spousal health insurance and wives' working hours](025-health-insurance-wives-hours/) | 22,272 married women, 1993 CPS (Olson 1998). |
| 026 | [Canned tuna brand choice: price elasticities, loyalty and substitution](026-tuna-brand-choice/) | 13,705 purchases by 3,093 households (Kim, Blattberg & Rossi 1995). |
| 027 | [Engel curves for food in Spanish households](027-spanish-food-engel-curves/) | 23,911 households from a 1980 Spanish budget survey. |
| 028 | [Income, marital status and happiness: ordered vs generalised ordered logit (GSS)](028-gss-happiness-ordinal/) | 14,735 GSS respondents, 1994–2006 (Wooldridge happiness data). |
| 029 | [Executions and county murder rates: specification and inference](029-county-murders-panel/) | 32,952 county-years (2,197 counties, 1980–1996). |
| 030 | [Early abortion repeal and teenage gonorrhoea: event-study DiD with five treated states](030-abortion-legalisation-sti-did/) | Reanalysis of Cunningham & Cornwell (2013): state-year gonorrhoea rates 1985–2000. |
| 031 | [Restaurant inspections: do scores improve after a poor year, beyond regression to the mean?](031-restaurant-inspections/) | 27,178 Anchorage health inspections (1,618 business names, 2000–2019). |
| 032 | [Forecasting next year's GDP growth in 200 economies](032-global-gdp-growth-forecasting/) | World Bank data (217 economies after removing 46 aggregates), expanding-window one-year-ahead forecasts for 1991–2017 (4,358 forecasts). |
| 033 | [S&P 500 volatility and one-day Value-at-Risk, 1990–2018](033-sp500-volatility-forecasting/) | Daily S&P 500 returns from 1950. |
| 034 | [Market regimes in 138 years of the Dow Jones: hidden Markov models](034-djia-market-regimes/) | 7,220 weekly DJIA returns (1885–2023). |
| 035 | [Motor insurance pricing: GLM vs gradient boosting](035-motor-insurance-pricing/) | 67,856 one-year Australian vehicle policies (de Jong & Heller). |
| 036 | [Swedish motorcycle insurance tariff with credibility for sparse cells](036-motorcycle-insurance-tariff/) | Ohlsson & Johansson's Wasa motorcycle case (64,548 records, 65,237 policy-years, 697 claims). |
| 037 | [Experience rating from longitudinal claims: Poisson–gamma credibility](037-insurance-claims-longitudinal/) | 40,000 policies × 3 periods (de Jong & Heller's simulated ClaimsLong). |
| 038 | [Hedonic diamond pricing with conformal prediction intervals](038-diamond-pricing-conformal/) | 53,772 diamonds (ggplot2, after removing 23 impossible-dimension records and 146 duplicates). |
| 039 | [Predicting hotel room rates at booking time](039-hotel-daily-rate-modelling/) | 15,402 bookings at a Lisbon resort hotel (Antonio et al. |
| 040 | [Do simple forecast combinations beat the best method? 145 US employment series](040-us-employment-forecast-combination/) | Monthly BLS employment (1995–2019), 12-month forecasts from 3 origins: seasonal naive, damped ETS, airline SARIMA, Theta, mean/median combinations and an ex-ante selection rule. |
| 041 | [Global vs local models for 148 Australian retail turnover series](041-australian-retail-global-models/) | 12-month forecasts from 3 origins: seasonal naive, per-series damped ETS and airline SARIMA, a direct multi-horizon global LightGBM on normalised lag windows, and an ETS + LightGBM average. |
| 042 | [Hierarchical & grouped reconciliation of Australian domestic tourism (425 series)](042-tourism-hierarchical-reconciliation/) | Quarterly overnight trips 1998–2017, grouped as total / state / purpose / state×purpose / region / region×purpose (304 bottom series). |
| 043 | [Intermittent demand in Australian PBS prescriptions: Croston, SBA, TSB vs standard methods](043-pbs-intermittent-demand/) | 336 monthly PBS series (concession × payment type × ATC2, 1991–2008), 3 origins × 12 months. |
| 044 | [Bank call-centre arrivals: day-ahead forecasts → Erlang C staffing → service level](044-bank-call-centre-staffing/) | Five-minute call arrivals (164 weekdays, Mar–Oct 2003), forecast one day ahead for the last 40 days with four methods; half-hourly staffing by Erlang C (assumed AHT 240 s, 80/20 target); realised service level from actual volumes;… |
| 045 | [Day-ahead probabilistic electricity demand forecasting for Victoria (2014 test year)](045-victoria-electricity-probabilistic/) | Half-hourly demand, 19 quantiles, trained 2012–2013 and evaluated on all of 2014: seasonal naive + empirical quantiles, spline quantile regression, LightGBM quantile — each with observed temperature (oracle) and persistence temperature… |
| 046 | [Week-ahead hourly footfall forecasting from Melbourne pedestrian sensors](046-melbourne-pedestrian-footfall/) | Four City of Melbourne sensors (2015–2016), hourly counts forecast one week ahead from 26 weekly origins (Jul–Dec 2016): same hour last week, 4-week mean, global LightGBM (Poisson) with and without Victorian holiday features. |
| 047 | [Pizza sales: demand forecasting and an association-rule audit (synthetic data)](047-pizza-sales-demand-baskets/) | gt::pizzaplace (documented as synthetic): 49,574 pizzas, 21,350 orders, 2015. |
| 048 | [Functional data forecasting of age-specific fertility, Australia and its states](048-australian-fertility-functional/) | Single-year rates (ages 15–49), 9 regions, 1975–2022; 18 origins (1995–2012) × horizons 1–10. |
| 049 | [How far ahead can the sunspot cycle be forecast?](049-monthly-sunspot-cycles/) | Annual sunspot numbers 1749–1983, 73 origins (1900–1972) × horizons 1–11 years. |
| 050 | [Visitor arrivals to Australia: seasonality, Lunar New Year effects and forecasting](050-aus-inbound-tourism/) | 19 source markets (monthly, 2005–2019; 2020 excluded for COVID-19). |
| 051 | [Correlates of the 2016 Trump vote among white CCES respondents](051-tv16-vote-correlates/) | 29,815 white respondents (2016 CCES teaching extract). |
| 052 | [How much do immigration-policy attitudes differ between countries? (WVS waves 3–6)](052-wvs-immigration-attitudes/) | 184,924 respondents, 80 countries, 140 country-waves (1994–2009). |
| 053 | [When can countries be ranked on an ordinal scale? Bribe-taking justifiability (WVS)](053-wvs-bribery-justifiability/) | 330,664 answers, 97 countries, 235 country-waves (1981–2014). |
| 054 | [Affective polarisation in the US, 1978–2012 (ANES party thermometers)](054-anes-affective-polarisation/) | 27,199 partisans (incl. |
| 055 | [Racial disparities in Minneapolis police stops, 2017: searches and a veil-of-darkness test](055-minneapolis-stops-disparities/) | 51,920 stops; 33,833 with officer-recorded race. |
| 056 | [Minneapolis police use of force, 2016–2021: trends around May 2020, force types, concentration](056-minneapolis-use-of-force/) | 12,925 force actions → 5,310 incidents. |
| 057 | [Gender and custody in Crown Court drug sentencing (England & Wales, 2012–2015)](057-crown-court-drug-sentencing/) | 16,973 drug cases. |
| 058 | [Age, period and cohort in GSS vocabulary scores, 1978–2016](058-gss-vocabulary-cohorts/) | 27,408 WORDSUM scores, 20 surveys. |
| 059 | [The geography of pop, soda and coke](059-pop-soda-dialect-geography/) | 374,250 volunteer responses, 51 states. |
| 060 | [Weekday, holiday and seasonal effects in 70 million US births, 1969–1988](060-us-birthdays-seasonality/) | 7,305 daily national counts. |
| 061 | [Small classes and early achievement: Tennessee Project STAR reanalysis](061-star-class-size-experiment/) | 26,796 student-year records (K–3), 80 schools, 1,387 teachers. |
| 062 | [School value-added in A-level chemistry: how much can league tables tell us?](062-chem97-school-value-added/) | 31,022 pupils, 2,410 schools (England, 1997). |
| 063 | [Raters, ratees and noise: crossed random effects in ETH Zurich lecture evaluations](063-eth-lecture-evaluations/) | 73,421 ratings (1–5), 2,972 students × 1,128 lecturers. |
| 064 | [Athletes, race and graduation: a Simpson's paradox](064-athlete-graduation-simpson/) | 214,555 male students (3,823 football/basketball athletes), six-year graduation. |
| 065 | [Gender representation among Marvel and DC characters, 1935–2013](065-comic-character-representation/) | 21,821 characters (fan-wiki census). |
| 066 | [The ageing of the US Congress, 1947–2013: older entrants or longer careers?](066-congress-age-trends/) | 18,631 member–Congress records, 80th–113th Congress. |
| 067 | [When do hitters peak? MLB aging curves and survivor bias](067-baseball-aging-curves/) | 14,723 qualifying player-seasons (1980–2025). |
| 068 | [How much do wins cost? Payroll and winning in MLB, 1985–2016](068-baseball-payroll-efficiency/) | 890 team-seasons (1994 strike season excluded). |
| 069 | [Predicting Bundesliga results: Poisson, Dixon–Coles and Elo](069-bundesliga-match-prediction/) | 14,018 matches (1963–2008); 2,754 test matches 2000–2008 forecast round by round with only earlier data. |
| 070 | [Growth without emissions? Kaya–LMDI decomposition and absolute decoupling, 1990–2022](070-co2-emissions-decoupling/) | World CO2 change decomposed (LMDI-I) into population, affluence, energy intensity, carbon intensity; |
| 071 | [Predicting Atlantic tropical cyclone intensity change from tracks alone](071-hurricane-intensification/) | 14,753 six-hourly cases from 631 storms (1975–2024); train ≤2012, test 2013–2024. |
| 072 | [A one-line rule matches ML: label drift in Seattle daily weather](072-seattle-weather-classification/) | 1,461 days (2012–2015). |
| 073 | [Warming nights and delayed warming of days at Clemson, SC, 1930–2020](073-clemson-temperature-extremes/) | 33,148 days. |
| 074 | [Extreme daily rainfall return levels: POT (GPD) vs annual maxima (GEV)](074-rainfall-return-levels/) | 17,531 daily totals (48 years, SW England; Coles 2001). |
| 075 | [When do bird strikes disrupt flights? US wildlife strike reports, 1990–1999](075-bird-strike-damage/) | 19,302 airline strike reports; outcome = any effect on flight (10.2%). |
| 076 | [Two years, 26 stations: US temperature change between 1950 and 2022](076-us-temperature-change-1950-2022/) | GHCN-Daily extract with only 1950 and 2022. |
| 077 | [Linear, not asymptotic: otolith growth of juvenile inanga and non-identifiable von Bertalanffy curves](077-fish-growth-von-bertalanffy/) | 86,739 daily increments from 494 juvenile Galaxias maculatus (Hutt and Wainuiomata rivers). |
| 078 | [Winners and losers among wintering birds: Ontario Christmas Bird Count, 1970–2017](078-bird-count-trends/) | 108 species; per-species NB trends with log-effort offset, BH-FDR, empirical-Bayes shrinkage; effort sensitivity. |
| 079 | [Removing a keystone competitor: kangaroo rat exclosures at Portal, 1977–2002](079-portal-rodent-dynamics/) | 34,247 rodent captures; 4 long-term kangaroo rat exclosures vs 8 controls; quasi-Poisson with year FE and |
| 080 | [Genotype, environment and stability in unbalanced Texas maize trials, 2000–2010](080-maize-genotype-environment/) | 14,247 plots, 847 hybrids, 107 environments. |
| 081 | [Measuring potato late-blight resistance: AUDPC vs single-date scores (Pukekohe, 1983–2005)](081-potato-blight-resistance/) | 14,570 scores, 337 genotypes, 11 trials. |
| 082 | [Sentiment under domain shift: movie reviews → product-review sentences](082-sentiment-domain-shift/) | 2,000 movie reviews (source) and 3,630 annotated product-review sentences (target, 13 products). |
| 083 | [The long tail in multi-label text classification: Reuters-21578](083-reuters-multilabel-topics/) | ModApte split (7,769 train / 3,019 test, 90 categories). |
| 084 | [How short can a passage be? Authorship attribution on Project Gutenberg](084-gutenberg-authorship-attribution/) | The corpus is the NLTK Gutenberg selection: 18 books by 12 authors, about 2.1M words. |
| 085 | [Sixty years of presidential addresses: stable NMF topics and their trends](085-state-of-the-union-topics/) | The corpus is NLTK state_union: 65 addresses by 11 presidents, 1945–2006, about 400k words and 4,683 paragraphs. |
| 086 | [The emoticon is the label: leakage in a distant-supervision tweet sentiment corpus](086-tweet-sentiment-short-text/) | The corpus is NLTK twitter_samples: 5,000 positive and 5,000 negative tweets. |
| 087 | [Have inaugural addresses become simpler?](087-inaugural-address-complexity/) | The data are all 60 US inaugural addresses in NLTK, 1789–2025. |
| 088 | [Device is not author: Android vs iPhone attribution of a politician's tweets](088-tweet-device-attribution/) | The data are the dslabs::trump_tweets archive (20,761 tweets). |
| 089 | [How far do hand-crafted features go? CRF NER for Spanish and Dutch (CoNLL-2002)](089-named-entity-recognition-spanish-dutch/) | The model is a linear-chain CRF (CRFsuite) on CoNLL-2002. |

See [TOPICS.md](TOPICS.md) for the one-line topic list.
