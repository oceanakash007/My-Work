# End-to-End ML Pipelines

Four production-style machine-learning pipelines, each with config-driven training, leakage-aware evaluation, tests, figures and a serving or dashboard step.

**4 projects.** Every project folder has its own README with setup and usage.

**Run a pipeline:** `cd <project> && make install && make sample && make run && make test`. `make sample` builds a small local sample; the full public dataset is named in each README.

| # | Project | What it does |
|---|---|---|
| fraud | [Fraud detection on mobile-money transactions (PaySim)](fraud-detection-paysim/) | A leakage-aware, cost-sensitive fraud detection pipeline: from the raw 6.3M-row transaction log to a tested real-time scoring API. |
| recsys | [Customers also bought" recommendations (Amazon Reviews 2023)](recsys-amazon-reviews/) | A recommendation pipeline that learns which products are bought together, compares three models against popularity baselines on a time-based split, and serves the result through an API. |
| retail | [Store-item sales forecasting (Walmart M5)](retail-forecasting-m5/) | A leak-free pipeline that forecasts daily unit sales 28 days ahead for every store-item pair, compares the model against four classical baselines with a rolling-origin backtest, and writes a forecast file with a point forecast and an… |
| taxi | [Ride-hailing demand forecasting by zone (NYC TLC trip records)](taxi-demand-nyc/) | A pipeline that turns raw trip records into hourly pickup counts per taxi zone, forecasts each zone's demand a day ahead, compares the model against three baselines with a rolling backtest, and writes a forecast file and an interactive… |

See [TOPICS.md](TOPICS.md) for the one-line topic list.
