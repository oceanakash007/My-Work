# Household Utility Bill Anomaly & Leak Detector

A FastAPI + Pydantic v2 microservice for smart electricity, water and gas meters. It prices consumption under real-world tariff structures, projects the end-of-cycle bill against the household's budget, spots usage anomalies against a weather-normalised model, and catches continuous-flow leaks from overnight hourly data.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `household_utility_meters.json`: 500 meters, each with 45 days of daily readings, 48 hours of hourly readings and a ground-truth label (standard library only). |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Pipeline

```
Smart meter (AMI / LoRaWAN / Zigbee) ──► head-end ──► MDM ──► POST /api/v1/bills/analyze
                                                               │
            ┌──────────────────────────────────────────────────┼──────────────────────────────────┐
            │ 1 Validate & ingest new daily/hourly readings (ordered, no future, no duplicates)    │
            │ 2 Roll billing cycle to contain as_of                                                │
            │ 3 Price usage to date: FLAT | TIERED blocks | TIME_OF_USE bands + fixed + tax        │
            │ 4 EWMA run-rate (α=0.3) → projected cycle usage → re-priced (tiers recomputed)       │
            │ 5 Weather-normalised expectation: base + k_h·HDD + k_c·CDD (× 1.08 at weekends)      │
            │ 6 Residual z-scores (last 7 days) + robust median/MAD z on 45-day residuals          │
            │ 7 Leak engine: overnight minimum hourly flow vs base flow, longest continuous run    │
            │ 8 Status, alerts, savings recommendations, model accuracy (MAPE)                     │
            └──────────────────────────────────────────────────────────────────────────────────────┘
```

### Anomaly status

| Status | Rule |
|---|---|
| `LEAK_SUSPECTED` | Water or gas: the overnight (01:00–05:00) minimum flow is at least 25% of the average base flow per hour, and flow has run continuously for at least 24 h |
| `ANOMALOUS` | The latest day's \|z\| ≥ 3, or the last 3 days average z ≥ 2.4 |
| `LOW_USAGE_VACANCY` | The 7-day average is below 45% of expected usage (vacancy or meter fault) |
| `ELEVATED` | The 7-day mean z ≥ 1.5, or electricity always-on load is high |
| `NORMAL` | Anything else |

HDD and CDD are computed with balance points of 18 °C (heating) and 22 °C (cooling), taken from each meter's consumption model.

### Tariff engine

* **FLAT:** `usage × rate`.
* **TIERED:** cumulative cycle usage is split into inclining blocks. The projection is re-priced against the blocks, so crossing into a higher tier raises the marginal price. The engine warns with `TIER_THRESHOLD_WILL_BE_CROSSED`.
* **TIME_OF_USE:** a usage-weighted peak/shoulder/off-peak split from the per-day shares, multiplied by the band rates.
* All plans add `fixed_daily_charge × days` and apply `tax_pct` to energy plus fixed charges. Every amount is `Decimal`, rounded half-up to the cent, and serialised as a string.

### Alerts and recommendations

`GAS_CONTINUOUS_FLOW` (critical, with a safety message), `WATER_LEAK_SUSPECTED`, `HIGH_ALWAYS_ON_LOAD`, `USAGE_SPIKE`, `UNUSUALLY_LOW_USAGE`, `BUDGET_PROJECTED_OVERRUN`, `BUDGET_APPROACHING`, `TIER_THRESHOLD_WILL_BE_CROSSED`.

Recommendations come with an estimated monthly saving: `SHIFT_PEAK_LOAD` (ToU plans), `FIX_CONTINUOUS_FLOW` and `RAISE_COOLING_SETPOINT`.

---

## 2. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py --count 500 --seed 92026    # optional: generated on first boot if missing
uvicorn app:app --host 0.0.0.0 --port 8000              # Swagger UI at /docs
```

| Variable (prefix `UTILITY_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-utility-key-change-me"]` | A JSON list. Replace it before deploying. |
| `DATASET_PATH` | `./household_utility_meters.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Set to `false` in production. |
| `EWMA_ALPHA` | `0.3` | Run-rate smoothing |
| `ANOMALY_Z_THRESHOLD` / `ELEVATED_Z_THRESHOLD` | `3.0` / `1.5` | |
| `LEAK_NIGHT_HOURS` | `[1,2,3,4,5]` | Local meter hours |
| `LEAK_MIN_FLOW_RATIO` | `0.25` | Night minimum ÷ base flow that flags a leak |
| `BASELOAD_RATIO_ALERT` | `0.85` | Electricity always-on threshold |
| `BUDGET_WARNING_RATIO` | `0.9` | |
| `SHIFTABLE_PEAK_FRACTION` | `0.3` | Used for the ToU savings estimate |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |

### Examples

```bash
KEY="X-API-Key: dev-utility-key-change-me"
curl -s -H "$KEY" "http://localhost:8000/api/v1/meters/usage?utility_type=WATER&anomaly_status=LEAK_SUSPECTED&sort_by=residual_z"

curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/bills/analyze -d '{
  "analysis_id": "0f3d3a8e-2c51-4d0e-9b0f-7a1c2e4d5f61",
  "meter_id": "MTR-E-000001",
  "new_hourly_readings": [0.42, 0.40, 0.39],
  "budget_target_override": "140.00"
}'
```

New daily readings must be dated after the last stored day. Back-dated corrections are rejected with `409 READING_NOT_AFTER_LAST`, because corrections belong in the meter-data-management (MDM) correction workflow, which keeps an audit trail. `analysis_id` makes the call idempotent.

---

## 3. Data lifecycle

| Data | Retention | Rule |
|---|---|---|
| Daily readings | 25 months online (year-over-year comparison), then aggregated | Append-only; corrections are versioned in the MDM |
| Hourly readings | 13 months | A rolling window per meter is used for leak detection |
| Analyses | Idempotency cache (LRU) | Re-run on demand; results are deterministic for the same inputs |
| Ground-truth labels | Synthetic dataset only | Used to measure detector precision and recall |

Interval data shows when people are home, so it is personal data under GDPR, CCPA and state utility privacy rules. Keep the household ID pseudonymous, encrypt data at rest, and never share interval data with third parties without the customer's consent.

---

## 4. Production hardening

* **Storage.** Use a time-series store (TimescaleDB hypertables, or InfluxDB) for interval data, and PostgreSQL for meters and tariffs. Tariff versions carry effective dates, and bills are priced with the tariff in force on each day.
* **Weather.** Feed daily temperatures from NOAA/ISD or a weather API keyed by station. Refit the consumption-model coefficients monthly with ordinary least squares on 12 months of data.
* **Scale.** Analyses are CPU-light (O(days)). Shard by meter ID and run nightly batch scoring as well as on-demand calls.
* **Leak confirmation.** Before raising a critical alert, require two consecutive nights above threshold. Leak alerts should go through SMS and push, not email only.
* **Security.** Rotate API keys from a secrets manager and use mTLS between the MDM and the service. Request bodies are never logged.
