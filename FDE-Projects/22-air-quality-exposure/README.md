# Urban Air Quality (EPA AQI) Exposure Alerts

A FastAPI + Pydantic v2 service that turns a dense network of low-cost PM sensors, anchored by a few regulatory reference monitors, into:

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

* **Air Quality Index** conditions, using the official EPA breakpoints and NowCast;
* **population exposure** by neighbourhood, including children and older adults;
* **targeted health alerts** for schools, hospitals, senior centres, sports fields and individual subscribers, based on current readings and a 6-hour forecast.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `air_quality_network.json`: a fictional Front Range metro with 40 neighbourhoods, 30 registered sensitive sites and 500 monitors (485 dual-channel low-cost PM sensors and 15 reference stations with FEM PM2.5, ozone and NO2), each with 72 hourly readings. A wildfire smoke plume drifts in over the last 18 hours. Sensor faults are injected and the true PM2.5 is recorded. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for local activity windows. |

---

## 1. Measurement chain

| Step | Rule |
|---|---|
| Channel QA (hourly) | Valid when the A and B channels differ by no more than 5 µg/m³ **or** no more than 70 %. Three or more failed hours in 24 h flags `CHANNEL_DISAGREEMENT`, and the sensor is excluded. |
| Siting | `INDOOR` sensors are excluded from outdoor exposure. |
| Freshness | `STALE_OR_OFFLINE` when the last reading is more than 3 h old. `LOW_COMPLETENESS` when fewer than 18 of the last 24 h are valid. |
| Correction | EPA US-wide correction for dual-laser optical sensors (Barkjohn et al., 2021): `PM2.5 = 0.524 × cf_1 − 0.0862 × RH + 5.75`. Readings above the range the correction was fitted on (cf_1 > 343) are flagged `ABOVE_CORRECTION_RANGE`; extreme-smoke deployments should apply EPA's extended piecewise correction. |
| Regional calibration | Median ratio of reference NowCast to the mean NowCast of valid low-cost sensors within 2 km, clamped to 0.7–1.3 and applied to all low-cost sensors. It needs at least 3 reference monitors with nearby pairs. |

**NowCast (PM2.5).**

* Uses the last 12 hours, and needs at least 2 of the 3 latest hours.
* Weight factor `w = max(c_min / c_max, 0.5)`.
* `NowCast = Σ wⁱ cᵢ / Σ wⁱ`, where i is the number of hours ago.

**AQI.** `I = (I_hi − I_lo)/(C_hi − C_lo) × (C − C_lo) + I_lo`, rounded, with the truncation rules of 40 CFR Part 58 Appendix G.

| Category | AQI | PM2.5 µg/m³ (2024 revision) | O₃ 8-h ppm | NO₂ 1-h ppb |
|---|---|---|---|---|
| Good | 0–50 | 0.0–9.0 | 0.000–0.054 | 0–53 |
| Moderate | 51–100 | 9.1–35.4 | 0.055–0.070 | 54–100 |
| Unhealthy for Sensitive Groups | 101–150 | 35.5–55.4 | 0.071–0.085 | 101–360 |
| Unhealthy | 151–200 | 55.5–125.4 | 0.086–0.105 | 361–649 |
| Very Unhealthy | 201–300 | 125.5–225.4 | 0.106–0.200 | 650–1249 |
| Hazardous | 301–500 | 225.5–325.4 | (1-h only) | 1250–2049 |

* **Ozone** uses the 8-hour average (at least 6 of 8 hours). It switches to the 1-hour table when the 1-hour value is 0.125 ppm or more, taking the larger of the two.
* The overall AQI is the maximum over pollutants, which also names the dominant pollutant.
* Colours follow EPA: `#00E400`, `#FFFF00`, `#FF7E00`, `#FF0000`, `#8F3F97`, `#7E0023`.

**Validation on the synthetic network.**

* Corrected PM2.5 against truth: median error 4.2 %, 90th percentile 10.5 %.
* Every channel failure, offline sensor and indoor sensor was excluded.
* No healthy sensor was excluded.

## 2. Exposure

* PM2.5 is interpolated to each neighbourhood centroid with inverse distance weighting (power 2, 8 nearest valid monitors within 6 km). Where there are none, the nearest reference station is used.
* Confidence:
  * `HIGH`: at least 3 monitors within 3 km with a coefficient of variation below 0.5;
  * `MEDIUM`: some monitors within range;
  * `LOW`: fallback to a reference station.
* The conditions summary reports the population, children and older adults in each category, the population at Unhealthy for Sensitive Groups or worse, and the five worst neighbourhoods.

## 3. Alerts

| Item | Rule |
|---|---|
| Locations | Registered sites (with their outdoor activity windows) plus up to 500 ad-hoc points, each with a sensitivity profile (`GENERAL` or `SENSITIVE`) and a type |
| PM forecast | IDW NowCast plus IDW 3-hour trend, damped by 0.85 per hour |
| Ozone forecast | Each reference station's diurnal profile (from data older than 24 h), scaled by today's observed-to-typical ratio (damped), then rolled into 8-hour averages and interpolated |
| Alert level, sensitive profile | ADVISORY at AQI 101 or more, WARNING at 151 or more, EMERGENCY at 201 or more |
| Alert level, general profile | ADVISORY at 151 or more, WARNING at 201 or more, EMERGENCY at 301 or more |
| Level used | The worse of the current AQI and the forecast peak inside the activity window. `alert_basis` says which one drove it. |
| Guidance | EPA activity guidance for the category, paraphrased |
| Site-specific actions | Schools move recess and athletics indoors; hospitals switch to recirculation, prepare for an ED surge and run HEPA units; senior centres become clean-air spaces; sports fields postpone. Advice is also tailored to the dominant pollutant (ozone peaks mid-afternoon, so move activity to the morning; for fine particles, keep windows closed and run HEPA). |
| Cooldown | In `SEND` mode, an alert at the same or a lower level is suppressed for 3 h after the last one sent to that location. An escalation is always sent. |

`request_id` makes the call idempotent.

---

## 4. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `AIRQ_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-airq-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `STALE_HOURS` | `3` | |
| `IDW_RADIUS_KM` / `IDW_NEIGHBOURS` | `6.0` / `8` | |
| `CALIBRATION_PAIR_KM` | `2.0` | |
| `ALERT_COOLDOWN_HOURS` | `3.0` | |
| `FORECAST_TREND_DAMPING` | `0.85` | |
| `DATASET_PATH` | `./air_quality_network.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-airq-key-change-me"

# Monitors in Unhealthy or worse, fastest rising first
curl -s -H "$KEY" "http://localhost:8000/api/v1/air/conditions?category=UNHEALTHY&category=VERY_UNHEALTHY&category=HAZARDOUS&sort_by=trend"

# Include failed sensors to see their QA flags
curl -s -H "$KEY" "http://localhost:8000/api/v1/air/conditions?include_invalid=true&sort_by=sensor_id"

# Evaluate all registered sites plus a sensitive runner's evening window
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/alerts/evaluate -d '{
  "request_id": "5b4a3c2d-1e0f-4a9b-8c7d-6e5f4a3b2c1d",
  "include_registered_sites": true,
  "horizon_hours": 6,
  "locations": [
    {"location_id": "runner-17", "lat": 39.75, "lon": -104.86, "sensitivity": "SENSITIVE",
     "activity_start_local": "17:00", "activity_end_local": "19:00"}
  ],
  "mode": "PREVIEW"
}'
```

Query parameters for `GET /api/v1/air/conditions`:

* filters: `neighborhood_id`, `category` (repeatable), `min_aqi`, `kind`, `include_invalid`;
* `sort_by`: `aqi`, `sensor_id` or `trend`;
* paging: `page`, `page_size`.

Errors:

* 404 `NEIGHBORHOOD_NOT_FOUND`;
* 422 `VALIDATION_ERROR` (for example, duplicate location ids, or no locations with registered sites disabled).

---

## 5. Data lifecycle

* Sensor locations on private homes are personal data. Publish them rounded (to about 100 m), and never expose subscriber locations; alerts are computed server-side.
* Keep the raw readings, the corrected values and the correction version, so any published AQI can be reproduced. Regulatory data follows the agency's retention rules (AQS data are kept indefinitely).
* Log every alert sent (who, level, basis, time) for after-action review of smoke events.
* `synthetic_fault` and `synthetic_true_pm25_now` exist only in the synthetic dataset, for validation. The engine never reads them.

## 6. Production hardening

* Ingest reference data from AirNow or AQS and low-cost data from the vendor API every 10 minutes, and apply the correction version EPA currently publishes for the sensor model (including the extended smoke correction).
* Replace IDW with kriging or a Gaussian-process surface that uses reference monitors as anchors, satellite aerosol optical depth (GOES or TEMPO) and land use, with uncertainty per neighbourhood.
* Use the official AirNow forecasts and the HRRR-Smoke model for the next 24–48 h, instead of persistence plus trend.
* Deliver alerts through SMS and email gateways and school-district systems, with opt-in, quiet hours and translations, and keep a do-not-disturb ledger.
* Add equity metrics, such as exposure by income or race from ACS data, to target clean-air spaces and filter distribution.
