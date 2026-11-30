# Smart Waste Bin Fill Prediction & Routing

A FastAPI + Pydantic v2 service that replaces fixed weekly collection rounds with **demand-driven routes**. It forecasts each bin's fill from its ultrasonic sensor history and decides which bins must be emptied. It then builds truck routes that respect body volume, payload, shift hours, disposal trips and access windows, and compares the result with the legacy fixed schedule.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `smart_bins.json`: a fictional city (7 districts, 2 depots, landfill, MRF and compost facility), 14 stream-dedicated trucks, and 500 bins (240 L to 3,000 L) with 14 days of 2-hourly fill readings. About 13 % of sensors carry injected faults, and the true fill rate is recorded for each bin. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for city-local shift times. |

---

## 1. Fill forecasting

| Step | Method |
|---|---|
| Spike removal | A jump of 35 points or more that falls back on the next reading (or is the last reading) is dropped. Cardboard bridging and lid echoes cause these. |
| Stuck sensor | The last 24 h are flat (within 0.5 %) while the bin normally fills more than 3 %/day. Readings from the stuck point on are ignored, and the current fill is projected by the model. |
| Stale feed | Last reading older than 8 h. The fill is rolled forward by the model. |
| Battery and temperature | `LOW_BATTERY` below 3.2 V. `HIGH_TEMPERATURE` for organics above 45 °C (odour or fire risk) or any bin above 60 °C. |
| Collections | Drops of 10 points or more. They reset the series and update `days_since_collection`. |
| Fill rate | Signed increments between readings, so sensor noise cancels rather than biasing the rate upward. Intervals near 100 % are excluded because the true increment is unknown when the bin is full. The result is a day-of-week rate (shrunk toward the bin's mean by one day of pseudo-data) times an intraday 2-hour profile (80 % learned, 20 % uniform). |
| Uncertainty | Standard deviation of the daily totals: `P(overflow by t) = 1 − Φ((100 − mean fill(t)) / (sd · √days))` |

**Accuracy on the synthetic city.**

* Fill-rate error: median 2.8 %, 90th percentile 7.6 %.
* Stuck and stale sensors: all detected.
* Spikes: about 77 % detected (the rest are too small to matter).
* Healthy sensors: no false fault flags.

Bin status:

| Status | When |
|---|---|
| `OVERFLOWING` | Fill is 98 % or more |
| `CRITICAL` | Reaches 100 % within 24 h |
| `HIGH` | Reaches 90 % within 24 h |
| `MEDIUM` | Reaches 90 % within 72 h |
| `LOW` | Otherwise |

## 2. Which bins to collect

A bin is **must-collect** on the service day if any of these holds:

1. Its predicted fill at the end of the shift (14:00 local) is at or above `must_threshold_pct` (85).
2. P(overflow before the next service day ends) is at or above `overflow_probability` (0.3).
3. It is a high-priority site (markets, parks, organics hot spots) predicted at 70 % or more.
4. Its sensor is unreliable (stuck or stale) and it has not been emptied for 5 days or more.
5. It is an organics bin flagged hot and predicted at 30 % or more.

Bins at `may_threshold_pct` (60) or more are **opportunistic**: they are inserted only if the detour is at most `max_detour_km` and capacity and shift time allow.

Bins already scheduled by a committed route are skipped.

## 3. Routing

```
per stream (trucks are dedicated) and per depot (each bin goes to the nearest depot that has trucks for its stream):
  load per bin   predicted fill at shift end × capacity (loose m³) and × waste density (kg)
  truck limits   loose volume = body m³ × compaction ratio; legal payload in kg
  trips          Clarke-Wright savings from the depot, capped by volume, payload and 3.5 h per trip
  improve        2-opt on each trip (start fixed at the depot or facility, end fixed at the disposal facility)
  assign         trips go to trucks first-fit-decreasing: depot → trip → facility (unload) → next trip → facility → depot,
                 within shift hours; trips that do not fit are reported as unserved bins
  windows        a trip is reversed if that removes access-window violations; trucks wait for a window to open;
                 any remaining violations are flagged
  opportunistic  cheapest insertion within the detour, capacity and shift limits
travel           haversine × 1.3 circuity at 24 km/h; service 0.5 to 4 min per bin by size; unload 15 to 20 min
```

Each route reports:

* stops with ETAs, predicted fill and the truck's load after each stop;
* disposal visits, kilometres, hours and tonnes;
* cost (per km, per hour and tipping fees);
* fuel and CO₂ (2.68 kg per litre of diesel; a configurable factor for CNG).

`static_baseline` runs the same router on the bins the legacy weekly schedule would visit that day. It reports their mean fill, how many are under 50 % full (wasted lifts), the distance, cost and CO₂, and how many overflowing bins the fixed schedule misses.

`COMMIT` stores route ids and per-bin ETAs; the forecasts then reset each bin's fill at its ETA. A stream can be committed only once per day (409 `ROUTES_ALREADY_COMMITTED`). `request_id` makes the call idempotent.

---

## 4. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `WASTE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-waste-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `STALE_HOURS` | `8` | |
| `SPIKE_JUMP_PCT` | `35` | |
| `COLLECTION_DROP_PCT` | `10` | |
| `MAX_TRIP_HOURS` | `3.5` | Maximum length of one trip, ending with disposal |
| `SHIFT_END_REFERENCE_HOUR` | `14` | Local hour used for the predicted fill at collection |
| `CO2_KG_PER_L_DIESEL` | `2.68` | |
| `CO2_KG_PER_L_CNG_EQUIVALENT` | `2.25` | |
| `DATASET_PATH` | `./smart_bins.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-waste-key-change-me"

# Bins that will overflow within 24 hours downtown
curl -s -H "$KEY" "http://localhost:8000/api/v1/bins/fill-forecast?district=DOWNTOWN&overflow_within_hours=24"

# Sensors that need maintenance
curl -s -H "$KEY" "http://localhost:8000/api/v1/bins/fill-forecast?sensor_issue_only=true"

# Plan tomorrow's general-waste and recycling routes against the fixed schedule
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/routes/optimize -d '{
  "request_id": "0d9c8b7a-6f5e-4d3c-8b2a-1e0f9d8c7b6a",
  "streams": ["GENERAL", "RECYCLING"],
  "must_threshold_pct": 85,
  "may_threshold_pct": 60,
  "max_detour_km": 0.8,
  "mode": "PLAN"
}'
```

Query parameters for `GET /api/v1/bins/fill-forecast`:

* filters: `stream` (repeatable), `district`, `status` (repeatable), `min_fill_pct`, `overflow_within_hours`, `sensor_issue_only`;
* `sort_by`: `urgency`, `fill`, `rate` or `bin_id`;
* paging: `page`, `page_size`.

The summary also compares tomorrow's fixed-schedule bins (count and mean fill) with the number of overflow-risk bins the schedule misses.

Errors:

* 404 `DISTRICT_NOT_FOUND`;
* 409 `ROUTES_ALREADY_COMMITTED`;
* 422 `SERVICE_DATE_OUT_OF_RANGE` (the service date must be within 7 days of the sensor data);
* 422 `VALIDATION_ERROR` (for example, a may threshold above the must threshold).

---

## 5. Data lifecycle

* Bin locations and fill data are operational, not personal. However, routes and ETAs of named drivers are employee data; keep GPS traces for 30 to 90 days.
* Keep disposal tonnages per facility for landfill-tax and diversion reporting (often 5 years or more under state or municipal rules).
* `synthetic_sensor_fault` and `synthetic_true_daily_rate_pct` exist only in the synthetic dataset, for validation. The engine never reads them.

## 6. Production hardening

* Ingest sensor data over LoRaWAN or NB-IoT (for example through The Things Stack or a vendor cloud) into a time-series store, and refit the models hourly.
* Use a road-network routing engine (OSRM, Valhalla or GraphHopper) with turn restrictions, one-way streets, truck height limits and kerb side (bins on the right-hand side for rear and side loaders).
* Replace Clarke-Wright and 2-opt with a full vehicle-routing solver with time windows, multiple trips and heterogeneous fleets (OR-Tools routing, or a VROOM or Hexaly-style solver), warm-started from today's routes.
* Weigh each lift (on-board scales or RFID weights) to calibrate per-bin density, and feed missed and overflow reports from 311 or the CRM back into the priority rules.
* Push routes to driver tablets, and confirm each lift from the arm sensor to close the loop on the forecast reset.
