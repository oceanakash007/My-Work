# Wind Farm Performance & Curtailment

A FastAPI + Pydantic v2 engine for a 72-turbine onshore wind farm. It reads seven days of ten-minute SCADA per turbine against a met-mast reference and answers two questions: **how is every machine performing against its warranty**, and **how should the farm be curtailed over the next window**.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `wind_turbines.json`: the site and layout, the turbine model and warranted power curve, 72 turbines on feeders, the met mast, the grid connection, a market price series, noise, shadow-flicker and bat constraints, a wind forecast, the availability category and alarm catalogues, and 500 turbine-days of ten-minute SCADA with seeded conditions. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for local night windows. |

---

## 1. Performance analysis

Every ten-minute record is density-normalised the way **IEC 61400-12-1** requires for a pitch-regulated turbine:

```
rho   from measured temperature, pressure and humidity (Annex F moist-air formula)
v_norm = v · (rho / 1.225)^(1/3)
```

* The free-stream speed comes from the mast, sheared to hub height with the site exponent and scaled by each turbine's flow speed-up factor.
* The rotor-plane speed is that value after a **Jensen/Park** wake deficit with **Katic** sum-of-squares superposition and a circle-to-circle rotor overlap fraction.
* Power is read from the warranted curve in 0.5 m/s bins (method of bins), and the measured curve is binned the same way over full-performance intervals only.

**Loss attribution.** For each interval the gap between the free-stream reference and the meter is split into wake, forced outage, scheduled maintenance, grid curtailment, environmental curtailment, icing, yaw misalignment (cos³ of the nacelle-to-wind error), pitch misalignment, sensor bias and an unexplained residual. The split always reconciles to the reported loss, which the test asserts for all 500 turbine-days.

**Availability** is reported both time-based and energy-based, with minutes attributed to the IEC 61400-26 style category set, and compared against the warranty guarantee with its liquidated-damages and bonus terms.

**Findings** name what a performance engineer would chase: `ICING`, `YAW_MISALIGNMENT`, `PITCH_MISALIGNMENT`, `SENSOR_DRIFT`, `GEARBOX_TEMP_RISE`, `BLADE_DEGRADATION`, `WAKE_EXPOSURE`, `CURTAILMENT`. Measured against the seeded conditions: 89 % overall recall, 100 % on icing, yaw, pitch and gearbox temperature rise, with no false findings raised on healthy days.

## 2. Curtailment dispatch

```
drivers      GRID_EXPORT_CAP | NEGATIVE_PRICE | NOISE | SHADOW_FLICKER | BAT_PROTECTION | MAINTENANCE
per interval available power from the wind forecast and the power curve
             target = min(export cap, what the driver allows); turbines are stopped or derated to meet it
selection    least valuable energy first (price × available power), with fatigue balancing across the fleet
             using each turbine's cumulative curtailment hours
dynamics     minimum run and minimum stop times (default 30 minutes each) so machines are not cycled
output       per turbine: setpoint segments, energy available, planned and foregone, revenue foregone,
             compensation at the agreed rate, stop count, stopped and derated minutes, duty hours before/after
```

Standing constraints (night noise limits at a receptor, shadow-flicker windows, bat-protection low-wind warm-season night curtailment) are applied on top unless explicitly disabled. The response also carries farm totals and an interval-by-interval table showing the binding constraint, price and how many turbines are running.

Invariants the test proves over a full plan: no interval exceeds the export cap, no interval plans more than the wind can deliver or less than zero, every turbine's `available = planned + foregone`, every segment has a positive length and a non-negative setpoint, and no interior run or stop is shorter than the minimum.

`PLAN` changes nothing. `COMMIT` issues an instruction set under a lock; a second instruction set overlapping the same window is refused with 409 `INSTRUCTION_SET_CONFLICT`. `request_id` makes the call idempotent.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (SCADA is anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `WIND_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-wind-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `MIN_REFERENCE_KW` | `50.0` | Below this the interval is not analysed for loss |
| `MIN_VALID_INTERVALS` | `18` | Intervals needed before a day is scored |
| `POWER_CURVE_MIN_BIN_SAMPLES` | `3` | Method-of-bins minimum per bin |
| `ICING_TEMPERATURE_C` / `ICING_HUMIDITY_PCT` / `ICING_DEFICIT_THRESHOLD` | `2.0` / `93.0` / `0.08` | Icing signature |
| `YAW_ERROR_THRESHOLD_DEG` | `5.0` | |
| `PITCH_OFFSET_THRESHOLD_DEG` / `PITCH_LOSS_COEFFICIENT_PER_DEG2` | `0.7` / `0.015` | |
| `SENSOR_BIAS_THRESHOLD_MS` | `0.35` | Nacelle anemometer versus mast |
| `GEARBOX_RESIDUAL_THRESHOLD_K` / `_FRACTION` | `6.0` / `0.30` | Temperature residual against the fleet |
| `PERFORMANCE_RESIDUAL_THRESHOLD` | `0.04` | Blade or control degradation |
| `WAKE_EXPOSURE_THRESHOLD` | `0.06` | |
| `CURTAILMENT_MATERIALITY_MWH` | `0.05` | |
| `MAX_WINDOW_HOURS` | `24` | Dispatch window limit |
| `FATIGUE_WEIGHT` | `0.35` | Weight on duty balancing when choosing machines |
| `DEFAULT_PRICE_FLOOR_EUR_MWH` | `0.00` | |
| `DATASET_PATH` | `./wind_turbines.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-wind-key-change-me"

# The worst performing turbine-days, biggest loss first
curl -s -H "$KEY" "http://localhost:8000/api/v1/turbines/performance?min_lost_energy_mwh=1&sort_by=lost_energy"

# One machine's week, including its measured power curve
curl -s -H "$KEY" "http://localhost:8000/api/v1/turbines/performance?turbine_id=WTG-A01&include_power_curve=true"

# Plan a four-hour export cap at 60 % of the connection limit
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/dispatch/curtail -d '{
  "request_id": "5a4b3c2d-1e0f-4a9b-8c7d-6e5f4a3b2c1d",
  "mode": "PLAN",
  "driver": "GRID_EXPORT_CAP",
  "export_cap_kw": 90000,
  "window_start_utc": "2026-10-17T06:00:00Z",
  "window_end_utc": "2026-10-17T10:00:00Z",
  "min_run_minutes": 30,
  "min_stop_minutes": 30,
  "balance_fatigue": true
}'
```

Query parameters for `GET /api/v1/turbines/performance`: `turbine_id`, `feeder_id`, `state_code`, `finding`, `min_lost_energy_mwh`, `availability_band`, `date_from`, `date_to`, `has_scheduled_curtailment`, `include_power_curve`, `sort_by`, `page`, `page_size`.

Errors: 404 `TURBINE_NOT_FOUND` or `RECEPTOR_NOT_FOUND`; 409 `INSTRUCTION_SET_CONFLICT` or `IDEMPOTENCY_KEY_REUSED`; 413 `TOO_MANY_EXCLUSIONS`; 422 `INVALID_DATE_RANGE`, `EMPTY_WINDOW`, `WINDOW_TOO_LONG`, `WINDOW_OUTSIDE_FORECAST`, `EXPORT_CAP_INFEASIBLE`, `NO_ACTIVE_TURBINES` or `UNKNOWN_STATE`.

---

## 4. Data lifecycle

* SCADA and loss attribution are the evidence behind warranty claims and liquidated damages. Keep ten-minute data for the contract term plus the limitation period (commonly 6 years or more), and never overwrite a corrected series without versioning it.
* Curtailment instructions are a commercial and regulatory record: the network operator's instruction reference, the compensation rate and the energy foregone must be reconcilable against settlement data.
* Environmental curtailment (bat protection, noise, shadow flicker) is a planning-consent obligation. Keep proof that the regime ran, because the consent authority can ask for it.
* `synthetic_scenario` exists only in the synthetic dataset for measuring detection. The engine never reads it.

## 5. Production hardening

* Ingest SCADA from the OPC UA or vendor historian at ten-minute and one-second resolution, and reconcile energy against revenue meters rather than turbine counters.
* Replace the Jensen wake model with a calibrated engineering model or a look-up from CFD, and validate it against the measured direction-binned deficits.
* Do a proper power-curve test under IEC 61400-12-1 with a measurement mast or validated nacelle transfer function before raising a warranty claim; the in-service curve here is for triage, not contract evidence.
* Close the loop with the SCADA setpoint interface (or the park controller) and confirm each instruction was carried out, with alarms when a turbine does not follow its setpoint.
* Add a forecast-driven market-facing optimiser (day-ahead and intraday) with imbalance exposure, instead of a single price floor.
