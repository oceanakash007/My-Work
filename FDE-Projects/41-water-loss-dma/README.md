# Water Loss & District Metered Area Balance

A FastAPI + Pydantic v2 engine for district metered area (DMA) water balance, leakage analysis and active leakage control planning. It reconciles each district against the IWA/AWWA M36 standard water balance, estimates leakage bottom-up from minimum night flow, detects bursts and other anomalies in the logger series, and schedules the next round of survey, pressure-management and repair work against a budget and real crews.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `water_network.json`: the utility and its economics, 24 districts with connection and mains data, a 207-row meter register, 17 pressure-reducing valves, known leaks, 8 crews, the intervention catalogue, last year's water balance, and 500 district-days of 15-minute inlet, outlet and pressure logging with seeded anomalies. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Standard water balance (IWA / AWWA M36)

```
system input volume = authorised consumption (billed metered + billed unmetered
                                              + unbilled metered + unbilled unmetered)
                    + apparent losses (customer meter under-registration
                                       + unauthorised consumption
                                       + systematic data handling errors)
                    + real losses                      ← the top-down residual
```

Meter under-registration is recovered from the register rather than assumed:

```
M = B / (1 − e)                       B billed volume, e the data-handling error rate
under-registration = M / (1 − u) − M  u the volume-weighted under-registration of the meter cohorts
```

The balance reconciles by construction, and the test proves it for every district: system input equals the sum of its parts to the cubic metre, and non-revenue water equals system input less billed consumption.

## 2. Minimum night flow and leakage

* **MNF** is the lowest rolling one-hour mean of net inflow inside the 02:00–04:00 window.
* Legitimate night use, assessed on the same hour, is subtracted to give the **net night flow**.
* That is converted to a daily leakage volume with the zone's own **night-day factor**, `NDF = Σ_t (P_t / P_MNF)^N1 · dt`, so a zone that is pressure-managed overnight is not credited with daytime leakage it does not have.
* The bottom-up estimate is reported next to the top-down residual, with the variance between them, because a large gap means the balance inputs are wrong.

**Performance indicators.** Unavoidable annual real losses (UARL) from the standard formula with its validity conditions checked (connection density above 20 per km, pressure above 25 m — the service says when the formula does not apply), the current annual real losses (CARL), the **infrastructure leakage index** ILI = CARL / UARL with its band, litres per connection per day, and litres per connection per day per metre of pressure.

**Detections** from the series: `BURST`, `STEP_CHANGE`, `GRADUAL_LEAK`, `REPAIRED_LEAK`, `METER_UNDER_REGISTRATION`, `UNAUTHORISED_CONSUMPTION`, `SEASONAL_DEMAND`, `PRESSURE_TRANSIENT`, `SENSOR_DRIFT` and `DATA_GAP`, each with severity, confidence, estimated flow and the evidence behind it. On the synthetic network every seeded overnight burst is found, and each detection carries a calibrated confidence.

## 3. Active leakage control planning

```
candidates    step test, night-flow sweep, correlator survey, acoustic survey, satellite analysis,
              pressure management, direct repair of a known leak
benefit       expected recovery (litres/day) × marginal cost of water over the benefit horizon,
              using each intervention's find fraction for surveys and the leak's own flow for repairs
economics     benefit-cost ratio, net benefit, payback months; the economic level of leakage and the
              economic intervention frequency are reported per district
scheduling    crews with skills, shifts and daily hour limits; night-only work (step tests and night
              flow sweeps) scheduled inside the night window; no crew double-booked
pressure      a pressure-management task never takes the critical point below the service minimum
              (15 m) or the regulatory floor (7 m)
selection     best value first until the budget or task cap binds, with a payback cap if given
```

The test asserts all of it on a real plan: inside budget, inside the task cap, every task matched to a crew holding the skill, night-only work at night, no crew overlapping itself or exceeding its daily hours, and benefit − cost = net benefit for every task.

`PLAN` changes nothing. `COMMIT` records the work under a lock, the districts then show their committed actions, and re-committing the same work returns 409 `ACTION_ALREADY_COMMITTED`. `request_id` makes the call idempotent.

---

## 4. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (logger data is anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `WATER_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-water-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `NIGHT_WINDOW_START_HOUR` / `NIGHT_WINDOW_END_HOUR` | `2` / `4` | MNF window |
| `MNF_AVERAGING_MINUTES` | `60` | Rolling mean length |
| `RECENT_DAYS` / `MIN_BASELINE_DAYS` | `3` / `5` | Current versus baseline comparison |
| `STEP_CHANGE_LPS` / `STEP_CHANGE_FRACTION` / `STEP_ABRUPTNESS` | `1.2` / `0.12` / `0.45` | Burst signature |
| `TREND_RISE_FRACTION` | `0.025` | Gradual-leak signature |
| `UNDER_REGISTRATION_SHARE` / `_RATE` | `0.045` / `0.05` | Apparent-loss defaults |
| `UNAUTHORISED_SHARE` / `UNAUTHORISED_DEFAULT_FRACTION` | `0.025` / `0.0025` | |
| `MIN_DATA_COMPLETENESS` | `0.97` | Below this a day is not scored |
| `UARL_MIN_CONNECTION_DENSITY` / `UARL_MIN_PRESSURE_M` | `20.0` / `25.0` | Validity conditions |
| `MIN_SERVICE_PRESSURE_M` / `REGULATORY_FLOOR_PRESSURE_M` | `15.0` / `7.0` | Pressure limits |
| `MAX_PRESSURE_REDUCTION_M` / `MIN_PRESSURE_REDUCTION_M` | `15.0` / `1.0` | PRV adjustment bounds |
| `STEP_TEST_WINDOW_START_HOUR` / `_END_HOUR` | `0` / `5` | Night-only work window |
| `DATASET_PATH` | `./water_network.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-water-key-change-me"

# Districts with the worst infrastructure leakage index
curl -s -H "$KEY" "http://localhost:8000/api/v1/dma/balance?min_ili=4&sort_by=ili"

# Districts where the loggers found something this week
curl -s -H "$KEY" "http://localhost:8000/api/v1/dma/balance?has_detections=true&detection_type=BURST"

# Plan a 40,000 budget of leakage work over the next three days
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/leaks/investigate -d '{
  "request_id": "6b5a4c3d-2e1f-4a0b-9c8d-7e6f5a4b3c2d",
  "mode": "PLAN",
  "budget": "40000.00",
  "window_hours": 72,
  "max_tasks": 12,
  "allow_pressure_management": true,
  "max_payback_months": 18
}'
```

Query parameters for `GET /api/v1/dma/balance`: `district_id`, `region`, `loss_band`, `ili_band_filter`, `detection_type`, `has_detections`, `has_committed_actions`, `min_mnf_change_lps`, `min_ili`, `date_from`, `date_to`, `sort_by`, `page`, `page_size`.

Errors: 404 `DISTRICT_NOT_FOUND` or `NO_DISTRICTS_IN_SCOPE`; 409 `ACTION_ALREADY_COMMITTED` or `IDEMPOTENCY_KEY_REUSED`; 413 `SCOPE_TOO_LARGE`; 422 `INVALID_DATE_RANGE` or `VALIDATION_ERROR`.

---

## 5. Data lifecycle

* The annual water balance and its component estimates are reported to the regulator (Ofwat's leakage reporting in England and Wales, state loss-audit rules in the US under AWWA M36). Keep the inputs, the validity flags and the method version with each published figure so an audit can reproduce it.
* Logger data is operational, but customer meter reads are personal data when tied to a household: aggregate them to the district for balance work and keep the raw reads under the billing system's retention rules.
* Repair and survey records support the economic level of leakage calculation over years; keep them with the cost and the measured recovery, not just the invoice.
* `synthetic_scenario` exists only in the synthetic dataset for measuring detection. The engine never reads it.

## 6. Production hardening

* Ingest 15-minute logger data through the telemetry historian with quality flags, and reject or interpolate gaps explicitly rather than silently averaging over them.
* Add a hydraulic model (EPANET or the utility's calibrated model) so pressure management is simulated against the critical point rather than estimated from the logged average zone pressure.
* Replace the fixed find fractions with survey outcomes measured per crew, technology and district type, and refit them each year.
* Use acoustic or satellite leak-detection vendor results as evidence inputs, and close the loop by measuring the night-flow drop after each repair.
* Persist districts, detections and tasks in PostgreSQL with the repair history, and publish events so the works management system creates the jobs rather than a planner copying them.
