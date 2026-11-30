# Fleet Predictive Maintenance

A FastAPI + Pydantic v2 service for mixed commercial fleets: Class 8 tractors, Class 6 box trucks, cargo vans, refuse trucks and transit buses. It turns daily telematics, brake and tyre inspections, service history and J1939 fault codes into component-level failure risk, then schedules bundled work orders into depot bays. Out-of-service units are pulled immediately, and the rest are booked around parts lead times and route commitments.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `fleet_telematics.json`: 5 depots (bays, bookings, parts stock), a component catalog, the maintenance policy and 500 vehicles with valid-check-digit VINs, 30 days of telematics, inspections, service records and fault codes. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Risk models

| Method | Components | Model |
|---|---|---|
| `WEAR_TREND` | Brakes, tyres | Least-squares fit of lining (mm) or tread (32nds) against the odometer since the last reline or tyre change, which is detected as a jump up in the readings. The fit is projected to now. Remaining life `RUL_miles = (current − service limit) / wear rate`, and `RUL_days = RUL_miles / avg miles per day`. Probability is `Phi((horizon miles − RUL) / sigma)`, with sigma from fit residuals and 15 % of RUL. |
| `INTERVAL` | Engine oil, coolant, transmission fluid, PM-A, DPF ash, battery age | Fraction of the interval used on miles, engine hours and days, whichever is worst, projected to the end of the horizon. Risk rises gradually past the interval: `0.5 × logistic(8 × (fraction − 1.4))`, at least 0.25 once overdue. PM-A is capped low because it is an inspection, not a wear part. |
| `CONDITION` | Battery | Linear trend of minimum cranking voltage, projected to 9.6 V |
| `CONDITION` | DPF | A 5-day soot mean of at least 70 % of the service level with a rising 14-day trend, projected to 85 %. Passive-regeneration saw-tooth patterns are ignored. |
| `CONDITION` | Cooling | Days at or above 105 °C in the last 14 days: `1 − e^(−0.22 × days)` |
| `CONDITION` | Lubrication | Days below 70 kPa minimum oil pressure, and a falling trend |
| `FAULT_CODE` | J1939 SPN/FMI | 100 oil pressure, 110 coolant temperature, 168 battery, 3719/3251 DPF, 4364 SCR efficiency, 5246 SCR inducement (imminent derate), 639 network. The FMI (0/1 most severe, 16/18 moderate, and so on) and the occurrence count set the probability, which is combined with other signals for the same component. |
| `COMPLIANCE` | Annual inspection | 49 CFR 396.17: the unit cannot operate once 365 days have passed since the last inspection. |

**Out-of-service limits.** Steer tyres below 4/32 in and other tyres below 2/32 in (49 CFR 393.75). Drum brake lining below 6.4 mm (1/4 in) and disc pads below 3.2 mm (1/8 in), modelled on 49 CFR 393.47. An expired annual inspection also puts the unit out of service. Service limits for planning sit above these (6/32 and 4/32 for tyres; 8 mm and 4 mm for brakes).

**Vehicle roll-up.**

* `P(any failure) = 1 − Π(1 − p_i)`, and `health_score = 100 × (1 − P)`.
* Status:
  * `OUT_OF_SERVICE`: any legal limit is breached;
  * `CRITICAL`: any component has p ≥ 0.5;
  * `WARNING`: any component has p ≥ 0.2, or the annual inspection expires within 14 days;
  * `WATCH`: any component has p ≥ 0.05;
  * `HEALTHY`: anything else.
* Expected unplanned cost per component = p × (road call and tow + downtime days × class downtime cost + 1.6 × the planned repair cost).

## 2. Scheduling

```
for each unit in scope:
  tasks = components that are out of service | annual inspection due in the horizon | p >= min_probability
          | RUL <= horizon, plus opportunistic add-ons (RUL <= 45 days or p >= 0.1) when the unit is coming in anyway
  skip components already on an open work order
priority: out-of-service / expired inspection first, then the highest expected unplanned cost
per unit:
  labour = sum(task hours × class factor) - 0.5 h setup saved per extra task
  parts  = depot stock, else today + supplier lead time
  slot   = earliest run of open days with free bay hours (one bay-day per calendar day), after parts arrive,
           avoiding route-committed dates (out-of-service units ignore route commitments and start today)
```

Each work order reports:

* the planned cost and the expected unplanned cost avoided;
* `risk_before_service`, the risk of failure while waiting for the slot;
* warnings, for example when a safety-critical component is predicted to cross its limit before the slot.

`PLAN` mode simulates against copies of depot capacity and inventory. `COMMIT` books the bay hours, reserves parts and creates `WO-` ids, so a second run does not schedule the same components again. `request_id` makes the call idempotent.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `FLEET_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-fleet-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `DEFAULT_HORIZON_DAYS` | `30` | Risk horizon for the health endpoint |
| `OPPORTUNISTIC_WINDOW_DAYS` | `45` | Remaining life within which a component is bundled into a visit |
| `BUNDLE_SETUP_SAVINGS_HOURS` | `0.5` | Labour saved per extra task in one visit |
| `MAX_SCHEDULE_WINDOW_DAYS` | `30` | |
| `COMPONENT_REPORT_MIN_PROBABILITY` | `0.05` | Components shown unless `include_all_components=true` |
| `DATASET_PATH` | `./fleet_telematics.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-fleet-key-change-me"

# Units that must not be dispatched, or are critical, at the Chicago depot
curl -s -H "$KEY" "http://localhost:8000/api/v1/fleet/health?depot_id=DEP-CHI&status=OUT_OF_SERVICE&status=CRITICAL"

# Batteries closest to failure across the fleet
curl -s -H "$KEY" "http://localhost:8000/api/v1/fleet/health?component=BATTERY&sort_by=rul"

# Plan, then commit, the Dallas depot schedule for the next 30 days
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/maintenance/schedule -d '{
  "request_id": "2c9a7e14-5b3d-4f6a-8e2b-0d1c3b5a7f9e",
  "depot_id": "DEP-DAL",
  "horizon_days": 30,
  "min_probability": 0.3,
  "mode": "PLAN"
}'
```

Query parameters for `GET /api/v1/fleet/health`:

* filters: `depot_id`, `vehicle_class` (repeatable), `status` (repeatable), `component`, `min_probability`;
* `horizon_days` (7 to 90) and `include_all_components`;
* `sort_by`: `risk`, `health_score`, `expected_cost` or `rul`;
* paging: `page`, `page_size`.

Errors:

* 404 `DEPOT_NOT_FOUND` or `VEHICLE_NOT_FOUND`;
* 422 `VALIDATION_ERROR`, including a missing scope or an invalid VIN check digit in the dataset.

---

## 4. Data lifecycle

* Under 49 CFR 396.3(c), inspection, repair and maintenance records must be kept for 1 year while the unit is in service and 6 months after it leaves the carrier's control. The annual inspection report must be kept for 14 months (49 CFR 396.21).
* Telematics is linked to a driver through dispatch and is personal data in many jurisdictions. Aggregate it to daily vehicle-level metrics (as here) for maintenance use, and keep raw GPS traces on a shorter retention schedule.
* `synthetic_condition` exists only in the synthetic dataset, so the risk models can be checked against known faults. The engine never reads it.

## 5. Production hardening

* Stream engine data from the telematics provider (Samsara, Geotab, Motive or an OEM portal) through Kafka, and compute features hourly.
* Replace the heuristic probabilities with survival models (Weibull or Cox) trained on the fleet's own failure and road-call history, and calibrate them per class and make.
* Read tyre pressure and temperature monitoring and brake-stroke sensors where fitted, rather than relying only on manual inspections.
* Persist work orders and bay bookings in PostgreSQL with an exclusion constraint per bay and day. Sync parts reservations with the parts inventory system.
* Integrate driver vehicle inspection reports (DVIR, 49 CFR 396.11): a defect the driver reports should open a task directly.
