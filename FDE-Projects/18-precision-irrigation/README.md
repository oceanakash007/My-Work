# Precision Irrigation Scheduling (FAO-56)

A FastAPI + Pydantic v2 irrigation scheduler built on **FAO Irrigation and Drainage Paper 56** (Allen, Pereira, Raes and Smith, 1998). For each zone it:

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

* computes Penman-Monteith reference ET from station weather;
* applies a crop-coefficient curve;
* runs the daily root-zone water balance;
* fuses a soil-moisture sensor after quality control;
* books refills into off-peak pump windows that the farm's zones share.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `irrigation_zones.json`: 6 farms (California, Arizona, Nebraska, Texas, Spain and Australia, so both hemispheres), 14 days of observed weather plus a 7-day forecast per farm, and 500 zones with crop, soil, system, sensor and allocation data. The generator runs the same water balance to record the true depletion, and injects sensor faults. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for farm-local windows. |

---

## 1. Science

### Reference evapotranspiration (FAO-56 eq. 6)

```
ET0 = [0.408 Δ (Rn − G) + γ (900 / (T + 273)) u2 (es − ea)] / [Δ + γ (1 + 0.34 u2)]
```

* `es` comes from Tmax and Tmin (eq. 11-12), and `ea` from RHmax and RHmin (eq. 17).
* `Δ` (eq. 13) and `γ` from station elevation (eq. 7-8).
* `Ra` from latitude and day of year (eq. 21).
* `Rso` (eq. 37), `Rns` with albedo 0.23, and `Rnl` by Stefan-Boltzmann (eq. 39).
* `G = 0` for daily steps.

Checked against FAO-56 Example 18 (Uccle, 6 July: 3.9 mm/day; the service gives 3.88) and Example 8 (Ra at 20° S on 3 September: 32.2 MJ m⁻² day⁻¹, matched exactly).

### Crop coefficient

* The single Kc curve runs initial → development (linear) → mid → late (linear), with FAO-56 Table 12 values and Table 11 stage lengths per crop.
* Kc mid and Kc end are adjusted for climate (eq. 62): `Kc + [0.04 (u2 − 2) − 0.004 (RHmin − 45)] (h / 3)^0.3`.

### Root-zone balance (eq. 85)

```
TAW = 1000 (θFC − θWP) Zr          RAW = p · TAW,   p = p_table + 0.04 (5 − ETc)   (Table 22 footnote, bounded 0.1 to 0.8)
Ks  = 1 if Dr ≤ RAW, else (TAW − Dr) / ((1 − p) TAW)                                  (eq. 84)
Dr,i = Dr,i−1 − Pe,i − I_net,i + Ks Kc ET0,i      (bounded to 0 and TAW; excess water drains)
```

* **Effective rain.** Nothing below 2 mm, then 85 %. In the forecast, rain is weighted by its probability.
* **Soil water limits.** θFC and θWP are the mid-range values of FAO-56 Table 19 per texture.

### Depletion today

1. **Model.** The balance runs from the agronomist's `balance_start` estimate through the observed weather and the recorded irrigations (net = gross × efficiency).
2. **Sensor quality control.** The sensor reading is rejected (and the model is used) when it is:
   * missing;
   * stale (older than 24 h);
   * stuck (no variation across recent readings);
   * out of range (below θWP − 0.03 or above saturation);
   * more than 30 % of TAW away from the model (`SENSOR_MODEL_DISAGREEMENT`, which catches drifted probes).
3. **Fusion.** A valid sensor is blended 70 / 30 with the model. A reading more than 0.03 above field capacity marks the zone `WATERLOGGED`.

On the synthetic dataset:

| Sensor condition | Mean error in depletion |
|---|---|
| Healthy sensor | about 2 % of TAW |
| Faulty or missing sensor (model used instead) | about 5 % of TAW |
| Drifted probe (28 of 30 caught) | caught by the disagreement check |

### Status

| Status | When |
|---|---|
| `STRESSED` | Ks < 0.8 |
| `IRRIGATE_NOW` | Dr ≥ RAW |
| `APPROACHING` | Depletion is projected to reach RAW within 2 days |
| `OK` | Otherwise |
| `WATERLOGGED` | The sensor reads above field capacity |

`days_to_trigger` counts the forecast days until RAW is reached, taking into account irrigations that have already been scheduled.

## 2. Scheduling

```
priority      lowest Ks, then soonest trigger, then deepest depletion
night         the night before the trigger day (water reaches the root zone the next morning);
              if the pump is full, try earlier nights, then later ones (with a stress warning)
net           projected depletion at the end of that day × refill_fraction (below 1.0 = regulated deficit)
gross         net / (efficiency × (1 − LR)),  LR = ECw / (5 · ECe_threshold − ECw)   (FAO-29)
runtime       gross / application rate, in whole minutes, split across nights by max run time and window length
pump          hourly slots per farm; the sum of zone flows (rate mm/h × ha × 10 = m³/h) never exceeds pump capacity
window        farm-local off-peak hours (IANA time zone); stressed zones may start immediately if allowed
deferral      if likely rain (probability ≥ 0.7) within 48 h covers at least half of the net depth, defer (unless stressed)
allocation    gross is capped at the remaining seasonal allocation; a zone with nothing left is ALLOCATION_EXHAUSTED
cost          kWh = m³ × farm kWh/m³, priced per hour at the off-peak, mid or peak tariff
```

Zone outcomes: `SCHEDULED`, `DEFERRED_RAIN`, `NOT_NEEDED`, `UNSCHEDULED_CAPACITY`, `ALLOCATION_EXHAUSTED` or `FLOW_EXCEEDS_PUMP`.

Warnings cover:

* deficit caps from the allocation;
* split refills;
* events pushed past the trigger;
* the leaching fraction;
* sprinkler drift when the forecast wind is above 4.5 m/s.

`PLAN` mode works on a copy of the pump bookings. `COMMIT` books pump hours, stores the events with `IRR-` ids (later projections include them) and deducts the allocation. `request_id` makes the call idempotent.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `IRRIGATION_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-irrigation-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `SENSOR_MAX_AGE_HOURS` | `24` | |
| `SENSOR_DISAGREEMENT_FRACTION_TAW` | `0.30` | |
| `SENSOR_WEIGHT` | `0.7` | Weight of a valid sensor in the blend |
| `RAIN_DEFER_PROBABILITY` | `0.7` | |
| `RAIN_DEFER_FRACTION_OF_NET` | `0.5` | |
| `STRESSED_KS` | `0.8` | |
| `DATASET_PATH` | `./irrigation_zones.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

All balance calculations use the dataset's `as_of_date`, so the weather, forecast and sensor timestamps stay consistent. `/health` reports `data_age_days`, and the service logs a warning when the data is more than a day old.

### Examples

```bash
KEY="X-API-Key: dev-irrigation-key-change-me"

# Zones that need water now or soon at the Yuma farm
curl -s -H "$KEY" "http://localhost:8000/api/v1/zones/water-status?farm_id=FARM-YUM&status=STRESSED&status=IRRIGATE_NOW&status=APPROACHING"

# Sensors needing a field visit
curl -s -H "$KEY" "http://localhost:8000/api/v1/zones/water-status?sensor_issue_only=true&include_projection=false"

# Plan three nights of irrigation for Lubbock with a 90 % deficit refill
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/irrigation/schedule -d '{
  "request_id": "6d1f3e9a-2b4c-4d8e-9f0a-1b2c3d4e5f60",
  "farm_id": "FARM-LBK",
  "horizon_days": 3,
  "refill_fraction": 0.9,
  "respect_off_peak": true,
  "mode": "PLAN"
}'
```

Query parameters for `GET /api/v1/zones/water-status`:

* filters: `farm_id`, `crop` (repeatable), `status` (repeatable), `min_depletion_pct`, `sensor_issue_only`;
* `include_projection`: include the 7-day projection;
* `sort_by`: `urgency`, `depletion_pct`, `days_to_trigger` or `zone_id`;
* paging: `page`, `page_size`.

Errors:

* 404 `FARM_NOT_FOUND` or `ZONE_NOT_FOUND`;
* 503 `FORECAST_UNAVAILABLE`;
* 422 `VALIDATION_ERROR`.

---

## 4. Data lifecycle

* Water-use records (volumes per zone and date) support allocation reporting to irrigation districts and water authorities, such as California SGMA groundwater reporting or Spanish basin authority (Confederación Hidrográfica) concessions. Keep them for at least the reporting period plus audit time, commonly 5 to 7 years.
* Weather and sensor time series can be rolled up to daily values after 90 days.
* Farm locations and yields are commercially sensitive. Restrict API keys per farm and never expose one grower's data to another.
* `synthetic_true_depletion_mm` and `synthetic_sensor_fault` exist only in the synthetic dataset, for validation. The engine never reads them.

## 5. Production hardening

* Ingest weather from station networks (CIMIS in California, AZMET in Arizona, the Nebraska Mesonet, SIAR in Spain, SILO in Australia) and forecasts from a numerical weather prediction API.
* Use the dual crop coefficient (Kcb + Ke) for wetting-pattern-sensitive systems such as drip on young orchards, and remote-sensing Kc from NDVI or ET from OpenET.
* Model multiple sensor depths and soil layers, and calibrate each probe to its soil (factory calibrations can be off by 0.03 to 0.05 m³/m³).
* Replace the greedy pump packer with a mixed-integer schedule (OR-Tools CP-SAT) that includes hydraulic zone groups, pressure limits and demand charges.
* Push the committed events to the irrigation controllers (for example over Modbus, an MQTT gateway or the vendor's cloud API), confirm applied volumes from flow meters, and feed them back into the balance.
