# Drone Delivery Flight Planning

A FastAPI + Pydantic v2 flight-planning engine for a small unmanned aircraft parcel network: six launch sites, a mixed multirotor and hybrid VTOL fleet, a modelled airspace with no-fly polygons and temporary flight restrictions, an hourly weather tape, and 500 delivery missions. It answers whether each mission can be flown today, and builds the day's flights with real routing, wind and energy arithmetic.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `drone_missions.json`: the service area, 6 depots with pads and battery benches, 16 aircraft, the airspace (no-fly, temporary restrictions, controlled grids, noise zones, obstacles), 28 alternate landing sites, 24 hours of weather and 500 missions with seeded blocking scenarios. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Geometry and routing

* Distances use the haversine formula on a sphere of radius 6,371.0088 km; bearings use the standard initial-bearing formula.
* Polygon work projects to a local equirectangular plane about the service-area centre, so no-fly, restriction, controlled-airspace and noise polygons are tested with exact ray-casting and segment crossing.
* A straight line that would enter a no-fly polygon, an active temporary flight restriction, or a controlled grid the operator is not authorised for is replaced by the shortest path through a **visibility graph** built from buffered polygon corners (Dijkstra over the corner set). The returned waypoints are a real detour, and the test asserts a routed corridor is never shorter than the straight line it replaces.

## 2. Wind triangle and energy

```
crosswind, tailwind from the wind vector against the track
WCA = asin(−crosswind / TAS)        heading = track + WCA
GS  = TAS·cos(WCA) + tailwind       crosswind ≥ TAS means the track cannot be held
```

Energy is power × time per phase — climb, loaded cruise out, descent, delivery hover, climb out, empty cruise home, descent, landing hover. Rotor power follows momentum theory, so hover and climb scale with disc loading and mass rather than a flat constant. Every plan keeps:

```
energy_required + reserve ≤ usable energy = battery capacity × usable depth of discharge
```

with a diversion allowance to the nearest alternate landing site, and a default reserve of 20 %.

## 3. Rules enforced

| Constraint | Rule |
|---|---|
| Airspace | No-fly and restriction polygons with buffers (150 m, 200 m), controlled grids needing authorisation (100 m buffer) |
| Altitude | Ceiling of 121.9 m above ground (400 ft, 14 CFR 107.51), obstacle clearance 15 m |
| Weather | Gust and sustained wind against the airframe limit, visibility floor of 4,828 m (3 statute miles), precipitation and cloud base |
| Night | Anti-collision lighting required for night operation (14 CFR 107.29) |
| Noise | Local curfew polygons and hours |
| Mass | Payload limit and maximum take-off mass per airframe |
| Landing zone | Clear diameter against the aircraft footprint, slope and obstruction clearance |
| Airworthiness | Flight hours to the next inspection, so a maintenance-due aircraft is not dispatched |

Each mission comes back `FEASIBLE`, `MARGINAL` or `BLOCKED`, naming the binding constraint and its detail (with the regulation where one applies), the eligible aircraft, the energy margin, and — when blocked by weather or airspace timing — the next hour at which it would fly.

**Measured on the synthetic day:** every seeded unflyable mission is caught (none reported feasible), and the binding constraint names the seeded cause in 96 % of cases; the remainder breach a different rule first, which the response states.

## 4. Scheduling and commit

Flights are assigned to aircraft and pads with no overlap, pad hold and turnaround times respected, timelines ordered (block start → departure → delivery → arrival → block end), and deliveries inside the customer window. `PLAN` changes nothing; `COMMIT` books the aircraft, pads and battery benches under a lock and refuses a mission already committed. `request_id` makes the call idempotent.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (weather is anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `DRONE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-drone-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `RESERVE_FRACTION` | `0.20` | Battery reserve held back |
| `NO_FLY_BUFFER_M` / `TFR_BUFFER_M` / `CONTROLLED_BUFFER_M` | `150` / `200` / `100` | Polygon buffers |
| `MIN_CRUISE_ALTITUDE_M` / `MAX_ALTITUDE_AGL_M` | `40` / `121.9` | Cruise band |
| `OBSTACLE_CLEARANCE_M` / `OBSTACLE_LATERAL_BUFFER_M` | `15` / `200` | |
| `CORRIDOR_HALF_WIDTH_M` | `120` | Corridor width for airspace tests |
| `DELIVERY_HOVER_SECONDS` / `DEPOT_HOVER_SECONDS` | `60` / `20` | |
| `MIN_VISIBILITY_M` | `4828` | 3 statute miles |
| `MAX_ALTERNATE_DISTANCE_KM` | `8.0` | Diversion allowance |
| `MARGINAL_ENERGY_MARGIN_PCT` | `12.0` | Below this margin a flight is marginal |
| `MARGINAL_WIND_FRACTION` / `MARGINAL_HEADWIND_FRACTION` | `0.85` / `0.50` | Wind bands |
| `LZ_FOOTPRINT_FACTOR`, `MIN_LZ_DIAMETER_M`, `MAX_LZ_SLOPE_PCT` | `2.5`, `3.0`, `10.0` | Landing-zone rules |
| `MAX_PLAN_MISSIONS` | `200` | Missions per plan request |
| `PAD_LAUNCH_HOLD_MINUTES` / `SCHEDULE_STEP_MINUTES` | `3` / `2` | |
| `DATASET_PATH` | `./drone_missions.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-drone-key-change-me"

# Everything blocked, grouped by what stopped it
curl -s -H "$KEY" "http://localhost:8000/api/v1/missions/feasibility?verdict=BLOCKED&sort_by=constraint"

# Medical missions that can fly in the next few hours
curl -s -H "$KEY" "http://localhost:8000/api/v1/missions/feasibility?priority=MEDICAL&verdict=FEASIBLE&hour_from=8&hour_to=14&include_legs=true"

# Plan (then commit) one depot's day
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/flights/plan -d '{
  "request_id": "3c2b1a09-8f7e-4d6c-5b4a-3e2d1c0b9a87",
  "mode": "PLAN",
  "depot_id": "DEP-01",
  "reserve_fraction": 0.25,
  "allow_marginal": false
}'
```

Query parameters for `GET /api/v1/missions/feasibility`: `status`, `priority`, `depot_id`, `verdict`, `constraint`, `payload_band_filter`, `distance_band_filter`, `hour_from`, `hour_to`, `reserve_fraction`, `include_legs`, `sort_by`, `page`, `page_size`.

Errors: 404 `MISSION_NOT_FOUND`, `DEPOT_NOT_FOUND` or `NO_MISSIONS`; 409 `MISSION_ALREADY_COMMITTED` or `IDEMPOTENCY_KEY_REUSED`; 413 `TOO_MANY_MISSIONS`; 422 `INVALID_HOUR_RANGE` or `VALIDATION_ERROR`.

---

## 6. Data lifecycle

* Flight records support airworthiness and incident investigation. Part 107 operators must report certain accidents to the FAA within 10 days, and keeping flight logs, maintenance records and weather at the time of flight for at least two years is normal practice.
* Delivery addresses and customer references are personal data: keep them for the delivery and its dispute window, then reduce the record to the flight track and aggregate statistics.
* Airspace authorisations (LAANC or equivalent) expire. The authorisation reference and its validity window belong with the flight record, not just in the operator's inbox.
* `synthetic_scenario` exists only in the synthetic dataset for measuring detection. The engine never reads it.

## 7. Production hardening

* Replace the static airspace file with live sources: LAANC facility maps, NOTAMs and temporary flight restrictions, refreshed on a schedule and re-checked immediately before launch.
* Use real terrain and obstacle data (digital elevation model plus obstacle database) for clearance rather than modelled obstacle heights, and fly a terrain-following cruise profile.
* Feed per-airframe power models calibrated from flight telemetry instead of momentum theory alone, and re-fit as batteries age; track state of health per battery pack rather than per aircraft.
* Add detect-and-avoid and a command-and-control link budget, with a lost-link procedure and geofence enforcement on the aircraft, not only in the planner.
* Drive the schedule from live pad occupancy and battery-swap state, and replan continuously as weather observations arrive.
