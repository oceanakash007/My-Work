# Restaurant Kitchen Order Orchestration

A FastAPI + Pydantic v2 kitchen display system (KDS) and expediting engine for a single-kitchen, multi-channel restaurant: dine-in courses, pickup quotes and third-party delivery hand-offs all fed from one make line. It learns cook times from the kitchen's own prep history, books every item into a real station slot, starts the items of a course on a stagger so they land together, keeps allergen work off shared equipment, and tells each station what to start next.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `kitchen_orders.json`: the restaurant and its stations with per-period staffing, the menu with recipes, allergens and hold limits, modifiers, ingredient stock, about 4,400 prep-time observations, and 500 tickets across dine-in, pickup, delivery and drive-thru with seeded allergy conflicts and late courses. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for restaurant-local service periods. |

---

## 1. Cook-time model

Service times are log-normal, so the engine fits them in log space over the kitchen's own history:

```
ln t = a_item + sum_c b_c + e          ridge-regularised least squares (lambda = 1e-3)
p50  = exp(a_item)                     the item's median at standard preparation
b_c                                    one multiplicative factor per modifier ("well done", "extra crispy")
sigma                                  residual log standard deviation, shrunk toward a pooled value
p90  = p50 * exp(1.2816 * sigma)
```

Each item's learned median is blended with the chef's written standard by the credibility weight `n / (n + k)` (k = 40 observations), so a brand-new dish with no history quotes purely from the recipe card and converges on observed reality as tickets accumulate.

## 2. Queueing and capacity

Every station is a bank of parallel slots — grill positions, fryer baskets, sauté burners, pastry and expo hands — staffed per service period and booked as explicit intervals. Nothing is scheduled into a busy slot and no slot index above the staffed count is ever used.

```
offered load    rho = lambda * E[S] / c
modelled wait   Allen-Cunneen G/G/c approximation with C_s^2 = exp(sigma^2) - 1
observed wait   median of (actual ticket time - synchronised cook estimate) over a trailing window
```

Both numbers are reported side by side, so the expo can see when the model and the floor disagree.

## 3. Course synchronisation, holds and food safety

```
course target   max_i(earliest_start_i + cook_i)
item start      target - cook_i                       (longest cook starts first)
hold            anything that still lands early waits, and the wait is checked against limits
```

Per-item hold-quality limits are enforced (fries 5 minutes, other fried items 7 to 8, grilled 10, sorbet 2) along with the FDA Food Code 2022 rules: the four-hour limit for time as a public health control (3-501.19), hot holding at 57 °C / 135 °F (3-501.16), reheating to 74 °C / 165 °F within two hours (3-403.11), minimum cook temperatures by protein (3-401.11), and the consumer advisory for undercooked ground meat, raw shellfish and raw egg (3-603.11). When the line cannot synchronise a course inside its hold window, the engine does not quietly serve a cold plate: the course is returned with `sync_breach` set and the breach is visible on the board.

## 4. Allergens

* A declared allergen that the recipe contains and no applied modifier removes is a **conflict**: the ticket is blocked, not cooked.
* An allergen the station can cross-contact (shared fryer oil) forces the item onto the dedicated allergen-free basket with a changeover (90 seconds), and no item carrying that allergen may use that slot.
* `allergen_flagged` on the board means the ticket carries a declared allergy and needs segregation work; `allergen_conflict` is the narrower set that cannot be cooked as ordered.

On the synthetic service, all 12 seeded allergy conflicts are detected (5 of them on still-open tickets) with no false positives.

## 5. Firing

```
fireable courses -> sequence by minimum slack (the critical-ratio rule), couriers pulled forward
                 -> batch identical portions inside the batching window when the pan is big enough
                 -> check available-to-promise stock (86 board)
                 -> schedule into slots, then synchronise the course
```

Each course comes back with a decision of `FIRE`, `BLOCKED_ALLERGEN`, `EIGHTY_SIX`, `NO_STOCK` or `DEFERRED_CAPACITY`, a fire time, a predicted ready time, expected lateness, and a rounded re-promise for pickup and delivery when the quote can no longer be met. Per station the plan returns ordered instructions with slot, start, ready, hold, batch id and the minimum internal temperature to probe.

`DRY_RUN` changes nothing. `COMMIT` records the fire under a lock, so a course is never fired twice and the next commit moves on to the following course. `request_id` makes the call idempotent, and reusing a key with a different payload returns 409.

---

## 6. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # refresh the service; tickets are anchored to "now"
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `KDS_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-kds-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `CREDIBILITY_OBSERVATIONS` | `40` | k in the blend of learned and standard cook time |
| `RIDGE_LAMBDA` | `0.001` | Regularisation on the modifier coefficients |
| `SIGMA_SHRINK_OBSERVATIONS` | `25` | Shrinkage of the per-item log standard deviation |
| `CONGESTION_WINDOW_MINUTES` | `180` | Trailing window for the observed wait |
| `BATCH_WINDOW_SECONDS` | `120` | How far apart identical portions may start and still batch |
| `ALLERGEN_CHANGEOVER_SECONDS` | `90` | Changeover before a dedicated-slot cook |
| `DEDICATED_ALLERGEN_SLOTS` | `1` | Allergen-free slots per cross-contact station |
| `TIME_AS_CONTROL_MINUTES` | `240` | FDA four-hour rule |
| `HOT_HOLD_MIN_CELSIUS` / `COLD_HOLD_MAX_CELSIUS` | `57.0` / `5.0` | Holding limits |
| `REHEAT_MIN_CELSIUS` / `REHEAT_SECONDS` | `74.0` / `120` | Reheat target |
| `MAX_HOLD_MINUTES` | `30` | Ceiling before a synchronisation breach is reported |
| `AT_RISK_SLACK_MINUTES` / `CRITICAL_LATE_MINUTES` | `5.0` / `10.0` | Expedite states |
| `REPROMISE_THRESHOLD_MINUTES` | `5.0` | When to re-quote a pickup or delivery |
| `RAIL_CAPACITY_TICKETS` | `20` | Physical rail limit |
| `PRE_FIRE_LEAD_MINUTES` | `4.0` | How early a course may be pre-fired |
| `DEFAULT_HORIZON_MINUTES` | `30` | Fire horizon |
| `MAX_FIRE_TICKETS` | `200` | Tickets per fire request |
| `DATASET_PATH` | `./kitchen_orders.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-kds-key-change-me"

# The expo view: everything late, worst first, with item detail
curl -s -H "$KEY" "http://localhost:8000/api/v1/orders/board?late_only=true&sort_by=lateness&include_items=true"

# Tickets that cannot be cooked as ordered because of an allergen
curl -s -H "$KEY" "http://localhost:8000/api/v1/orders/board?allergen_conflict=true"

# What the grill and fryer should start in the next 20 minutes (dry run)
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/orders/fire -d '{
  "request_id": "b7a1c9e4-2f3d-4a5b-8c6d-7e8f9a0b1c2d",
  "mode": "DRY_RUN",
  "stations": ["GRILL", "FRY"],
  "horizon_minutes": 20,
  "allow_batching": true,
  "courier_priority": true
}'
```

Query parameters for `GET /api/v1/orders/board`: `station`, `channel`, `course`, `status`, `expedite_state`, `course_status`, `late_only`, `allergen_flagged`, `allergen_conflict`, `awaiting_fire`, `repromise_only`, `max_slack_minutes`, `table`, `include_items`, `sort_by`, `page`, `page_size`.

Errors: 404 `TICKET_NOT_FOUND`, `STATION_NOT_FOUND` or `LINE_NOT_FOUND`; 409 `COURSE_ALREADY_FIRED` or `IDEMPOTENCY_KEY_REUSED`; 413 `TOO_MANY_TICKETS`; 422 `INVALID_COURSE`, `NO_FIREABLE_COURSES` or `VALIDATION_ERROR`.

---

## 7. Data lifecycle

* Allergy declarations are health information about a guest. Keep them on the open ticket, print them on the chit, and purge them with the ticket; never fold them into a marketing profile.
* Time-and-temperature records support a HACCP plan. Health departments commonly expect cooling, cooking and holding logs to be retained for at least six months; keep the per-item probe targets and the four-hour clock with the closed ticket.
* Prep-time observations are operational data about staff performance. Aggregate them by item and period for the model, and avoid using per-cook timings for discipline without the same scrutiny any performance metric deserves.
* `synthetic_scenario` and `synthetic_allergy_conflict` exist only in the synthetic dataset, for measuring detection. The engine never reads them.

## 8. Production hardening

* Drive the board from the POS order stream and the bump-bar events in real time (WebSocket or server-sent events to the station screens), rather than polling a snapshot.
* Refit the cook-time model nightly per station and per shift, and add a day-part and staffing-level feature; alert when an item's observed times drift away from its recipe card.
* Replace the slot packer with a proper job-shop solver when the menu grows (sequence-dependent changeovers, shared ovens with deck temperatures, and pan sizes as a renewable resource).
* Integrate inventory depletion so the 86 board is driven by actual counts, and push 86'd items back to the POS and the delivery platforms automatically.
* Feed courier ETAs from the delivery partners' APIs and hold the fire until the rider is a realistic distance away, measuring the result as food-at-temperature on handover rather than ticket time alone.
