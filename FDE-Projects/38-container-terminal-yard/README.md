# Container Terminal Yard Planning & Crane Sequencing

A FastAPI + Pydantic v2 service for the landside half of a container terminal. It audits every box in the stacking yard against the rules that actually govern a slot — gantry reach and stacking height, weight sequence, ground bearing, reefer plugs, IMDG segregation, the out-of-gauge pad, customs inspection access — prices the rehandles that each slot will cost when the box has to come out again, tracks dwell and demurrage, and sequences a vessel's ship-to-shore cranes bay by bay.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `yard_inventory.json`: a fictional 14-block terminal with RTG and RMG blocks, reefer plug rows, a dangerous-goods stack and an out-of-gauge pad; 3 berths with 7 ship-to-shore cranes; 4 vessel calls with bay-by-bay stowage, 510 inbound units and load lists; straddle carriers, terminal tractors and reach stackers; the IMDG 7.2.4 segregation table; the demurrage tariff; and 500 containers with valid ISO 6346 check digits. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Slot geometry

A slot is `block / bay / row / tier`. Blocks are single-length (20 ft, 40 ft or 45 ft), which is how terminals actually keep stacks workable, so a stack is exactly one `(block, bay, row)` column of tiers.

```
x = block.centre_x + (bay - (bays + 1)/2) * bay_pitch_m      # 6.4 m per 20 ft bay, 12.8 m per 40 ft
y = block.centre_y + (row - (rows + 1)/2) * row_pitch_m      # 2.6 m per row
```

Travel distance for a box is the horizontal distance from its slot to its exit point: the berth of its onward vessel, the on-dock rail head, or the truck gate.

## 2. The rule book

Every rule below is checked by one function, so an audit of an occupied slot and a feasibility test of an empty one cannot disagree. Each produces a named finding; a refusal from the planner always carries the rule that blocked it.

| Rule | Severity | Test |
|---|---|---|
| `SLOT_LENGTH_MISMATCH` | blocking | The block does not take this container length. |
| `TIER_LIMIT_EXCEEDED` | blocking | Above the block's own stacking height. |
| `CRANE_TIER_EXCEEDED` | blocking | Above the gantry's height: an RTG here is 1-over-4 or 1-over-5, the RMG on `Y14` is 1-over-3. |
| `CRANE_REACH_EXCEEDED` | blocking | Row outside the gantry span (row 7 of `Y13` is a truck lane the 6-row RTG cannot reach). |
| `SLOT_NOT_SUPPORTED` | blocking | The tier below is empty. |
| `WEIGHT_STACK_INVERSION` | blocking | Heavier than the box below by more than `STACK_WEIGHT_TOLERANCE_KG` (2 t). |
| `STACK_WEIGHT_LIMIT` | blocking | Stack mass over the block's pavement ground-bearing limit. |
| `REEFER_NO_PLUG` | blocking | Reefer outside a plug row, or above the tier the plug rack reaches. |
| `REEFER_PLUG_OVERSUBSCRIBED` | blocking | More reefers in the row than it has plugs. |
| `HAZ_OUTSIDE_AREA` | blocking | An IMDG box outside the dangerous-goods stack. |
| `IMDG_SEGREGATION_BREACH` | blocking | See below. |
| `OOG_OUTSIDE_AREA` / `OOG_STACKING_BREACH` | blocking | Out-of-gauge box off the pad, or not standing clear on the ground. |
| `BLOCK_OCCUPANCY_LIMIT` | blocking (planning only) | The block is at or over `max_plan_occupancy_pct`. |
| `CUSTOMS_ACCESS_BLOCKED` | high (blocking when planning) | A held box must sit in an inspection row, within the inspection tier reach, with nothing on top. |
| `REHANDLE_RISK` | high | `REHANDLE_FLAG_THRESHOLD` (2) or more boxes on top leave later. |
| `DWELL_FREE_TIME_EXCEEDED` | high | Free time has expired and demurrage is running. |
| `APPOINTMENT_MISMATCH` | high | Window closed, window outside the onward vessel's berth window, or window opening before the expected customs release. |
| `CUSTOMS_HOLD_BLOCKS_LOAD` | high | On a vessel load list under an active hold. |
| `BLOCK_CONGESTION` | advisory | Block at or over `CONGESTION_THRESHOLD_PCT` (85 %). |
| `REEFER_MONITORING_OVERDUE` | advisory | No temperature reading for twice the box's monitoring interval. |

Reserved-area rules (`HAZ_AREA_RESERVED`, `REEFER_BLOCK_RESERVED`, `OOG_AREA_RESERVED`, `EMPTY_DEPOT_RESERVED`) stop the planner from filling special capacity with ordinary boxes.

### IMDG segregation

Hazard class pairs come from the segregation table of **IMO IMDG Code 7.2.4**. The code is translated to an ashore separation, as port dangerous-goods by-laws do, and in every case the two boxes may not share a stack:

| Code | Requirement | Minimum horizontal distance |
|---|---|---|
| 1 | Away from | 3 m |
| 2 | Separated from | 6 m |
| 3 | Separated by a complete compartment or hold from | 12 m |
| 4 | Separated longitudinally by an intervening complete compartment or hold from | 24 m |

Classes 1 (explosives) and 7 (radioactive) are not accepted at this terminal, so only codes 1 and 2 occur in the data; the distances for 3 and 4 are carried in the dataset for completeness. A breach names both the code and the measured distance, for example *class 3 is 2.6 m from BRVU1000628; IMDG 7.2.4 segregation code 2 (Separated from) requires 6.0 m*.

## 3. Rehandles: the thing worth optimising

A **rehandle** (shift) happens when a box has to be lifted only to reach another one. The measure used throughout is the number of **inversions**:

```
auditing an occupied slot    rehandles(c) = |{ b above c : departure(b) > departure(c) }|
scoring a candidate slot     rehandles(c) = |{ b in stack : departure(b) < departure(c) }|
```

The two are mirror images of the same pair count, which is the standard lower bound for the container relocation problem. Slot cost is

```
cost = rehandle_weight * inversions
     + travel_weight  * travel_distance_m / 100
     + congestion_weight * block_occupancy_pct / 100
     + 0.05 * (tier - 1) + 0.02 * stack_height
```

The planner assigns boxes latest-departure-first, so earlier departures land on top of later ones. On every call it runs the same work list twice — once choosing the minimum-cost slot, once taking the first free slot in `block, bay, row, tier` order — and returns the assignment with fewer rehandles, reporting both totals in `rehandle_comparison`. On the seeded dataset the greedy pass needs **0** rehandles where the first-free-slot baseline needs **56** for the same 272 relocations.

Relocating a buried box is a dig: with `include_shifts` (the default) the boxes above come off first and are re-slotted too, tagged `YARD_SHIFT`; without it, a buried target is refused with `CONTAINER_BURIED`.

## 4. Dwell and demurrage

Free time is 4 days for truck delivery, 5 for rail and 7 for transhipment. Demurrage is charged per day commenced and escalates through the tariff bands:

| Band | Days after free time | Rate multiplier |
|---|---|---|
| 1 | 1 to 5 | 1.0 |
| 2 | 6 to 10 | 1.75 |
| 3 | 11 onwards | 3.0 |

The per-box daily rate is the base rate scaled for length (20/40/45 ft), equipment type (a reefer is 2x) and out-of-gauge handling. The GET summary returns the accrued total, the next seven days' exposure and a prioritised long-dwell list.

## 5. Crane sequencing

For a vessel call:

1. **Bay split.** The bays are partitioned into contiguous groups, one per assigned ship-to-shore crane, minimising the heaviest group (binary search on the limit). Contiguity is what keeps cranes from crossing.
2. **Work order per bay.** On-deck discharge top down, hatch covers off, below-deck discharge top down, below-deck load bottom up, hatch covers on, on-deck load bottom up. Hatch covers are only worked when there is below-deck work in that bay.
3. **Twin lift.** Two 20 ft boxes on the same tier and deck in adjacent rows, neither out of gauge, whose combined weight is within the spreader's twin capacity, are merged into one cycle on a twin-capable crane.
4. **Cycle time.** `60 / moves_per_hour`, multiplied by 1.12 below deck (cell guides), 1.15 for a twin lift, 1.5 for out-of-gauge (special gear), 1.08 for a reefer (unplug and plug) and 1.10 for IMDG.
5. **Yard side.** Terminal tractor capacity is `tractors * 60 / (2 * mean_distance / speed + tractor_fixed_minutes)`; yard crane capacity is the gantries on the blocks involved times their move rate times `YARD_CRANE_VESSEL_SHARE`. Whichever of quay cranes, yard cranes and tractors is smallest is the `binding_constraint`, and the shortfall becomes waiting time on the quay.
6. **Rates.** `net_moves_per_hour` counts container moves over pure crane cycle time. `gross_moves_per_hour` adds hatch covers, yard waiting, crane interference (`CRANE_INTERFERENCE_PCT` of cycle time when more than one crane works the ship) and the fixed berth overhead. Hatch covers are never counted as moves.
7. **Berth window.** Completion is the longest crane's gross time from `max(ETA, now)`. Slack against the ETD gives the risk: `HIGH` when negative, `MEDIUM` under 2 h, otherwise `LOW`.

Load items are refused by name: `CUSTOMS_HOLD_BLOCKS_LOAD`, `CRANE_OUTREACH_EXCEEDED`, `CRANE_SWL_EXCEEDED`, `CONTAINER_NOT_IN_YARD`.

`PLAN` computes everything and mutates nothing. `COMMIT` applies the slot assignments under a lock, adds the vessel's discharged units to the yard inventory, and records the plan; a second `COMMIT` for the same vessel is a 409. `request_id` makes the call idempotent and the same key with a different body is a 409.

---

## 6. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `TERMINAL_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-terminal-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `STACK_WEIGHT_TOLERANCE_KG` | `2000` | How much heavier a box may be than the one below it |
| `REHANDLE_FLAG_THRESHOLD` | `2` | Boxes on top that leave later before `REHANDLE_RISK` is raised |
| `CONGESTION_THRESHOLD_PCT` | `85` | Block occupancy at which congestion is reported |
| `LONG_DWELL_DAYS` | `10` | Dwell at which a box joins the long-dwell count |
| `HATCH_COVER_MINUTES` | `2.5` | One hatch cover move |
| `BELOW_DECK_CYCLE_FACTOR` | `1.12` | Cell-guide penalty |
| `TWIN_LIFT_CYCLE_FACTOR` | `1.15` | Twin cycle against a single cycle |
| `OUT_OF_GAUGE_CYCLE_FACTOR` | `1.5` | Special gear |
| `REEFER_CYCLE_FACTOR` | `1.08` | Unplug and plug |
| `IMDG_CYCLE_FACTOR` | `1.10` | Reduced speed for dangerous goods |
| `CRANE_INTERFERENCE_PCT` | `4` | Lost cycle time when several cranes work one ship |
| `FIXED_BERTH_OVERHEAD_MINUTES` | `25` | Lashing, gang change, gear handover |
| `TRACTOR_FIXED_MINUTES` | `4` | Queue and hoist time in a tractor cycle |
| `YARD_CRANE_VESSEL_SHARE` | `0.5` | Share of yard gantry capacity dedicated to the ship |
| `REEFER_MONITORING_GRACE_FACTOR` | `2.0` | Multiple of the monitoring interval before an alert |
| `MAX_PLAN_CONTAINERS` | `900` | 413 above this |
| `MAX_WORK_QUEUE_MOVES` | `1200` | Cap on moves returned per crane |
| `DATASET_PATH` | `./yard_inventory.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-terminal-key-change-me"

# Every box whose slot breaks a stacking rule, worst first
curl -s -H "$KEY" "http://localhost:8000/api/v1/yard/containers?status=BLOCKED&sort_by=priority&page_size=20"

# Long-dwell boxes that are already accruing demurrage
curl -s -H "$KEY" "http://localhost:8000/api/v1/yard/containers?min_days_past_free_time=1&sort_by=demurrage"

# Plan the discharge slots and crane work queues for a vessel call
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/yard/plan -d '{
  "request_id": "7f1c4e2a-9b84-4d61-8c3f-2a5e6d0b1c97",
  "mode": "PLAN",
  "vessel_id": "VSL-001",
  "rehandle_weight": 1.5,
  "travel_weight": 0.25,
  "congestion_weight": 0.5
}'

# Re-slot every box with a rule breach or a rehandle problem, and commit it
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/yard/plan -d '{
  "request_id": "0b3d5f71-6c2e-4a90-b8d1-5e7f9a2c4b13",
  "mode": "COMMIT",
  "relocate_flagged": true,
  "include_shifts": true
}'
```

Query parameters for `GET /api/v1/yard/containers`:

* filters: `block_id`, `block_type` (repeatable), `destination_mode` (repeatable), `type_code` (repeatable), `onward_vessel_id`, `hazardous_only`, `out_of_gauge_only`, `customs_hold`, `finding` (repeatable rule code), `status` (repeatable), `min_rehandles`, `min_dwell_days`, `min_days_past_free_time`;
* `sort_by`: `priority`, `rehandles`, `demurrage`, `dwell`, `departure` or `container_id`;
* paging: `page`, `page_size` (up to 200).

Errors:

* 401 `API_KEY_MISSING`, `API_KEY_INVALID`;
* 404 `BLOCK_NOT_FOUND`, `VESSEL_NOT_FOUND`, `CONTAINER_NOT_FOUND`;
* 409 `VESSEL_PLAN_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`, `SLOT_DOUBLE_ASSIGNED`;
* 413 `TOO_MANY_CONTAINERS`;
* 422 `NO_PLANNABLE_CONTAINERS`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`.

---

## 7. Data lifecycle

* Container and stowage data is commercial, not personal, but it is customs data: bills of lading, hold reasons and inspection results are usually kept 5 to 7 years under national customs law and must be disclosable to the authority on request.
* Dangerous-goods declarations and the segregation decisions taken on them are safety records. Keep the dangerous-goods manifest, the IMDG class, UN number and packing group, and the slot history for every DG box, for the retention period your flag state and port authority require (commonly 3 years or more).
* Reefer temperature traces are the evidence in a cargo-damage claim. Keep the full set-point and monitoring history for the life of the claim window, typically one year after delivery under the Hague-Visby rules plus local extensions.
* Gate appointments and crane driver productivity are employee data when they are attributable to a named driver. Aggregate before reporting and keep raw traces for 30 to 90 days.
* `synthetic_scenario` exists only in the synthetic dataset, as ground truth for the tests. The service never reads it, and any `synthetic_*` field in a POST body is rejected by the strict request models.

## 8. Production hardening

* Drive the yard state from the TOS event stream (crane and gantry position updates, OCR gate reads, RFID or GPS on the tractors) rather than a snapshot, and reconcile continuously against a physical inventory scan so a planning decision is never taken on a stale stack.
* Replace the greedy slot search with a proper relocation solver (a branch-and-bound or MIP over the next planning horizon, warm-started from the greedy answer) and re-solve on every change to the departure order; keep the greedy pass as the fallback when the solver times out.
* Take the departure order from the stowage planner and the rail and gate appointment systems instead of a single planned timestamp, and carry its uncertainty: a box whose vessel may slip 12 hours should not be buried under boxes that cannot slip.
* Enforce the hard rules at the equipment, not only in the planner: feed the segregation, weight-sequence and reefer-plug checks to the gantry control system so a driver cannot land a box in a slot the plan would refuse, and log every override with the operator who made it.
* Make `COMMIT` an outbox write in the same transaction as the plan record, then publish to the TOS and the driver terminals; make the whole endpoint replay-safe on the idempotency key, and reconcile committed assignments against actual landings to measure plan adherence.
