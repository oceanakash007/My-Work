# Factory OEE & Changeover Sequencing

A FastAPI + Pydantic v2 service for a multi-line packaged-goods plant. It reads 14 days of
shift-level machine events and reports **Overall Equipment Effectiveness** and the six big losses
per line and shift; it then sequences the order book against a **sequence-dependent changeover
matrix**, respecting allergen, colour, tooling, operator and material rules.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `production_orders.json`: a fictional plant (3 work centres, 6 lines, 24 products, 24 dies, 36 operators, 11 material grades), a full from-product/to-product changeover matrix, 14 days of shift events, 252 shift plans and the 500 production orders that form the record set. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. OEE and the six big losses

The arithmetic follows JIPM/Nakajima, on minutes rather than on percentages of percentages.

| Quantity | Definition |
|---|---|
| Planned production time (PPT) | Calendar time less planned downtime |
| Availability | Run time ÷ PPT |
| Performance | Net operating time ÷ run time |
| Quality | Good count ÷ total count |
| OEE | Availability × Performance × Quality |
| Utilisation | PPT ÷ calendar time |
| TEEP | Valuable operating time ÷ **all** calendar time |

Net operating time is `Σ ICT(line, product) × count` over the events, so a mixed-product shift is
measured against each product's own ideal cycle time on that line rather than against a single
nominal rate. Valuable operating time counts the good units only.

TEEP is the honest number: an unstaffed night shift still burns 480 minutes of calendar time, so
it drags TEEP down while leaving OEE untouched. Those shifts appear with
`planned_production_time_minutes = 0`, `oee = null` and `diagnosis = NO_PRODUCTION`, and are hidden
unless `include_unscheduled=true`.

The six losses, in minutes, are disjoint by construction and tile the whole gap:

| Group | Losses | Closes the gap |
|---|---|---|
| Availability | `BREAKDOWNS`, `SETUP_AND_ADJUSTMENT` | PPT − run time |
| Performance | `IDLING_AND_MINOR_STOPS`, `REDUCED_SPEED` | run time − net operating time |
| Quality | `PROCESS_DEFECTS`, `STARTUP_REJECTS` | net operating time − valuable operating time |

so the six together equal `PPT − valuable operating time`.

## 2. Diagnosis: Pareto against the plant's own baseline

A raw "biggest bucket wins" reading calls almost every shift changeover-bound, because changeovers
are the largest bucket in most food plants. Instead each loss share is compared with the plant's
own baseline — the 70th percentile of that category's share across every operated shift — and the
category with the largest **excess** names the shift:

```
excess(category) = loss(category) / PPT - baseline(category)
dominant         = argmax excess
diagnosis        = BALANCED                     if max excess < 0.06
                   STARVED                      if dominant is BREAKDOWNS and material starvation
                                                is at least half of the breakdown minutes
                   BREAKDOWN_BOUND | SETUP_BOUND | MICRO_STOP_BOUND |
                   SPEED_BOUND | QUALITY_BOUND | STARTUP_BOUND   otherwise
```

**Recovery of the seeded shift scenarios** (`synthetic_scenario`, ground truth the service never
reads): micro stops 100 %, speed loss 91 %, bottleneck starvation 92 %, changeover-heavy 87 %,
quality spiral 71 %. Of the clean shifts, 76 % come back `BALANCED`; the baseline ranking differs
from the raw ranking on 43 shifts, which is the whole point of the comparison.

Rows also carry `oee_band` (`WORLD_CLASS` ≥ 0.85, `TYPICAL` ≥ 0.60, `LOW` ≥ 0.40, else
`UNACCEPTABLE`), `world_class_gap` against the plant's benchmarks, `top_stop_reason`,
`schedule_attainment` (good units ÷ planned units) and the **hidden factory**: nameplate units the
calendar could have produced, less the good units actually made.

## 3. Costing the losses: theory of constraints

Lines are loaded from the order book on each product's fastest eligible line; the highest
`required_minutes / available_minutes` ratio is the constraint. A lost minute anywhere costs the
plant its conversion cost, but only a lost minute **on the constraint** costs throughput, so the
constraint line is costed at `conversion_cost_per_minute + contribution_margin_per_minute` and
every other line at conversion cost alone. `summary.constraint_resource` reports the loading, the
margin rate and the throughput loss over the rows in scope.

## 4. Sequencing the order book

```
select     released orders due inside the horizon plus a grace period, minus anything already committed
assign     each order to its least-loaded eligible line
batch      one campaign per product, split so a campaign stays inside 30 % of the product's
           WIP stability window, topped up to the minimum campaign size
construct  nearest neighbour on the asymmetric changeover matrix
improve    or-opt moves of 1 to 3 campaigns plus bounded 2-opt reversals, under
           setup minutes + lateness_weight x lateness hours
place      walk the sequence through the line's operated shift windows, holding one die and one
           certified operator per window; setup minutes are consumed before run minutes
```

The matrix is deliberately asymmetric — 532 of its ordered pairs differ from their reverse. Light
to dark is a flush (`COLOUR_LIGHT_TO_DARK`); dark to light is a 35-minute-plus full clean
(`COLOUR_DARK_TO_LIGHT_FULL_CLEAN`); leaving an allergen behind forces a 90-minute validated
wash-down with a protein swab, which also clears the colour and so subsumes the full clean.

**Hard rules, enforced on the sequence that is actually placed** — not merely on the one the
construction proposed, because a campaign that cannot be placed drops out and changes who follows
whom:

* an allergen block is contiguous and is never reopened once the line has left it;
* every exit from an allergen books the validated wash-down, including the terminal one at the end
  of the line's horizon;
* colour darkness is non-decreasing except for at most `max_colour_resets_per_line` full cleans;
* a die is never on two lines at once and never inside its maintenance window — and because a die
  stays mounted across the unstaffed gap between two shifts, it is held for the whole block;
* every window worked has one operator, certified on that line at or above the product's required
  skill level, not on a rest day;
* nothing starts before its order release, its order material date or its grade's availability;
* a campaign never spans more than its product's WIP stability hours.

An order that cannot be placed is returned in `unplaced` with a binding constraint rather than
being dropped: `NO_ELIGIBLE_LINE`, `NO_COMPATIBLE_DIE`, `LINE_NOT_OPERATED`, `MATERIAL_SHORTAGE`,
`OPERATOR_SKILL_GAP`, `TOOLING_MAINTENANCE`, `TOOLING_CONTENTION`, `COLOUR_RESET_BUDGET`,
`ALLERGEN_SEQUENCE`, `WIP_STABILITY_LIMIT` or `LINE_CAPACITY`.

Each line reports `changeover_minutes_nearest_neighbour` against `changeover_minutes_sequenced`:
both measure the same proposed sequence, so their difference is the improvement the or-opt and
2-opt passes bought. `utilisation` is a different measurement — the setup and run minutes actually
booked, over the line's operated minutes in the horizon.

Every campaign carries a predicted block OEE from that line-and-product pair's own history
(`availability = run / (run + setup + expected breakdown)`, with the historical performance and
quality factors), and orders carry flags: `SETUP_INTENSIVE`, `ALLERGEN_WASHDOWN`,
`COLOUR_FULL_CLEAN`, `TOOLING_CONTENTION`, `MATERIAL_WAIT`, `RELEASE_WAIT`, `OPERATOR_SKILL_GAP`,
`LATE`, `SPEED_LOSS_RISK`, `QUALITY_RISK`, `MICRO_STOP_RISK`, `BOTTLENECK_IDLE`.

`mode=COMMIT` books the line, die and operator intervals and records the blocks; a later plan
excludes orders already booked, and a second commit that overlaps a booked line is refused with
409 `SCHEDULE_ALREADY_COMMITTED`. `request_id` makes the call idempotent: the same id replays the
stored response, and the same id with a different payload is refused with 409
`IDEMPOTENCY_KEY_REUSED`.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `OEE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-oee-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `LOSS_BASELINE_QUANTILE` | `0.70` | Quantile of each loss share that sets the plant baseline |
| `DIAGNOSIS_EXCESS_THRESHOLD` | `0.06` | Below this excess a shift is `BALANCED` |
| `BAND_WORLD_CLASS` / `BAND_TYPICAL` / `BAND_LOW` | `0.85` / `0.60` / `0.40` | OEE band edges |
| `STARVATION_SHARE_THRESHOLD` | `0.50` | Share of breakdown minutes that makes a shift `STARVED` |
| `SPEED_RISK_THRESHOLD` | `0.88` | Predicted performance below this flags `SPEED_LOSS_RISK` |
| `QUALITY_RISK_THRESHOLD` | `0.96` | Predicted quality below this flags `QUALITY_RISK` |
| `MICRO_STOP_SHARE_THRESHOLD` | `0.08` | Minor-stop share that flags `MICRO_STOP_RISK` |
| `SETUP_INTENSIVE_MINUTES` | `45` | Changeover minutes net of a wash-down that flag `SETUP_INTENSIVE` |
| `BOTTLENECK_IDLE_MINUTES` | `30` | Idle minutes on the constraint that flag `BOTTLENECK_IDLE` |
| `CAMPAIGN_STABILITY_FRACTION` | `0.30` | Share of the WIP stability window one campaign may fill |
| `DATASET_PATH` | `./production_orders.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-oee-key-change-me"

# The worst shifts on the constraint line, by lost minutes
curl -s -H "$KEY" "http://localhost:8000/api/v1/lines/oee?constraint_only=true&sort_by=lost_minutes"

# Where the changeover losses really are, by work centre
curl -s -H "$KEY" "http://localhost:8000/api/v1/lines/oee?group_by=WORK_CENTRE&loss_category=SETUP_AND_ADJUSTMENT"

# Sequence next week's order book
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/schedule/sequence -d '{
  "request_id": "7f1c2d3e-4a5b-4c6d-8e9f-0a1b2c3d4e5f",
  "mode": "PLAN",
  "horizon_days": 7,
  "due_grace_days": 3,
  "lateness_weight_minutes_per_hour": 18,
  "improvement_passes": 4
}'
```

Query parameters for `GET /api/v1/lines/oee`:

* `group_by`: `LINE_DATE_SHIFT` (default), `LINE_SHIFT`, `LINE`, `WORK_CENTRE` or `SHIFT` — every
  grouping repartitions the same minutes, so the plant totals do not move;
* filters: `line_id` and `work_centre_id` (repeatable), `shift`, `date_from`, `date_to`,
  `loss_category`, `diagnosis`, `oee_band` (all repeatable), `world_class`, `min_oee`, `max_oee`,
  `constraint_only`, `include_unscheduled`;
* `sort_by`: `lost_minutes` (default), `lost_cost`, `oee`, `availability`, `performance`,
  `quality`, `shift_date` or `line`, with `sort_dir`;
* paging: `page`, `page_size` (maximum 200).

Errors:

* 404 `LINE_NOT_FOUND`, `WORK_CENTRE_NOT_FOUND`, `NO_SHIFTS_IN_SCOPE`, `ORDER_NOT_FOUND`,
  `NO_ORDERS_IN_SCOPE`;
* 409 `SCHEDULE_ALREADY_COMMITTED`, `IDEMPOTENCY_KEY_REUSED`;
* 413 `TOO_MANY_ORDERS`;
* 422 `INVALID_DATE_RANGE`, `INVALID_OEE_RANGE`, `VALIDATION_ERROR`;
* 429 `RATE_LIMITED`; 401 `API_KEY_MISSING` / `API_KEY_INVALID`.

---

## 6. Data lifecycle

* Machine events are operational data, but shift plans name the crew, so the joined view is
  employee data. Keep rostered names only as long as the payroll and works-council rules require,
  and aggregate the OEE history beyond that.
* Allergen wash-down records are food-safety evidence. Keep the validated wash-down and swab
  results for the shelf life of the product plus the margin your regulator requires (for example
  21 CFR 117 or the equivalent HACCP plan), not just for the scheduling horizon.
* `synthetic_scenario` and `synthetic_role` exist only in the synthetic dataset, for validation.
  The engine never reads them.

## 7. Production hardening

* Take events from the historian or MES (OPC UA, Sparkplug B or a PLC gateway) rather than a file,
  and reconcile counts against the line's counter at every shift handover.
* Replace the nearest-neighbour plus or-opt sequencer with a CP-SAT or MILP model over the same
  matrix once the plant is large enough: the hard rules here map directly onto no-overlap
  intervals, circuit constraints and cumulative resources.
* Drive the ideal cycle times from the engineering standard, version them, and alert when a line
  beats its own ICT — a performance above 1.0 means the standard, not the line, is wrong.
* Feed changeover actuals back into the matrix; measured changeovers drift from the standard as
  crews learn, and a stale matrix quietly misprices every sequence.
* Keep the allergen and colour rules in one validated place shared with the MES, so the schedule a
  planner releases cannot differ from the one the line is allowed to run.
