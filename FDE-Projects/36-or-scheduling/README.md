# Operating Room Scheduling & Turnover

A FastAPI + Pydantic v2 perioperative scheduling engine. It takes a surgical waiting list, a block schedule and the hospital's perioperative resources, and produces a room-by-room day or week schedule that respects every hard constraint a real OR board respects: room capability, block ownership, surgeon and anaesthesia availability, instrument-tray sterilisation turnaround, wound-class sequencing, post-anaesthesia care unit bays hour by hour, intensive-care beds, staffed hours, and a reserve held back for emergent cases.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

> A prototype on synthetic data. Scheduling decisions belong to the perioperative committee and the attending surgeons; this service proposes a board, it does not approve one.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `surgical_cases.json`: rooms with capabilities and staffed hours, the block schedule with release rules, turnover crews, procedures with historical duration samples, surgeons, anaesthesiologists and nursing teams with credentials and shifts, instrument trays with instances and sterilisation times, post-anaesthesia and intensive-care capacity, and 500 case requests. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Duration fitting

Case duration is modelled log-normally — the distribution the surgical-duration literature consistently fits (Strum et al., *Anesthesiology*, 1998 and 2000):

```
procedure         mu_proc, sigma_proc fitted from the procedure's historical samples on the log scale
surgeon           a log-mean offset and log standard deviation from that surgeon's own cases
blend             w = n / (n + k), k = 12 cases, so a surgeon with four logged cases is shrunk
                  almost entirely to the procedure mean
fitted            p50 = exp(mu), p90 = exp(mu + 1.2816 x sigma)
in-room time      setup + p50
```

The surgeon's own estimate is reported but never used for placement. The test suite checks that p90 never falls below p50, that the credibility weight stays in [0, 1], and that a surgeon with four or fewer logged cases is shrunk toward the procedure mean.

**Overrun probability.** The probability a room runs past its block end comes from the *sum* of the log-normal durations of every case placed in that room, approximated by a log-normal through moment matching (Fenton-Wilkinson), with setup, turnover and idle time as a deterministic shift.

## 2. Hard constraints

| Constraint | Rule |
|---|---|
| Room capability | Robot, C-arm, laminar flow, hybrid and bypass requirements must be met by the room |
| Block ownership | A case runs in its service line's block; an unused block is only available to others after the release window (48 hours by default) |
| People | No surgeon, anaesthesiologist or nursing team is ever in two rooms at once, and anaesthesia credentials must match the case's anaesthesia type |
| Turnover | Turnover minutes by case class plus a terminal-clean allowance for contaminated and infected wounds, booked against environmental-services crews with shift windows and one turnover per crew at a time |
| Instrument trays | Bookings name a specific instance (`TRY-02#1`); an instance cannot be in two theatres at once and is unavailable while it is sterilised, and no more instances are used than the hospital owns |
| Sequencing | Clean before clean-contaminated before contaminated before infected within a room-day (AORN guidance on case sequencing) |
| Recovery | Post-anaesthesia care unit occupancy never exceeds the bays open in that hour, including reduced-capacity dates |
| Critical care | A case needing an intensive-care bed is never scheduled on a date without one |
| Staffed hours | No case starts before the room is staffed; running past staffed hours is always reported as overtime and costed, and overtime never appears unless the request allowed it |
| Emergent reserve | Minutes held back per room-day so an emergent case has somewhere to go |

Every one of these is asserted across the whole committed schedule in the test suite, not merely implemented.

## 3. Placement and bumping

```
order      emergent, then urgent, then elective; within a priority, deadline risk, then wait time,
           then the longer and more variable cases first (they go early, where overrun hurts least)
search     each candidate room-day, stepping through open slots inside block and staffed hours
accept     the first placement that satisfies every hard constraint above
bump       with allow_bump, an emergent case may displace a strictly lower-priority elective case,
           and the displacement is recorded with both case ids, the slot and the reason
report     per case: room, start, predicted end at p50 and p90, probability past block, overtime,
           and for every case left out, the binding constraint with counts of what blocked it where
```

**Metrics.** Utilisation is reported against *staffed* hours, raw (in-room time) and adjusted (in-room plus turnover) — not wall-clock hours, which flatter a half-empty day. First-case on-time start is the headline sequencing metric.

`PLAN` changes nothing. `COMMIT` books the schedule under a lock, so a room, surgeon, team or tray can never be double-booked by two concurrent callers, and a case already scheduled is refused. `request_id` makes the call idempotent; reusing a key with a different payload returns 409.

---

## 4. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (the week is anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `ORSCHED_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-orsched-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `CREDIBILITY_CASES` | `12` | k in the surgeon-to-procedure blend |
| `P90_Z` | `1.2816` | z for the 90th percentile |
| `OVERRUN_ALERT_PROBABILITY` | `0.15` | Threshold for flagging block-overrun risk |
| `EMERGENT_RESERVE_MINUTES` | `90` | Held back per room-day |
| `MAX_OVERTIME_MINUTES` | `120` | Ceiling when overtime is allowed |
| `OVERTIME_COST_PER_MINUTE` | `14.50` | Used to cost a late-running room |
| `PROJECTION_HORIZON_DAYS` | `120` | Horizon for the projected feasible date |
| `MAX_SCHEDULE_DAYS` | `7` | Days per build request |
| `SLOT_SEARCH_STEPS` | `60` | Candidate start times examined per room-day |
| `MAX_BUMP_CANDIDATES` | `12` | |
| `DATASET_PATH` | `./surgical_cases.json` | |
| `AUTO_GENERATE_DATASET` | `true` | |

### Examples

```bash
KEY="X-API-Key: dev-orsched-key-change-me"

# Orthopaedic backlog at deadline risk, longest wait first
curl -s -H "$KEY" "http://localhost:8000/api/v1/cases/backlog?service_line=ORTHOPAEDICS&deadline_risk=true&sort_by=wait"

# Cases needing an intensive-care bed
curl -s -H "$KEY" "http://localhost:8000/api/v1/cases/backlog?requires_icu_bed=true"

# Build next week's board, allowing emergent bumps but no overtime
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/schedule/build -d '{
  "request_id": "a1b2c3d4-e5f6-4789-9abc-def012345678",
  "mode": "PLAN",
  "date_from": "2026-10-19",
  "date_to": "2026-10-23",
  "allow_bump": true,
  "allow_overtime": false,
  "emergent_reserve_minutes": 90,
  "max_cases": 300
}'
```

Query parameters for `GET /api/v1/cases/backlog`: `service_line`, `surgeon_id`, `priority`, `room_capability`, `status`, `constraint`, `deadline_risk`, `requires_icu_bed`, `unconstrained_only`, `date_from`, `date_to`, `sort_by`, `page`, `page_size`.

The summary reports backlog by service line and priority, block utilisation against the release rule, cases at deadline risk, the bottleneck resource, and the distribution of blocking constraints.

Errors: 404 `CASE_NOT_FOUND`, `ROOM_NOT_FOUND`, `SURGEON_NOT_FOUND`, `SERVICE_LINE_NOT_FOUND` or `NO_ELIGIBLE_CASES`; 409 `CASE_ALREADY_SCHEDULED`, `RESOURCE_DOUBLE_BOOKED`, `TRAY_DOUBLE_BOOKED`, `TURNOVER_CREW_DOUBLE_BOOKED`, `PACU_OVER_CAPACITY`, `ICU_OVER_CAPACITY` or `IDEMPOTENCY_KEY_REUSED`; 422 `BAD_DATE_RANGE`, `NO_WORKING_DAYS` or `VALIDATION_ERROR`.

---

## 5. Data lifecycle

* The waiting list is clinical data: diagnosis, procedure, age, body mass index and ASA physical status are all patient information, so the schedule is protected health information and belongs under the same access controls as the medical record.
* Surgical records, including the operative schedule and the case log, are retained with the medical record — commonly 7 to 10 years for adults and until the age of majority plus the retention period for children, depending on the jurisdiction.
* Duration histories are also performance data about named surgeons. Use them for planning, publish them in aggregate, and keep individual comparisons inside the peer-review process where they belong.
* `synthetic_scenario` exists only in the synthetic dataset, for measuring that each seeded constraint is detected. The engine never reads it.

## 6. Production hardening

* Drive the board from the electronic health record and the anaesthesia information system, with case postings, pre-admission testing status and consent as scheduling preconditions.
* Refit durations nightly from the real in-room and procedure times (wheels-in to wheels-out), separating setup, procedure and emergence, and model the surgeon-by-procedure interaction rather than one offset per surgeon.
* Replace the greedy slot search with a mixed-integer or constraint-programming model (OR-Tools CP-SAT) once the board exceeds a handful of rooms: the objective is a blend of utilisation, overtime cost, deadline compliance and first-case on-time starts.
* Model downstream capacity properly — post-anaesthesia bays and intensive-care beds as a flow with length-of-stay distributions, plus ward beds, since a blocked ward is what actually cancels cases.
* Publish `case.scheduled` and `case.bumped` events so pre-admission testing, sterile processing and patient communication all follow the board automatically, and track cancellations by reason to feed the next round of policy changes.
