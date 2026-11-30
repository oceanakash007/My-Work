# Bus Arrival Prediction & Headway Control

A FastAPI + Pydantic v2 real-time control engine for frequent bus service. From one AVL snapshot it predicts every downstream stop arrival with a confidence interval, measures schedule adherence and headway regularity, detects bunching and gapping, prices the passenger cost of irregular headways as excess waiting time, and recommends the holding, expressing, short-turning and gap-bus actions a dispatcher can authorise without stranding riders.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `bus_network.json`: Lakeport Regional Transit (fictional) with 20 frequent routes, 40 directional patterns, 1,670 stops carrying per-band segment run-time history, 508 GTFS-like trips, 10 standby buses, and 500 in-service vehicle-trip records with their recent stop-arrival events. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Arrival prediction

Running time comes from the agency's own history for the stop-to-stop segment in the *local* time-of-day band (`NIGHT`, `EARLY`, `AM_PEAK`, `MIDDAY`, `PM_PEAK`, `EVENING`). Current conditions are folded in with a scalar Kalman filter on a running-time multiplier, which is an exponentially weighted blend of the bus's current delay and the historical norm with the weight set by how dispersed that segment's history actually is:

```
state            m = running time / historical band median, modelled as a random walk
predict          P <- P + Q                                  (Q = run_factor_process_variance)
measurement      z = observed segment run time / median_s[band]
measurement var  R = sigma^2,  sigma = (p85_s - median_s) / (Phi^-1(0.85) * median_s)
gain             K = P / (P + R)
update           m <- m + K (z - m),   P <- (1 - K) P
```

The last eight stop events give up to seven measurements, and the in-motion remainder of the current segment blends elapsed time since the last departure with the AVL position projected onto the segment geometry. Segment and dwell noise are independent draws, but the multiplier is one correlated error for the whole trip, so it scales with cumulative run time rather than its square root:

```
sigma_total(j) = sqrt( SUM seg_sigma_i^2 + SUM dwell_var_i + ( sqrt(P) * SUM run_i )^2 )
CI             = predicted arrival +/- Phi^-1(0.95) * sigma_total        (90 % two-sided)
```

## 2. Dwell time (TCQSM / TCRP Report 165)

```
boardings    p_b = beta * activity_index * min(headway_minutes, 30)
alightings   p_a = p_alight * activity_index * load
crowding     f_crowd = 1.25 when load / capacity >= 0.85           (standees slow boarding)
service      sequential: (p_b * t_b * f_crowd + p_a * t_a) / channels
             parallel:   max(p_b * t_b * f_crowd, p_a * t_a) / channels
dwell        t_d = t_oc + service  ( + lift allowance at a wheelchair-boarding stop )
variance     t_b^2 * p_b + t_a^2 * p_a   (Poisson boardings, binomial alightings) + (0.30 t_d)^2
```

Defaults sit inside the TCQSM 3rd edition ranges: `t_b = 3.0 s` per boarding through a single front-door channel, `t_a = 1.8 s` per alighting, `t_oc = 5.0 s` of door open/close dead time, 60 s for a lift or ramp cycle. Riders arrive uniformly, so boardings scale with the headway the bus has opened ahead of itself — the feedback that makes bunching self-reinforcing.

`beta` (boardings per activity-minute) and `p_alight` are **fitted at boot**, not hard-coded. With `y = t_d - t_oc`, `x1 = t_b * a * gap_minutes * f_crowd` and `x2 = t_a * a * load` the model is linear in both unknowns, so the 2x2 normal equations give the least-squares fit. The feed reports load only at the snapshot, so load at each earlier stop is recovered by inverting the recursion `L_j = L_(j-1) * (1 - p_alight * a_j) + b_j` backwards from the reported load; parameters and load trajectory are then iterated to a fixed point with 0.5 damping. On the shipped dataset, 1,514 dwell observations give `beta = 0.226`, `p_alight = 0.078`.

**Dwell over-run.** When the doors are still open, length-biased sampling applies: an AVL ping landing inside a dwell falls on average at its midpoint, so a dwell that has already outlasted the model (a lift cycle, a fare dispute, an incident) is expected to last about as long again. Those buses are flagged `EXTENDED_DWELL_AT_STOP`.

## 3. Headway, regularity and the cost of bunching

Buses on a pattern are ordered front to back by departure time at the furthest stop any two of them share. For each follower the reference stop is `max(leader's last stop, follower's next timepoint)`, and

```
forward headway    h_f = departure(follower, ref) - departure(leader, ref)
backward headway   h_b = the forward headway of the bus behind
headway ratio      h_f / scheduled_headway
BUNCHED            ratio < 0.25      GAPPED  ratio > 1.75      else NORMAL
headway CV         stdev(h) / mean(h)   per route direction
average wait       AWT = E[h^2] / (2 E[h])
excess wait        EWT = E[h^2] / (2 E[h]) - E[h] / 2 = (E[h] / 2) * CV^2
scheduled wait     SWT = scheduled_headway / 2
```

`EWT` is the extra seconds every boarding passenger pays for irregularity, and the identity `EWT = (E[h]/2) * CV^2` is why a coefficient of variation of 0.75 is expensive even when the mean headway is right. A zero headway is kept in the sample, because it is precisely the case EWT exists to price. Multiplying EWT by the pattern's modelled boardings per hour converts it into passenger-seconds per hour, the objective every control action is scored against.

**On-time performance** uses the agency definition: a timepoint arrival is on time from one minute early to five minutes late (`-60 s` to `+300 s`). Only timepoints count, as in FTA National Transit Database and agency scorecard reporting. **Load factor** is `passengers / seats`, graded with the TCQSM passenger-load level of service (A `<=0.50`, B `<=0.75`, C `<=1.00`, D `<=1.25`, E `<=1.50`, F above). **Severity** is `min(100, headway_penalty + 0.30 * deviation_penalty + 0.20 * load_penalty)`; a bus joins the intervention queue at 50, or whenever it is bunched or gapped.

## 4. Control actions and the constraints on them

Candidates are considered in order and the first feasible one wins.

| # | Action | Fires when | Rule |
|---|---|---|---|
| 1 | `INSERT_STANDBY` | gap `>= 2.5x` scheduled and a spare is within the deadhead limit | smallest deadhead; the gap bus halves the gap |
| 2 | `HOLD` | `BUNCHED` | `hold = (h_b - h_f) / 2`, the two-way-looking equal-headway rule; with no follower, `hold = scheduled - h_f` |
| 3 | `EXPRESS` | `GAPPED`, or more than 8 minutes late, and not running early | skip low-demand stops ahead |
| 4 | `SHORT_TURN` | projected layover below the required recovery time | turn back at a `turnback_allowed` stop |
| 5 | `HOLD` | more than one minute early at a timepoint | hold toward the scheduled departure, capped by the equal-headway bound on frequent service |
| 6 | `SPEED_DWELL_ADVICE` | deviation outside the on-time window, or holding is barred | spread the correction over dwell, up to 10 s per stop |

Every candidate is checked against the operating constraints, and a rule that rules an option out is named in `blocked_by`:

* **Operator recovery and break time.** `required = min_layover_seconds`, plus `operator_break_seconds` for any vehicle in `break_due_vehicle_ids`. The scheduled layover is the gap to the block's next trip where the block supplies one, otherwise the agency recovery allowance (`layover_recovery_fraction` of running time); the projected layover is that allowance less the delay the bus is predicted to carry into the terminal. A hold can never consume more than the slack above `required` (`LAYOVER_BELOW_MINIMUM`).
* **Passengers left behind.** A bus at or above `hold_max_load_factor` is never held (`LOAD_ABOVE_HOLD_LIMIT`): holding a full bus leaves riders on the kerb at every stop ahead. The fallback is dwell advice, which closes no door on anyone.
* **Wheelchair boarding.** A stop in `wheelchair_boarding_stop_ids` is never skipped (`ADA_WHEELCHAIR_BOARDING_AT_STOP`); 49 CFR 37.167 requires the vehicle to serve a passenger requesting the lift. Its predicted dwell also carries the lift allowance.
* **Never strand riders.** A stop may be skipped only when it is not a timepoint, not the terminal, carries no reported waiting rider (`passengers_waiting_stop_ids`), lift request or stop request (`alighting_request_stop_ids`), has activity at or below `express_max_activity_index`, is expected to produce under one alighting from the modelled load (`ALIGHTING_RIDERS_EXPECTED`), and is reached by the following bus inside `max_transfer_wait_seconds` (`STRANDING_RISK_NO_FOLLOWING_BUS`). At most 4 stops, 2 consecutive. A short turn needs the same transfer guarantee plus a load at or below `short_turn_max_load_factor` (`LOAD_ABOVE_SHORT_TURN_LIMIT`).
* **One spare, one gap.** Standby buses are reserved as the sweep plans, so two gaps never claim the same spare, and `commit` re-checks availability before writing (`409 STANDBY_UNAVAILABLE`).
* **Headway or clock.** A route with the GTFS `frequent` flag reports `control_policy = HEADWAY`; anything else is controlled to the clock. On headway-controlled service a clock hold may never open a gap behind, hence the equal-headway cap on rule 5.

Each action reports `pax_seconds_saved_per_hour`: the pattern's headway vector is edited by the action's effect, EWT is recomputed, and the difference is multiplied by boardings per hour. `HOLD`, `EXPRESS` and `INSERT_STANDBY` can never score below zero, because each moves the headway vector toward equality. Schedule-driven dwell advice can, and that negative number is the honest one: regularity and clock adherence are different objectives, and on frequent service regularity is the one riders feel.

**Two phase.** `mode=DRY_RUN` mutates nothing. `mode=COMMIT` applies every feasible action all-or-nothing under one `RLock`: holds extend the predicted dwell at the control point, skips drop those stops from the trajectory, short turns truncate it, and a dispatched spare is marked unavailable. The GET then shows `active_control` and the shifted predictions. `request_id` makes the call idempotent; a second commit for the same vehicle is `409 CONTROL_ALREADY_ACTIVE`, and the same `request_id` with a different body is `409 IDEMPOTENCY_KEY_REUSED`.

---

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `TRANSIT_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-transit-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` / `RATE_LIMIT_PER_MINUTE` | `true` / `1200` | Per API key |
| `RUN_FACTOR_INITIAL_VARIANCE` / `RUN_FACTOR_PROCESS_VARIANCE` | `0.04` / `0.01` | Kalman prior and random-walk `Q` on the running-time multiplier |
| `RUN_FACTOR_MIN` / `RUN_FACTOR_MAX` | `0.40` / `2.50` | Clamp on the multiplier |
| `PREDICTION_CONFIDENCE` / `PREDICTION_HORIZON_MINUTES` | `0.90` / `45` | Two-sided arrival interval, horizon cap |
| `DOOR_OPEN_CLOSE_SECONDS` / `BOARDING_SECONDS_PER_PASSENGER` / `ALIGHTING_SECONDS_PER_PASSENGER` | `5.0` / `3.0` / `1.8` | TCQSM `t_oc`, `t_b`, `t_a` |
| `DOOR_CHANNELS` / `DWELL_DOOR_MODEL` | `1` / `SEQUENTIAL` | `SEQUENTIAL` adds boarding and alighting time, `PARALLEL` takes the maximum |
| `CROWDING_LOAD_FACTOR` / `CROWDING_BOARDING_PENALTY` / `LIFT_DEPLOYMENT_SECONDS` | `0.85` / `1.25` / `60.0` | Standee penalty on boarding time, lift or ramp cycle allowance |
| `MAX_BOARDING_ACCUMULATION_MINUTES` | `30.0` | Cap on the headway that accumulates riders |
| `DEFAULT_BOARDINGS_PER_ACTIVITY_MINUTE` / `DEFAULT_ALIGHTING_FRACTION` | `0.25` / `0.05` | Fallbacks when the dwell fit cannot run |
| `MIN_CALIBRATION_SAMPLES` / `CALIBRATION_ITERATIONS` | `60` / `5` | Dwell-fit sample floor and fixed-point iterations |
| `DWELL_RELATIVE_SIGMA` / `MAX_RESIDUAL_DWELL_SECONDS` | `0.30` / `600.0` | Dwell model uncertainty, cap on an over-running dwell's residual |
| `BUNCHING_HEADWAY_RATIO` / `GAPPING_HEADWAY_RATIO` | `0.25` / `1.75` | Bunching and gapping thresholds |
| `ON_TIME_EARLY_SECONDS` / `ON_TIME_LATE_SECONDS` | `60` / `300` | The `-1` to `+5` minute on-time window |
| `ENFORCE_TIMEPOINT_DEPARTURE_FLOOR` | `false` | Predict that operators hold to schedule at timepoints |
| `MAX_HOLD_SECONDS` | `180` | Longest hold a dispatcher may authorise |
| `MIN_LAYOVER_SECONDS` / `LAYOVER_RECOVERY_FRACTION` / `OPERATOR_BREAK_SECONDS` | `180` / `0.12` / `600` | Contractual recovery time, the schedule allowance as a share of running time, extra recovery when a break is due |
| `HOLD_MAX_LOAD_FACTOR` / `SHORT_TURN_MAX_LOAD_FACTOR` | `1.00` / `0.45` | Loads above which a bus is never held, never short-turned |
| `EXPRESS_MAX_ACTIVITY_INDEX` / `EXPRESS_MAX_EXPECTED_ALIGHTINGS` | `1.00` / `1.00` | Boarding activity and expected alightings above which a stop may not be skipped |
| `EXPRESS_STOP_PENALTY_SECONDS` / `MAX_TRANSFER_WAIT_SECONDS` | `12.0` / `600` | Decelerate/accelerate time saved per skipped stop, transfer-wait guarantee |
| `MAX_SKIP_STOPS` / `MAX_CONSECUTIVE_SKIPS` / `EXPRESS_WINDOW_STOPS` | `4` / `2` / `10` | Skip-list limits |
| `STANDBY_GAP_RATIO` / `MAX_DEADHEAD_MINUTES` | `2.50` / `20.0` | Gap-bus trigger and deadhead limit |
| `LATE_RECOVERY_THRESHOLD_SECONDS` / `MAX_DWELL_ADJUST_SECONDS` | `480` / `10.0` | Lateness that justifies expressing, dwell advice cap per stop |
| `INTERVENTION_SEVERITY` / `MAX_CONTROL_VEHICLES` | `50.0` / `200` | Intervention-queue threshold, vehicles per control request (413 above it) |
| `DATASET_PATH` / `AUTO_GENERATE_DATASET` | `./bus_network.json` / `true` | Generate the dataset on boot if it is missing |

### Examples

```bash
KEY="X-API-Key: dev-transit-key-change-me"

# Bunched and gapped buses across the network, worst first, with the next four stops
curl -s -H "$KEY" "http://localhost:8000/api/v1/routes/arrivals?headway_status=BUNCHED&headway_status=GAPPED&sort_by=severity&max_stops=4&page_size=20"

# Recommend control for route 26 without committing, honouring three reported constraints
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/service/control -d '{
  "request_id": "7c1f9a52-3b84-4d6e-9f0a-1b2c3d4e5f60",
  "mode": "DRY_RUN",
  "route_id": "R26",
  "direction_id": 1,
  "max_hold_seconds": 150,
  "wheelchair_boarding_stop_ids": ["S26-1-11"],
  "passengers_waiting_stop_ids": ["S26-1-14"],
  "alighting_request_stop_ids": ["S26-1-16"],
  "break_due_vehicle_ids": ["BUS-1187"],
  "max_actions": 25
}'

# Commit the equalising hold on two named buses
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/service/control -d '{
  "request_id": "0a9b8c7d-6e5f-4a3b-8c9d-0e1f2a3b4c5d",
  "mode": "COMMIT",
  "vehicle_ids": ["BUS-1290", "BUS-1488"],
  "allowed_actions": ["HOLD", "SPEED_DWELL_ADVICE"]
}'
```

Query parameters for `GET /api/v1/routes/arrivals`:

* filters: `route_id` (repeatable), `direction_id`, `vehicle_id`, `trip_id`, `headway_status` (repeatable), `schedule_status` (repeatable), `recommended_action` (repeatable), `needs_intervention`, `min_load_factor`, `min_severity`;
* prediction window: `horizon_minutes` (default 30), `max_stops` (default 6; 0 suppresses predictions);
* `sort_by`: `severity` (the default), `schedule_deviation`, `headway_ratio`, `load_factor`, `excess_wait` or `vehicle_id`;
* paging: `page`, `page_size` (up to 200).

Each row carries the headway block, `control_policy`, `dwell_overrun_seconds`, the scheduled, projected and required layover, `active_control` once an action is committed, and the per-stop predictions. The summary carries on-time performance and its definition, counts by headway status, schedule status and recommended action, fleet mean headway, CV, average wait and excess wait, mean prediction sigma, the worst route directions by excess wait, the worst segments by run-time excess, the intervention queue, and the live dwell calibration.

Error codes: `401 API_KEY_MISSING` / `API_KEY_INVALID`, `404 ROUTE_NOT_FOUND` / `VEHICLE_NOT_FOUND` / `NO_VEHICLES_IN_SCOPE`, `409 IDEMPOTENCY_KEY_REUSED` / `CONTROL_ALREADY_ACTIVE` / `STANDBY_UNAVAILABLE` / `NO_FEASIBLE_ACTION`, `413 TOO_MANY_VEHICLES`, `422 VALIDATION_ERROR` / `UNKNOWN_STOP_ID`, `429 RATE_LIMITED`.

---

## 6. Measured quality

Against the generator's held-out ground truth on the shipped dataset (seed 312026, 500 vehicle-trips):

| Measure | Result |
|---|---|
| Bunching detection vs `synthetic_headway_status` | recall 75.5 % (37/49), precision 59.7 % |
| Gapping detection | recall 85.3 % (58/68), precision 79.5 % |
| False positives on truly `NORMAL` buses | 10.8 % (37/343); `NO_LEADER` identified 39/40 |
| Forward-headway error vs `synthetic_headway_s` | median 25 s, p90 93 s |
| Arrival error vs `synthetic_actual_arrivals` | MAE 16 s at 0-5 min, 40 s at 5-10 min, 61 s at 10-15 min, 89 s over the whole 45-minute horizon |
| 90 % arrival interval coverage | 96.7 % (conservative) |
| Dwell over-run flag, buses with doors open | 2 of 50, both seeded `LEADER_DELAY_INCIDENT` buses |
| Bunching rate behind a seeded incident leader | 20.9 % against 12.7 % behind a clean leader (ground truth 16.3 % against 9.8 %) |
| Buses behind a cancelled trip classified `GAPPED` | 4 of 7 |

Bunching precision is the weak number, structurally: the threshold sits at `0.25x` a 2-to-6 minute scheduled headway, so the boundary is 30 to 90 seconds wide while the headway is a difference of two predictions each carrying tens of seconds of error. Near-boundary buses will keep flipping, so act on `severity_score` and `forward_headway_seconds` rather than the label alone. Beyond 25 minutes the predictor runs about 45 s early on average, because the fitted boarding rate is conservative and modelled load decays; treat the far end of the horizon as indicative.

---

## 7. Data lifecycle

* AVL pings and stop events are vehicle-level, not rider-level, but a position plus a timestamp identifies an operator's whereabouts. Keep raw AVL 30 to 90 days for incident review, then retain only the aggregated segment run-time and dwell distributions the predictor needs.
* Automatic passenger counter loads are aggregate boardings and alightings per stop. Suppress cells below a threshold before publishing, so a single rider at a quiet stop is not inferable.
* Control actions are an operational record with an actor, a request id and a timestamp. Keep them for the service-quality reporting period and any collective-bargaining grievance window, typically two years, because a hold or a short turn affects an operator's recovery time and pay.
* `synthetic_actual_arrivals`, `synthetic_headway_s`, `synthetic_headway_status` and `synthetic_incident` exist only in the synthetic dataset so detection quality can be measured. The engine never reads them, and because every request model forbids unknown fields they cannot be submitted either.

## 8. Production hardening

* Replace the single running-time multiplier with a per-segment state-space model over signal-priority state, incident feeds, weather and school calendars, and publish intervals to riders only once coverage is calibrated rather than nominal.
* Feed real automatic passenger counter data into the dwell fit instead of reconstructing load from one reported value, and refit `beta` and `p_alight` per route, stop and band on a rolling window rather than per boot.
* Close the loop: log every recommended and every executed action with the operator's acknowledgement, and evaluate policy on realised excess waiting time. Hold rules that look optimal offline routinely lose to doing nothing once operator compliance is measured.
* Move state out of process: consume GTFS-realtime `VehiclePosition` and `TripUpdate` into a streaming store, keep headway and control state in Redis behind one control leader per route, and scale per route group.
* Guard the rules with operations: cap hold seconds per operator per piece, require two-person authorisation for a short turn, enforce a cool-down so the same bus is not held twice running, and publish the skip list to stop displays and the rider app at the moment of commit so nobody waits for a bus that is not coming.
