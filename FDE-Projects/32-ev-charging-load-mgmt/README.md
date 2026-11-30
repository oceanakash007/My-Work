# EV Charging Load Management

A FastAPI + Pydantic v2 smart-charging controller for a workplace car park and a fleet depot that share one utility service. It models each vehicle's charging curve and the energy needed to reach its target state of charge, respects the three nested hard limits that actually exist in a car park (connector, panel/feeder, utility service), fills the cheapest 15-minute slots first without raising the billing period's demand peak, meets every departure deadline it can and says plainly which ones it cannot, and emits OCPP 1.6 `SetChargingProfile` payloads.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `ev_charging_site.json`: one site (service rating, 5 distribution circuits, 96-slot base-load and solar profiles, TOU tariff, demand charge), 46 chargers, 190 vehicles and 500 charging sessions. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. Capacity limits and the vehicle model

```
service limit      min(transformer_kVA x PF,  sqrt(3) x V x breaker_A x 0.8 x PF / 1000) - safety margin
circuit limit      sqrt(3) x V x breaker_A x 0.8 / 1000   (per panel; EV budget = limit - base + solar)
connector limit    min(charger max_power_kW, charger max_current_A x V, vehicle on-board AC or DC limit)
```

The 0.8 factor is the NEC rule for continuous loads (NEC 210.20(A) and 215.3: a breaker carrying a continuous load must be rated at 125 % of it; EV charging is continuous by NEC 625.41). The panels are deliberately oversubscribed -- 1.4x to 2.5x their continuous capacity in nameplate charger ratings -- which NEC 625.42 permits precisely when an energy management system per NEC Article 750 holds the aggregate down. That EMS is this service, so the circuit limit is a constraint it must never break, not a guideline.

| Circuit | Feeder | Continuous limit | Nameplate on it |
|---|---|---|---|
| `PNL-W1`, `PNL-W2` | 250 A, 208 V, 3-phase | 72.1 kW each | 115.2 kW each (12 AC L2 bays) |
| `PNL-FA` | 400 A, 208 V, 3-phase | 115.3 kW | 192.0 kW (10 x 19.2 kW depot bays) |
| `PNL-FD` | 300 A, 480 V, 3-phase | 199.6 kW | 500.0 kW (4 x 50 kW + 2 x 150 kW DC) |
| `PNL-PB` | 250 A, 480 V, 3-phase | 166.3 kW | 346.1 kW (2 x 150 kW DC + 4 AC) |

```
acceptance(SOC)    taper(SOC) x max(vehicle_max_DC_kW, vehicle_max_AC_kW)   (piecewise-linear curve)
power drawn        min(connector limit, acceptance(SOC))
energy to target   (target_SOC - SOC) / 100 x battery_kWh / efficiency      (AC 0.90, DC 0.935)
SOC update         SOC += metered_kWh x efficiency / battery_kWh x 100
time needed        integrate at the connector limit in 3-minute sub-steps until the need is met
```

`energy_requested_kwh` and `target_soc_pct` are mutually exclusive: a session states one or the other. Energy is metered at the charger (the billable quantity), so the efficiency loss is charged to the site and only the DC-side share raises the SOC. The taper is why a 150 kW DC bay delivers nowhere near 150 kW to a car at 85 % SOC, and why reserving nameplate power per bay wastes most of a feeder. A charging slot is 15 minutes because that is the utility's demand interval; within a slot the engine integrates in 5 sub-steps so the taper is respected rather than averaged away.

## 2. Allocation: earliest-deadline-first by laxity, cheapest slots first

```
laxity            hours to departure - hours needed at the connector limit
effective laxity  laxity - priority bonus   (FLEET 2.0 h, EMPLOYEE 0.5 h, VISITOR 0 h)
order             ascending effective laxity, then FLEET > EMPLOYEE > VISITOR, then departure
```

Each session in turn is offered every slot between arrival and departure and takes the cheapest ones first: solar surplus (`solar - base - already-allocated EV`, priced at the export credit it displaces), then TOU energy price cheapest-period-first, with ties broken by the lowest net site load so the curve flattens. No slot is filled past the reference peak (`max(billing-period peak so far, highest net base load)`) in this phase, so the demand charge is never raised to win a cheap kWh. Anything the session still needs is then water-filled: a bisection finds the lowest common net-load level at which the remaining energy fits, and the peak reference rises only by that much. The result is an equal-marginal-load fill rather than a greedy one -- the classic valley-filling solution.

Every allocation is then re-simulated forward against the taper. A slot whose commanded limit the car will not actually use is cut back to what it will take, a slot it will not use at all is released, and the freed capacity goes straight back into the site, circuit and connector budgets for the sessions behind it. If the session is still short, the engine repeatedly raises the single cheapest slot that the car can still absorb more in -- bounded by the connector, the panel and the service -- re-simulating after each raise, for at most `MAX_TOPUP_ROUNDS` rounds. Because every slot is raised at most once, this terminates, and it converges on the cost-ordered allocation that delivers everything the hard limits allow. A fresh AC slot is budgeted at the J1772 6 A minimum pilot current or not opened at all: the EVSE cannot signal less, so commanding less would draw more than the plan reserved. Depot duty falls out of the laxity ordering plus the FLEET bonus: a van that must be at 95 % for a 05:30 pull-out has very little laxity by 03:00, so it outranks an employee car with 6 hours of dwell left and is served even when that means buying mid-peak energy. Chargers that have lost their OCPP heartbeat are booked at their full uncontrolled draw before anything else, reported per slot as `uncontrollable_ev_kw`, because a controller that cannot reach a charger cannot curtail it -- and that reservation is the one load that can carry the net past the limit on its own.

| Feasibility | Meaning |
|---|---|
| `FEASIBLE` | Scheduled energy meets the need before departure |
| `NO_NEED` | Already at target, or the request is satisfied |
| `VEHICLE_LIMITED` | Even at the connector limit the car cannot absorb the energy in the dwell time |
| `CIRCUIT_LIMITED` / `SITE_LIMITED` | The charger's panel, or the service itself, ran out of capacity in more slots than the other did |
| `CHARGER_UNAVAILABLE` | Faulted or silently dead charger; `suggested_charger_id` names a free, compatible one with circuit headroom |
| `BEYOND_HORIZON` | Departure is past the planning horizon, so the remainder is simply not planned yet |

`deadline_met` is true when the shortfall is at or below `AT_RISK_SHORTFALL_KWH`; `at_risk` additionally flags a charger problem or laxity below `LOW_LAXITY_HOURS`. Because two causes usually overlap, every shortfall is also split, not just labelled: `shortfall_vehicle_kwh` is `need` less the energy absorbable at the connector limit over the whole dwell, and `shortfall_curtailment_kwh` is that absorbable energy (capped at the need) less what was actually scheduled. The verdict names the larger term, and `risk_reasons` carries `ALSO_VEHICLE_LIMITED` or `ALSO_CURTAILED_BY_SHARED_CAPACITY` when the other is non-zero. A 45-minute stop on a 50 kW bay that wanted 111 kWh is all `vehicle`; a 150 kW bay on a saturated feeder is mostly `curtailment`. `DWELL_SHORTER_THAN_CONTROL_INTERVALS` marks the remaining case: enough clock time, too few whole 15-minute intervals to command.

## 3. Cost, demand charge and the counterfactual

```
grid kWh in slot   max(0, base - solar + EV) - max(0, base - solar)        (the rest is self-consumed solar)
energy cost        grid kWh x TOU price + self-consumed kWh x export credit forgone
demand increase    max(0, plan peak kW - max(billing-period peak, base-load peak))
```

Every plan is costed against an `UNCONTROLLED` counterfactual in which each vehicle charges at full power from the moment it plugs in. The comparison reports both strategies' peak kW and the slot it falls in, energy delivered, deadlines met and missed, energy cost, incremental demand charge, and the number of 15-minute slots in which the service limit or any circuit limit is exceeded. Uncontrolled charging typically breaches several circuit limits -- which in reality means a tripped feeder breaker, not an expensive bill. `site_load` carries one row per slot: the local clock and `tariff_period`, base load, solar, the commanded EV limit (`ev_limit_kw`) and the power the cars will actually draw under it (`ev_kw`), the uncurtailable share, and the resulting net load on both bases (`net_limit_kw`, `net_kw`) against `site_limit_kw`. `circuits` carries one row per panel: its feeder rating, continuous limit, nameplate on it, oversubscription ratio, planned peak and utilisation, and what uncontrolled charging would have done to it.

## 4. Charger health and OCPP 1.6 output

Health is detected from OCPP history, never from the dataset's `synthetic_*` labels: `FAULTED` (OCPP status `Faulted`), `NO_OUTPUT` (at least `ZERO_ENERGY_MIN_COUNT` of the last `ZERO_ENERGY_WINDOW` sessions delivered no energy although the model says the car needed charge), `OFFLINE` (no heartbeat within `HEARTBEAT_TIMEOUT_MINUTES`), `DERATED` (median delivered peak below `DERATE_RATIO_THRESHOLD` of modelled acceptance, which lowers `effective_max_kw` for scheduling). `FAULTED` and `NO_OUTPUT` chargers are not scheduled at all. Each scheduled session yields one `SetChargingProfile`: `TxProfile` with the live `transactionId` for a plugged-in car, `TxDefaultProfile` for a planned arrival, `chargingProfileKind: Absolute`, `chargingRateUnit` `A` for AC (with `numberPhases` and `minChargingRate` 6 A) and `W` for DC, and a compressed `chargingSchedulePeriod` list whose `startPeriod` offsets are seconds from `startSchedule`. Consecutive equal limits are merged.

## 5. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `EVCHG_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-evchg-key-change-me"]` | A JSON list. Replace it before deploying. |
| `REQUIRE_API_KEY` | `true` | |
| `RATE_LIMIT_PER_MINUTE` | `1200` | Per API key |
| `CORS_ORIGINS` | `["*"]` | Narrow this in production |
| `IDEMPOTENCY_CACHE_SIZE` | `50000` | Cached POST responses |
| `LOG_LEVEL` / `APP_VERSION` | `INFO` / `1.0.0` | Logging level; version reported by `/health` |
| `SAFETY_MARGIN_KW` | `10.0` | Held back from the computed service limit |
| `CONTINUOUS_LOAD_FACTOR` | `0.8` | NEC continuous-load factor, applied to the service and every circuit |
| `AC_CHARGE_EFFICIENCY` / `DC_CHARGE_EFFICIENCY` | `0.90` / `0.935` | Meter to battery, on-board charger and off-board rectifier |
| `PRIORITY_BONUS_FLEET_H` / `PRIORITY_BONUS_EMPLOYEE_H` | `2.0` / `0.5` | Laxity credit for depot vehicles and employee cars |
| `MIN_AC_CURRENT_A` | `6.0` | J1772 minimum pilot current; an AC slot is opened at this or not at all |
| `SOLAR_EXPORT_CREDIT_PER_KWH` | `0.04` | Opportunity cost of self-consuming solar |
| `HEARTBEAT_TIMEOUT_MINUTES` | `30` | Beyond this a charger is `OFFLINE` |
| `ZERO_ENERGY_KWH` / `ZERO_ENERGY_WINDOW` / `ZERO_ENERGY_MIN_COUNT` | `0.1` / `6` / `3` | A session under 0.1 kWh counts as dead; 3 such in the last 6 means `NO_OUTPUT` |
| `DERATE_RATIO_THRESHOLD` / `DERATE_MIN_SESSIONS` | `0.7` / `3` | Median power ratio, over at least 3 sessions, below which hardware is derated |
| `AT_RISK_SHORTFALL_KWH` / `LOW_LAXITY_HOURS` | `0.5` / `0.25` | Shortfall tolerance for `deadline_met`; laxity below which a session is at risk |
| `PROFILE_STACK_LEVEL` | `1` | `stackLevel` on emitted profiles |
| `MAX_HORIZON_HOURS` | `48` | Upper bound on `horizon_hours` |
| `MAX_TOPUP_ROUNDS` | `40` | Cheapest-slot top-up rounds per session after the first fill |
| `DATASET_PATH` / `AUTO_GENERATE_DATASET` | `./ev_charging_site.json` / `true` | Dataset location; generate it on boot when missing |

### Examples

```bash
KEY="X-API-Key: dev-evchg-key-change-me"

# Depot vans still at risk of missing their pull-out, tightest laxity first
curl -s -H "$KEY" "http://localhost:8000/api/v1/charging/sessions?priority=FLEET&at_risk=true&sort_by=laxity"
# Everything the shared limits curtailed on the oversubscribed depot DC feeder
curl -s -H "$KEY" "http://localhost:8000/api/v1/charging/sessions?circuit_id=PNL-FD&feasibility=CIRCUIT_LIMITED&feasibility=SITE_LIMITED"

# Preview the next 14 hours, pushing one van's departure back and raising its target to 100 %
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/charging/schedule -d '{
  "request_id": "6b1f0d44-5a7c-4c21-9f4e-2d8a1b3c5e70", "mode": "PREVIEW", "horizon_hours": 14,
  "include_site_load": false, "overrides": [{"session_id": "SES-000481", "target_soc_pct": 100,
  "expected_departure": "2026-10-13T14:00:00Z"}]
}'

# Commit a plan under a 300 kW demand-response cap and add a walk-in visitor
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/charging/schedule -d '{
  "request_id": "0c93a5e1-7b24-4f8d-8a16-5e9c41d2b7a3", "mode": "COMMIT", "site_limit_kw": 300.0,
  "new_sessions": [{"vehicle_id": "VEH-0140", "charger_id": "CHG-P03", "priority": "VISITOR",
  "arrival": "2026-10-12T17:00:00Z", "expected_departure": "2026-10-12T20:00:00Z",
  "soc_arrival_pct": 24.0, "energy_requested_kwh": 18.0}]
}'
```

`GET /api/v1/charging/sessions` filters on `status`, `priority` and `feasibility` (all repeatable), `charger_id`, `zone`, `circuit_id`, `vehicle_id`, `at_risk`, `arrival_from` and `arrival_to`; sorts by `arrival` (newest first, the default), `departure`, `laxity`, `shortfall`, `energy_needed` or `priority`; and pages with `page` and `page_size` (up to 200). The response `summary` carries counts by status and priority, the active-session totals (energy needed, scheduled, shortfall, deadlines met and missed, counts by feasibility), history quality (completed sessions, zero-energy sessions, and the mean absolute percentage error of the charging model against metered energy on healthy chargers), charger health, and the committed schedule's peak, cost, per-circuit utilisation and violation counts. Error codes: `API_KEY_MISSING` / `API_KEY_INVALID` (401), `RATE_LIMITED` (429), `SESSION_NOT_FOUND` / `VEHICLE_NOT_FOUND` / `CHARGER_NOT_FOUND` / `CIRCUIT_NOT_FOUND` (404), `CHARGER_FAULTED` / `CHARGER_OCCUPIED` / `SESSION_EXISTS` / `SESSION_NOT_ACTIVE` / `SESSION_PLUGGED_IN` / `IDEMPOTENCY_KEY_REUSED` (409), `CONNECTOR_INCOMPATIBLE` / `LIMIT_ABOVE_SERVICE_RATING` / `HORIZON_TOO_LONG` / `DEPARTURE_BEFORE_ARRIVAL` / `NAIVE_DATETIME` / `INVALID_RANGE` / `VALIDATION_ERROR` (422).

## 6. Data lifecycle

* A charging session tied to a driver, a licence plate, an RFID token or an employee badge is personal data under GDPR Article 4 and the CCPA. Keep the identified form only as long as billing and dispute handling need it (typically 13 months to cover a chargeback cycle), then drop the token and keep the session as a pseudonymised energy record for load forecasting. Workplace charging also reveals arrival and departure times, so in the EU it needs a works-council agreement before it is used for anything but charging.
* Metering accuracy is a legal-metrology matter, not a software choice. Billing-grade AC meters must be MID Annex V / EN 50470-3 Class B (or ANSI C12.1 in North America) and DC metering must meet the German Eichrecht regime where it applies; the service treats `energy_delivered_kwh` as the billable quantity and never recomputes it from its own model. Keep signed meter values and transaction records for the statutory period (7 years in most tax regimes) and never back-fill a metered value from the physics model -- the model is for planning, and its error against metered energy is reported in the GET summary so drift is visible.
* Utility tariff provenance matters as much as the numbers. Record the tariff schedule name, the rate-case docket or effective date, and who entered it, because a wrong TOU boundary or demand-charge rate silently mis-optimises every plan and the bill is the only place it shows up. The tariff, demand charge, solar forecast and taper curves in this dataset are explicitly illustrative, not any real utility's schedule.
* Emitted OCPP profiles are commands to physical equipment. Keep the dispatch log (schedule id, charger, profile id, actor, timestamp) with the operations audit trail so a tripped breaker or a missed pull-out can be traced to the plan that caused it. `synthetic_fault` and `synthetic_fault_affected` exist only in the synthetic dataset so tests can measure whether the health rules catch seeded faults; no request model accepts them and no decision path reads them.

## 7. Production hardening

* Close the loop. Drive the schedule from the live OCPP 1.6J/2.0.1 central system -- `MeterValues`, `StatusNotification` and `TransactionEvent` -- and re-plan every metering interval, rather than from a snapshot. Confirm each `SetChargingProfile` result and alarm when a charger reports `Rejected` or silently ignores the limit.
* Measure the site, do not model it. Put a revenue-grade meter on the service entrance and feed the actual demand interval back in, so the demand-charge target tracks the real running 15-minute average instead of a stored base-load profile. Hold a reserve against base-load forecast error.
* Replace the heuristic with a receding-horizon optimisation (MILP or convex QP) over the same constraints: energy cost, demand charge, deadline shortfall penalties by priority, and battery-degradation cost, re-solved each interval. The laxity ordering here is a good warm start and a sane fallback when the solver times out.
* Make the controller fail safe. If the planner, the tariff feed or the central system is unavailable, fall back to a static per-circuit equal share that provably fits every limit, and expire profiles with a short `validTo` so a dead controller cannot leave a stale high limit in place.
* Add the grid-service layer deliberately: OpenADR 2.0b or 3.0 for demand-response events (the `site_limit_kw` override is the hook), and V2G or V1G participation per IEEE 1547 and the local interconnection agreement, with a per-vehicle discharge floor and cycle budget so fleet batteries are not spent on arbitrage the depot needs for its morning pull-out.
