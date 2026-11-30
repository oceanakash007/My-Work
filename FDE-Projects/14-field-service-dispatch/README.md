# Field Service Technician Dispatch & SLA

A FastAPI + Pydantic v2 dispatch engine for field-service operations covering HVAC, elevators, POS terminals, fibre and standby generators. It ranks open tickets by SLA urgency, and for each ticket it finds the technician who can legally and practically do the job at the lowest total cost, without breaking shifts, certifications or the customer's access window.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `field_service_tickets.json`: 60 technicians, a parts catalog and 500 tickets around Greater Chicago. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. SLA model

| Priority | Platinum | Gold | Standard |
|---|---|---|---|
| P1 (entrapment, no power, total outage) | 2 h | 4 h | 4 h |
| P2 | 4 h | 8 h | 8 h |
| P3 | 24 h | 24 h | 48 h |
| P4 (planned maintenance, installs) | 48 h | 72 h | 72 h |

The resolution deadline is the response deadline plus the estimated duration plus 4 h.

The queue gives each ticket an SLA state:

* `BREACHED`: past the response deadline;
* `AT_RISK`: within 90 minutes of the deadline (45 minutes for P1), or the planned start falls after the deadline;
* `ON_TRACK`: anything else.

Tickets are ranked by `dispatch_urgency = priority weight + tier weight + time pressure`.

## 2. Assignment engine

```
for every technician:
  hard constraints
    skill levels ≥ required (1–3)        certifications present and unexpired (EPA 608, QEI, NFPA 70E, FOA)
    jobs today < max_jobs_per_day         on shift (or allow_overtime and tech overtime-eligible)
    parts: van stock, else warehouse pickup (+35 min), else PART_UNAVAILABLE
  timing
    free_at = max(now, end of last planned job | shift start); origin = last job site | last GPS fix
    travel = haversine × 1.35 circuity ÷ 38 km/h (+ parts pickup)
    eta = max(free_at + travel, access_window.start); finish = eta + duration
    finish ≤ access_window.end and finish ≤ shift end (+120 min overtime when allowed)
  cost (feasible only)
    travel minutes × hourly rate + overtime × 1.5 + SLA penalty (minutes late × tier rate, ×3 for P1)
    + 8 × active jobs (workload balance) + 5 × surplus skill levels (keep experts free) − 20 × (rating − 4)
rank by total cost, then ETA
```

* **RECOMMEND** mode returns the ranked candidates, each with a cost breakdown, plus `infeasibility_summary` explaining why other technicians were ruled out.
* **ASSIGN** mode inserts the job into the chosen technician's route under a lock, sets the ticket to `ASSIGNED`, and returns a customer ETA window of ±30 minutes. Moving an already-assigned job requires `reassign=true`, which frees the original technician's slot.
* A P1 with no feasible technician returns `NO_FEASIBLE_TECHNICIAN` with a subcontractor escalation. If the best option would still breach the SLA, the response says so and recommends notifying the customer.
* `dispatch_request_id` makes the call idempotent.

---

## 3. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot (shifts are anchored to "now")
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `FSM_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-fsm-key-change-me"]` | A JSON list. Replace it before deploying. |
| `AVG_SPEED_KMH` / `ROAD_CIRCUITY` | `38` / `1.35` | Urban travel model |
| `PARTS_PICKUP_MINUTES` | `35` | |
| `MAX_OVERTIME_MINUTES` | `120` | |
| `AT_RISK_BUFFER_MINUTES` | `90` | |
| `ETA_WINDOW_HALF_MINUTES` | `30` | |
| `MAX_CANDIDATES` | `5` | |

### Examples

```bash
KEY="X-API-Key: dev-fsm-key-change-me"
curl -s -H "$KEY" "http://localhost:8000/api/v1/tickets/queue?sla_state=AT_RISK&sla_state=BREACHED&unassigned_only=true"

curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/dispatch/assign -d '{
  "dispatch_request_id": "9e8d7c6b-5a4f-4e3d-8c2b-1a0f9e8d7c6b",
  "ticket_id": "TCK-000001",
  "mode": "ASSIGN",
  "allow_overtime": true
}'
```

---

## 4. Data lifecycle

* Tickets are kept for the contract term plus 3 years, as evidence for SLA credits and disputes. GPS breadcrumbs are kept for 30 days, then reduced to job-level arrival and departure times.
* Technician location is employee personal data. Collect it only during shifts, disclose it in the workforce privacy notice, and never expose exact positions to customers; customers see only the ETA window.
* Certification expiry dates feed a weekly compliance report, and anyone with a lapsed certificate is excluded from regulated work automatically.

## 5. Production hardening

* Replace straight-line travel estimates with a routing engine (OSRM, Valhalla or a commercial matrix API) with traffic, cached per H3 cell pair.
* For daily route optimisation across all technicians, run a vehicle-routing solver with time windows and skills (OR-Tools) overnight, and use this engine for real-time insertions during the day.
* Persist planned jobs in PostgreSQL with an exclusion constraint on `(tech_id, tstzrange(start, end))` so concurrent dispatchers cannot double-book a technician.
* Publish `ticket.assigned` and `ticket.sla_at_risk` events to drive customer SMS updates and supervisor alerts.
