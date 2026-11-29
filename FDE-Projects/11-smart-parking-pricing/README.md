# Smart Parking Availability & Dynamic Pricing

A FastAPI + Pydantic v2 microservice behind a city parking app. It combines live bay sensors, reservations and historic demand curves to show which bays are free for a given arrival window and what each will cost. It also books garage and lot bays without double-booking.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `parking_inventory.json`: 14 downtown facilities (garages, surface lots, on-street zones) with 500 sensor-equipped bays. |
| `app.py` | The FastAPI service. |
| `requirements.txt` | Locked dependency manifest, including `tzdata` for facility-local hours. |

---

## 1. Architecture

```
Bay sensors (magnetometer / ultrasonic / camera) ─► LoRaWAN/NB-IoT ─► sensor gateway ─► occupancy updates
Driver app ─► GET /api/v1/parking/spots ─► compatibility ─► availability ─► 15-min slice pricing ─► ranked offers
           ─► POST /api/v1/parking/reserve ─► lock ─► re-check ─► reserve ─► price lock ─► gate PIN + signed QR
```

### Availability rules

| Check | Result |
|---|---|
| Bay is `OUT_OF_SERVICE` | Unavailable |
| Stay longer than the facility's `max_stay_minutes` (on-street meters) | Unavailable |
| Overlaps an existing reservation | `RESERVED` |
| Currently occupied and arrival is less than 90 minutes away | `CURRENTLY_OCCUPIED` |
| Currently occupied and arrival is 90 minutes or more away | Available as `EXPECTED_TURNOVER`. Confidence grows with lead time and how long the car has been parked. |
| Sensor heartbeat older than 20 minutes | Availability is still shown, but confidence drops to 0.6 (`SENSOR_STALE`) |

### Vehicle compatibility

* The vehicle's height must fit under the garage clearance, and its length must fit the bay (vans need `OVERSIZE` bays).
* `MOTORCYCLE` bays are for motorcycles only.
* `ACCESSIBLE` bays need a disability permit.
* `EV_CHARGER` bays are only for EVs that will actually charge (no "ICE-ing" a charger), and drivers who need charging are only offered charger bays.
* On-street bays are shown in search results but can't be reserved; they are first come, first served.

### Performance-based pricing

Each stay is split into 15-minute slices, and each slice is priced on its own:

```
predicted = demand_curve[local hour]                        (weekday or weekend curve)
            blended 50/50 with live facility occupancy for the current hour
multiplier = 1.25 + 2·(p − 0.85)          if p ≥ 0.85   (surge)
           = 1 + 0.15·(p − 0.60)/0.25     if 0.60 ≤ p < 0.85  (target band)
           = 1 − (0.60 − p)               if p < 0.60   (discount)
           clamped to [0.70, 1.60]
slice price = base_rate × multiplier × minutes/60, clamped to the facility rate band × [0.70, 1.60]
```

On-street slices outside enforcement hours (07:00–22:00 local) cost $0. The quote itemises the parking amount, EV energy (`min(vehicle kW, charger kW) × hours × 0.85 efficiency × $/kWh`), event surcharge (when the stay overlaps an event window), parking tax (8.25%) and the effective hourly rate. Every amount is `Decimal`, serialised as a string.

### Reservation guarantees

* One store-wide lock serialises booking. The bay is re-checked inside the lock, so two users can never get the same bay for overlapping times.
* A licence plate can't hold overlapping reservations (`PLATE_ALREADY_BOOKED`). Only a salted SHA-256 hash of the plate is stored.
* Auto-assign (`facility_id` instead of `spot_id`) chooses a compatible, available bay, preferring the requested spot type and lower levels.
* Access is issued as a 6-digit gate PIN plus a QR payload signed with HMAC-SHA256, both valid from start − grace to end + grace. Cancellation is free until 30 minutes before the start.
* `reservation_request_id` makes the call idempotent.

---

## 2. Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset_generator.py          # optional; generated on first boot if missing
uvicorn app:app --port 8000          # Swagger UI at /docs
```

| Variable (prefix `PARKING_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-parking-key-change-me"]` | A JSON list. Replace it before deploying. |
| `SIGNING_SECRET` | demo value | QR signing key; **replace it** |
| `PARKING_TAX_PCT` | `8.25` | |
| `TARGET_OCCUPANCY_LOW` / `TARGET_OCCUPANCY_HIGH` | `0.60` / `0.85` | |
| `MULTIPLIER_FLOOR` / `MULTIPLIER_CAP` | `0.70` / `1.60` | |
| `SENSOR_STALE_MINUTES` / `SENSOR_LOW_BATTERY_PCT` | `20` / `10` | |
| `OCCUPIED_TURNOVER_MINUTES` | `90` | |
| `FREE_CANCELLATION_MINUTES` | `30` | |
| `MAX_BOOKING_HORIZON_DAYS` | `30` | |

### Examples

```bash
KEY="X-API-Key: dev-parking-key-change-me"
# EV charging within 1.5 km of the Capitol for 3 hours starting in 2 hours, cheapest first
curl -s -H "$KEY" "http://localhost:8000/api/v1/parking/spots?lat=30.2747&lon=-97.7404&radius_km=1.5&duration_minutes=180&needs_ev_charging=true&min_ev_kw=11&sort_by=price"

curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/parking/reserve -d '{
  "reservation_request_id": "7a3d2c1b-5e4f-4a6b-9c8d-0e1f2a3b4c5d",
  "facility_id": "FAC-001",
  "preferred_spot_type": "STANDARD",
  "start": "2026-10-12T14:00:00-05:00",
  "end": "2026-10-12T17:00:00-05:00",
  "plate": "ABC-1234",
  "vehicle": {"vehicle_type": "SUV", "height_m": 1.8},
  "payment_token": "tok_visa4242abcd"
}'
```

---

## 3. Data lifecycle and privacy

* **Licence plates** are stored only as salted hashes, and only for the life of the reservation plus your enforcement retention period (typically 90 days). Do not join them to identity data without a legal basis (GDPR, CCPA, and state ALPR laws).
* **Sensor occupancy history** is aggregated hourly into the demand curves, which are rebuilt every week. Raw sensor events are kept for 30 days.
* **Payment** is accepted only as tokenised references (for example `tok_4f9a2c7e`), which keeps the service out of PCI DSS scope.

---

## 4. Production hardening

* **Concurrency at scale.** Use PostgreSQL range types with an exclusion constraint, `EXCLUDE USING gist (spot_id WITH =, tstzrange(start, end) WITH &&)`, so the database itself prevents double-booking across replicas.
* **Live updates.** Push sensor state over MQTT to a Redis bitmap per facility, which makes availability reads constant-time.
* **Pricing governance.** Adjust rates on a schedule (SFpark changed rates at most monthly, in ±$0.25 steps). Publish the multipliers so pricing stays transparent and auditable. Event surcharges need operator approval.
* **Hardware health.** Raise maintenance tickets for stale or low-battery sensors automatically. Exclude bays with no heartbeat for more than 24 h from auto-assign.
