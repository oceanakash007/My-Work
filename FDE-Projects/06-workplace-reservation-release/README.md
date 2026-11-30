# Geofenced Workplace Reservation & Automatic Release Architecture

People book meeting rooms and then don't show up. This service stops those "ghost" bookings from blocking space. Every reservation for a room, focus pod, hot desk or piece of shared equipment has to be claimed in person: an NFC tap, a floor-level Wi-Fi fingerprint, or BLE iBeacon proximity. If nobody claims it within **5 minutes** of the start time, an automated cancellation loop releases it, marks the resource available, records reclaim analytics, and queues a calendar sync so free/busy in Outlook or Google matches reality.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `corporate_resource_bookings.json`: 4 buildings, 270 resources and 500 non-overlapping bookings. |
| `app.py` | FastAPI availability, check-in and auto-release service. |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. State-machine topology

### 1.1 Booking lifecycle

```
                     check-in window opens (start − 10 min)
   ┌───────────┐  ───────────────────────────────────────────────►  verified proof
   │ CONFIRMED │ ─────────────────────────────────────────────────────────────────► ┌────────────┐  end ≤ now  ┌───────────┐
   └───────────┘                                                                    │ CHECKED_IN │ ──────────► │ COMPLETED │
        │   │                                                                       └────────────┘             └───────────┘
        │   │  now > start + auto_release_minutes (default 5) with no verified check-in
        │   └──────────────────────────────────────────────────────────────────────► ┌───────────────┐
        │        (sweeper every 30 s | lazy on availability query | on late check-in) │ AUTO_RELEASED │
        │                                                                             └───────────────┘
        └── user/calendar cancel ──► CANCELLED
```

### 1.2 Resource state at any instant *t*

| State | Condition |
|---|---|
| `OUT_OF_SERVICE` | `in_service = false` |
| `OCCUPIED` | A `CHECKED_IN` booking spans *t* |
| `RESERVED_AWAITING_CHECKIN` | A `CONFIRMED` booking's check-in window covers *t* |
| `RESERVED` | A `CONFIRMED` booking spans *t* after its window (only seen in future what-if queries, because the present is swept) |
| `AVAILABLE` | Anything else. `free_until` is the next booking's window opening; `free_for_minutes` is derived from it. |

### 1.3 Automated cancellation loop

The loop is guaranteed to run through three independent triggers:

1. **Background sweeper.** An asyncio task runs every `WORKSPACE_SWEEP_INTERVAL_SECONDS` (30). It pops a **min-heap keyed on `expires_at`**, so each sweep costs O(k log n) for k expirations instead of scanning every booking.
2. **Lazy sweep.** Every availability query sweeps first, so callers never see stale reservations.
3. **Check-in attempt.** A late check-in triggers the release immediately and returns `410 BOOKING_AUTO_RELEASED` together with the release event.

Each release emits a `ReleaseEvent` containing `reclaimed_minutes`, `detection_lag_seconds`, `failed_attempts`, `trigger` and a `calendar_sync` command, and adds the command to the calendar outbox.

---

## 2. Geofence validation mechanics

| Method | Client sends | Server checks | Notes |
|---|---|---|---|
| `NFC` | `tag_uid` (separators and case are normalised) | Constant-time match with the resource's NTAG UID | Strongest presence proof. Tags are mounted at the door or desk. Use NTAG 424 DNA (SUN messages) in production to defeat UID cloning. |
| `WIFI_SSID_HASH` | `sha256(building_salt \| SSID)`, the BSSID hash, RSSI | SSID hash equals the building's; the BSSID hash is one of the resource floor's access points; RSSI ≥ the floor threshold (−72 dBm, or −67 for desks) | Proves floor-level presence. Raw SSIDs and MACs never leave the device in the clear. |
| `BLE_BEACON` | iBeacon UUID/major/minor, 1–30 RSSI samples, optional advertised TX power | Identity matches. Distance = `10^((TxPower − median(RSSI)) / (10·n))`, with n = 2.0 by default, must be ≤ the resource's `max_distance_m` (3 m pods/desks, 8 m rooms, 10 m boardrooms). | Taking the median of the samples rejects multipath spikes |

**Rules**

* **Server time decides the window.** The client timestamp is used only to report `client_clock_skew_seconds` (a warning is logged when skew exceeds `WORKSPACE_CLIENT_CLOCK_SKEW_SECONDS`). A device with a wrong clock cannot back-date a check-in.
* **Method substitution.** By default (`WORKSPACE_ALLOW_ALTERNATE_METHODS=true`), any method the resource supports is accepted and reported as `method_substituted=true`. Set the flag to `false` to require exactly the booked method.
* **Brute-force protection.** After `WORKSPACE_MAX_FAILED_ATTEMPTS` (5) failed proofs, the service returns `429 TOO_MANY_FAILED_ATTEMPTS`, and the booking auto-releases when the window closes.
* **Who can check in.** Only the organiser or a listed delegate (`403 NOT_BOOKING_OWNER` otherwise).
* **Capacity.** If `attendees_present` is above the posted capacity, the response carries a `capacity_warning` (fire-code compliance).

### Check-in response codes

| HTTP | Code | Meaning |
|---|---|---|
| 200 | `CHECKED_IN` / `ALREADY_CHECKED_IN` | Success (repeat calls are idempotent) |
| 403 | `GEOFENCE_VERIFICATION_FAILED` | Proof rejected; includes the reason, attempts remaining and seconds left in the window |
| 409 | `CHECKIN_WINDOW_NOT_OPEN` | Too early; includes `seconds_until_open` |
| 410 | `BOOKING_AUTO_RELEASED` | The window expired. The cancellation loop has run, and the release event is in `details`. |
| 409 | `BOOKING_NOT_ACTIVE`, `RESOURCE_OUT_OF_SERVICE` | |
| 429 | `TOO_MANY_FAILED_ATTEMPTS`, `RATE_LIMITED` | |

---

## 3. Office environment setup guide

### 3.1 Service installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python dataset_generator.py --count 500        # optional; generated on first boot when missing
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

| Variable (prefix `WORKSPACE_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-workspace-key-change-me"]` | A JSON list. Replace in production. |
| `BOOKINGS_PATH` | `./corporate_resource_bookings.json` | |
| `CHECKIN_OPENS_BEFORE_MINUTES` | `10` | |
| `DEFAULT_AUTO_RELEASE_MINUTES` | `5` | Each resource can override this with `auto_release_minutes` |
| `MAX_FAILED_ATTEMPTS` | `5` | |
| `ALLOW_ALTERNATE_METHODS` | `true` | |
| `BLE_PATH_LOSS_EXPONENT` | `2.0` | 2.0 for open plan, 2.5–3.5 for walled offices |
| `SWEEP_INTERVAL_SECONDS` | `30` | |
| `CLIENT_CLOCK_SKEW_SECONDS` | `60` | |

### 3.2 Physical commissioning per floor

1. **NFC.** Fix one NTAG tag per room door frame and per desk at 1.2 m height. Record each UID against its `resource_id`.
2. **BLE.** Mount iBeacons on the ceiling: one per room and one per four desks. Use the building UUID, `major` = floor, `minor` = resource. Calibrate the TX power at 1 m on site and store it in `tx_power_dbm_at_1m`.
3. **Wi-Fi.** Export the BSSIDs of the floor's access points from the wireless controller, hash them with the building salt (`sha256(salt|bssid|floor|index)`), and load them into `allowed_bssid_hashes`. Distribute the salt to the mobile app through MDM-managed config.
4. **Validate.** Walk-test each resource. A check-in should pass inside the room and fail in the corridor. Tune `max_distance_m` and `min_rssi_dbm` until it does.

### 3.3 Example calls

```bash
KEY="X-API-Key: dev-workspace-key-change-me"

# Free video-conference rooms for 6+ people with a whiteboard, free for the next hour, in NYC
curl -s -H "$KEY" "http://localhost:8000/api/v1/resources/availability?building_id=NYC-HY&resource_type=MEETING_ROOM&capabilities=VIDEO_CONF&capabilities=WHITEBOARD&min_capacity=6&state=AVAILABLE&free_for_minutes=60"

# BLE check-in
curl -s -H "$KEY" -H "Content-Type: application/json" -X POST http://localhost:8000/api/v1/resources/checkin -d '{
  "booking_id": "BKG-00251",
  "employee_marker": "EMP-D27F806C",
  "client_timestamp": "2026-10-03T17:41:00-07:00",
  "device_id": "iphone-15-abc",
  "proof": {"method": "BLE_BEACON", "uuid": "<building beacon uuid>", "major": 2, "minor": 17,
            "rssi_samples_dbm": [-61, -60, -63, -59, -62]},
  "attendees_present": 6
}'
```

---

## 4. Calendar system integration patterns

| Concern | Microsoft 365 (Graph) | Google Workspace |
|---|---|---|
| Ingest bookings | Subscribe to `/users/{room}/events` change notifications (webhooks) and renew subscriptions before expiry; delta query for reconciliation | `events.watch` push channels on each resource calendar; `syncToken` for incremental sync |
| Identity mapping | Room mailbox ↔ `resource_id`; the organiser's UPN is hashed to `employee_marker` | Resource calendar ID ↔ `resource_id`; the organiser's email is hashed |
| Release write-back | `calendar_sync.operation = REMOVE_RESOURCE_ATTENDEE`: PATCH the event's attendees to drop the room, sending `If-Match: <etag>` | `PATCH_ATTENDEE_DECLINED`: set the resource attendee's `responseStatus` to `declined` |
| Concurrency | ETag/`If-Match`. On `412 Precondition Failed`, re-read and re-apply. | `etag` on events; retry on `412` |
| Delivery | The outbox worker drains `calendar_outbox` with exponential backoff and a dead-letter queue after 8 attempts | Same |
| Notifications | Optional Teams or email message to the organiser: "Your room was released after 5 min with no check-in" | Chat or email |

Calendar sync is **asynchronous** and goes through an outbox, so a calendar API outage never blocks a release. The local state stays authoritative for physical availability.

---

## 5. Capacity and performance rules

* **Occupancy maths.** `occupancy_pct` per floor is OCCUPIED ÷ in-service resources. `utilisation_ratio` per booking is expected attendees ÷ capacity. Use it to suggest a smaller room when a large one is booked for two people.
* **Hot-path cost.** A check-in is O(1): a dictionary lookup plus a single verification. Availability is O(R + B_r) for R resources and their bookings (indexed per resource, sorted by start). Releases are O(log n) per expiry thanks to the heap.
* **Consistency.** All mutations happen under one re-entrant lock, so a check-in racing the sweeper resolves deterministically: whichever acquires the lock first wins, and the other sees the final state.
* **Scale-out.** Partition by `building_id`. Each building shard runs one sweeper (elected leader) and owns its bookings. Read replicas serve availability. At campus scale (100k+ resources) back the store with PostgreSQL, using an index on `(resource_id, start_utc)` and a partial index on `expires_at WHERE status='CONFIRMED'` for the sweeper.
* **SLOs.** p95 under 100 ms for check-in. Release detection lag stays below the sweep interval plus 1 s, and is visible as `detection_lag_seconds` in the analytics.
* **Analytics.** `/health` and every availability response include a rolling 24-hour snapshot: auto-released count, reclaimed minutes, check-ins, no-show rate and median check-in offset. Export `ReleaseEvent`s to the warehouse to plan real-estate right-sizing.

---

## 6. Privacy and security

* Employees are pseudonymous (`EMP-xxxxxxxx`), and organiser markers are masked in availability responses.
* Wi-Fi identifiers are salted hashes. BLE and NFC proofs contain no personal data.
* Location is checked **only at check-in time**; the service never tracks people continuously.
* API keys are compared in constant time and rate-limited per key. Every request model sets `extra="forbid"`. Use OIDC with device attestation in production.
