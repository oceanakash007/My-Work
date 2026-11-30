# Physical Asset Tracking Core

A mobile-first custody service for expensive field equipment: survey instruments, cinema cameras, workstations, drones, and test and measurement gear. A worker scans an asset's QR or Data Matrix label with the company app. The service validates the label, the GPS fix and the worker's credentials, applies the custody state machine with geofence checks, enforces anomaly policy (unreturned assets, overdue returns, maintenance holds), and resolves conflicts from offline scans.

<p align="center"><img src="images/live-api-response.png" alt="Live API response from the running service" width="85%"/><br/><sub>A real response from this service, running on its generated sample data.</sub></p>

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `enterprise_asset_ledger.json`: 500 assets plus registries of workers, job sites and depots. |
| `app.py` | FastAPI search and custody service (Pydantic v2). |
| `requirements.txt` | Locked dependency manifest. |

---

## 1. QR/barcode scanning pipeline

```
┌────────────────────────── MOBILE APP (Android / iOS / rugged handheld) ──────────────────────────┐
│ Camera ─► ML Kit / VisionKit decoder ─► payload "urn:asset:<uuidv4>#<CRC16>"                     │
│   │            (QR, Data Matrix; Code128 for legacy labels with the bare UUID)                    │
│   ├─► local CRC-16/CCITT check (reject misreads before they hit the network)                     │
│   ├─► GNSS fix (lat, lon, accuracy_m) — wait for accuracy ≤ 25 m or 10 s timeout                 │
│   ├─► worker identity = sha256(salt | employee_no) from SSO session (never the raw ID)           │
│   └─► Outbox (SQLite): {event_id: UUIDv4, scanned_at, client_custody_version, offline_captured}  │
└───────────────────────────────────────────────┬──────────────────────────────────────────────────┘
                                                │ HTTPS + X-API-Key (mTLS/OIDC in prod)
┌───────────────────────────────────────────────▼──────────────────────────────────────────────────┐
│ POST /api/v1/assets/custody-log                                                                  │
│  1 Schema: label decode + CRC verify, null-island guard, action-specific required fields          │
│  2 Idempotency (event_id) ─► replay cached result                                                 │
│  3 Temporal guards: no future scans (>120 s), offline age ≤ 168 h                                 │
│  4 GPS guards: reject accuracy > 500 m, warn > 75 m, impossible-travel > 900 km/h                 │
│  5 Credential check: registered, active, certified for asset class, role                          │
│  6 Per-asset lock ─► offline conflict resolution ─► state machine ─► anomaly policy               │
│  7 Commit: custody version++, location, last scan, spatial index, custodian index, history        │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Asset custody transaction rules

### 2.1 State machine

```
                CHECK_OUT (outside site geofence)
   ┌─────────┐ ────────────────────────────────► ┌────────────┐  AUDIT_SCAN inside site  ┌─────────┐
   │ STORAGE │                                   │ IN_TRANSIT │ ───────────────────────► │ IN_USE  │
   └─────────┘ ◄─────────── CHECK_IN ─────────── └────────────┘ ◄── TRANSFER outside ─── └─────────┘
        ▲      (inside depot geofence)                 ▲                                    │
        │                                              └──────── TRANSFER (custody moves) ──┤
        └────────────────────────── CHECK_IN (inside depot geofence) ───────────────────────┘
        CHECK_OUT inside the destination site geofence goes straight to IN_USE.
```

### 2.2 Rules by action

| Action | Preconditions | Effect |
|---|---|---|
| `CHECK_OUT` | Asset is in `STORAGE`. The destination site exists and is active. The worker is certified for the class, holds no overdue assets, and is under `max_concurrent_assets`. The asset is not on maintenance hold. | Custodian set; `expected_return_at` defaults to now + 14 days (maximum 180); status `IN_USE` if inside the site geofence, otherwise `IN_TRANSIT`; version + 1 |
| `CHECK_IN` | Asset is not in `STORAGE`. The scanner is the custodian, a `STOREKEEPER` or a `SUPERVISOR`. The scan is inside a depot geofence (strict by default). | Custodian cleared; status `STORAGE`; version + 1; a late return is flagged |
| `TRANSFER` | Asset is checked out. The scanner is the custodian or a `SUPERVISOR`. The receiver is active and certified, with no overdue assets. | Custodian replaced; status from the site geofence; version + 1 |
| `AUDIT_SCAN` | Any active worker | Location and last scan updated. An `IN_TRANSIT` asset scanned inside its site becomes `IN_USE`. Location mismatches are flagged. |

### 2.3 Unreturned-asset and anomaly enforcement

| Code | Trigger | Handling |
|---|---|---|
| `UNRETURNED_ASSET` (409) | Checkout of an asset still held by someone else | Rejected. The response names the current custodian hash and the expected return time. |
| `WORKER_HAS_OVERDUE_ASSETS` (409) | The worker, or the transfer receiver, holds overdue assets | Rejected, with the overdue tracking IDs |
| `MAINTENANCE_HOLD` (409) | Calibration lapsed, or condition is NEEDS_SERVICE or DAMAGED | Rejected, unless a `SUPERVISOR` supplies `maintenance_override_reason` (then flagged `MAINTENANCE_OVERRIDE_USED`) |
| `CUSTODY_LIMIT_REACHED` (409) | The worker already holds `max_concurrent_assets` | Rejected |
| `OUTSIDE_DEPOT_GEOFENCE` (422) | Check-in away from every depot | Rejected when `ASSET_STRICT_CHECKIN_GEOFENCE=true`; otherwise flagged |
| `UNAUTHORIZED_REMOVAL` | A `STORAGE` asset audited outside every depot | Flagged **CRITICAL** and logged |
| `LOCATION_MISMATCH` | An `IN_USE` asset audited outside its job site | WARNING |
| `GPS_IMPOSSIBLE_TRAVEL` | Implied speed above 900 km/h over more than 5 km | WARNING (spoofed GPS or a cloned label) |
| `OVERDUE_RETURN`, `STALE_IN_TRANSIT` | Past `expected_return_at`; in transit with no scans for over 72 h | Surfaced as search `flags` and on audit scans |

Geofence tests allow `min(gps_accuracy, 100 m)` of tolerance (`ASSET_GEOFENCE_ACCURACY_ALLOWANCE`), so a 10 m fix at a fence line isn't penalised.

---

## 3. Mobile-to-cloud sync patterns

* **Offline-first outbox.** Every scan is written to on-device SQLite before any network call. A background worker drains the outbox in `scanned_at` order with exponential backoff (1 s, 2 s, 4 s and so on, capped at 5 min).
* **Idempotency.** `event_id` is generated on the device. Retries return the cached result (`idempotent_replay=true`) and never apply twice.
* **Optimistic concurrency.** The client sends the `client_custody_version` it last saw. A mismatch is flagged as `CUSTODY_VERSION_DRIFT`. It is not rejected, because a physical scan is ground truth (see section 5).
* **Delta pull.** After draining the outbox, the client refreshes its local cache with `GET /assets/search?custodian_worker_hash=<me>` and `?job_site_id=<site>`.
* **Bandwidth.** Search responses are paginated (at most 200 per page). Proximity queries use a spatial grid index, so cost grows with the number of nearby assets rather than the fleet size.

### Search API

| Parameter | Behaviour |
|---|---|
| `tracking_id` | A full UUID or `urn:asset:` payload (`ID_LOOKUP`, constant time), or a hex prefix of 4+ characters |
| `near_lat`, `near_lon`, `radius_km` | Must be sent together. Uses the grid index (`SPATIAL_GRID`) with exact haversine filtering, and handles the antimeridian. |
| `asset_class`, `status` | Repeatable |
| `model`, `job_site_id`, `custodian_worker_hash`, `region` | Exact or substring filters |
| `overdue_only`, `maintenance_due_only` | Anomaly filters |
| `sort_by` | `distance` (requires a proximity query), `last_seen`, `tracking_id`, `replacement_value`; `order` is `asc` or `desc` |

The response's `query_strategy` field says which access path was used.

---

## 4. Environment installation

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python dataset_generator.py --count 500       # optional; generated on first boot when missing
uvicorn app:app --host 0.0.0.0 --port 8000
```

| Variable (prefix `ASSET_`) | Default | Meaning |
|---|---|---|
| `API_KEYS` | `["dev-asset-key-change-me"]` | A JSON list. Replace in every environment. |
| `LEDGER_PATH` | `./enterprise_asset_ledger.json` | |
| `AUTO_GENERATE_DATASET` | `true` | Set to `false` in production. |
| `GPS_WARN_ACCURACY_M` / `GPS_REJECT_ACCURACY_M` | `75` / `500` | |
| `MAX_PLAUSIBLE_SPEED_KMH` | `900` | Roughly airliner cruise speed |
| `STRICT_CHECKIN_GEOFENCE` | `true` | |
| `GEOFENCE_ACCURACY_ALLOWANCE` | `true` | |
| `BLOCK_CHECKOUT_WHEN_WORKER_OVERDUE` | `true` | |
| `STALE_IN_TRANSIT_HOURS` | `72` | |
| `MAX_OFFLINE_AGE_HOURS` | `168` | Older events need manual reconciliation |
| `DEFAULT_CHECKOUT_DAYS` / `MAX_CHECKOUT_DAYS` | `14` / `180` | |
| `GRID_CELL_DEG` | `0.25` | Spatial index cell size (about 28 km of latitude) |

### Example: check out an asset

```bash
curl -s -H "X-API-Key: dev-asset-key-change-me" -H "Content-Type: application/json" \
  -X POST http://localhost:8000/api/v1/assets/custody-log -d '{
    "event_id": "0b7f4c4e-6e0c-4b8e-9d0d-2d9f7d1d6a11",
    "label": "urn:asset:<uuid>#<CRC16>",
    "action": "CHECK_OUT",
    "worker_hash": "<64-hex worker hash from the ledger>",
    "scanned_at": "2026-10-04T09:15:00+05:30",
    "gps": {"lat": 12.971600, "lon": 77.594600, "accuracy_m": 6.5},
    "device": {"device_id": "MDM-20417", "app_version": "4.1.0", "platform": "ANDROID"},
    "destination_job_site_id": "SITE-BLR-02",
    "expected_return_at": "2026-10-18T18:00:00+05:30",
    "client_custody_version": 12
  }'
```

---

## 5. Disaster recovery: offline synchronisation conflicts

Field crews often work for days without signal, so conflicting histories are normal. Resolution is deterministic:

| Situation | Rule | Result |
|---|---|---|
| The event's `scanned_at` is **older** than the asset's latest server scan | The server state already reflects newer physical reality | `STALE_EVENT_RECORDED`: the event is appended to history and current custody is unchanged (`OFFLINE_EVENT_SUPERSEDED`) |
| The event is newer but `client_custody_version` differs | A physical scan beats stale client state (last physical writer wins) | Applied, flagged `CUSTODY_VERSION_DRIFT` |
| Two devices check out the same asset offline | The first to sync wins. The second gets `409 UNRETURNED_ASSET` with the holder's hash. | The app prompts the second worker to `TRANSFER` or escalate |
| Event older than `MAX_OFFLINE_AGE_HOURS` | Too old to trust automatically | `422 OFFLINE_EVENT_TOO_OLD`, sent to the reconciliation queue |
| Device clock ahead by more than 120 s | Prevents events dated in the future from overriding everything else | `422 SCAN_IN_FUTURE` |

### Recovery runbook

1. **Server loss.** The ledger is rebuilt from the snapshot plus the event history: replay events in `scanned_at` order through the same engine. Because events are idempotent, replay is safe.
2. **Device loss.** The outbox is lost, so unsynced scans have to be recaptured. Run an `AUDIT_SCAN` sweep of the site. Any `UNAUTHORIZED_REMOVAL` or `LOCATION_MISMATCH` it raises identifies what drifted.
3. **Region failover.** Run active-passive, with PostgreSQL streaming replication (RPO under 5 s) and Redis for idempotency keys. The mobile outbox absorbs the failover window, so RTO is bounded by DNS TTL (60 s).
4. **Integrity audit.** Run a nightly job comparing `by_custodian` with the asset records, and flag any asset whose last scan was more than 30 days ago.

---

## 6. Production hardening notes

* **Persistence.** Map `Ledger` to PostgreSQL with PostGIS: `assets(tracking_id PK, status, custody_version, geom geography(Point))` with a GiST index replacing `GridIndex`, `custody_events` (append-only, partitioned by month), and `workers`. Take a row lock (`SELECT * FROM <table> WHERE id = :id FOR UPDATE`) per tracking ID, matching the in-process per-asset lock here.
* **Identity.** OIDC with device-bound tokens. The worker hash comes from the token claim on the server, never from request input (the reference code accepts it in the body for simplicity). Rotate the hashing salt through a KMS-managed pepper.
* **Privacy.** Worker location history is personal data under GDPR. Keep precise GPS for 90 days, then reduce it to site-level resolution. Assets are tracked; people are not.
* **Observability.** `X-Request-ID` and `X-Process-Time-Ms` on every response. Send `CRITICAL` anomalies to a SIEM or pager. `/health` exposes status counts and the number of overdue assets.
