# Deadhead-Reduction Logistics Network

A backend for a peer-to-peer freight network of independent owner-operators. An empty return leg (a **deadhead**) earns nothing and still burns fuel. This service finds posted loads along the corridor a driver is already travelling and packs them into a feasible multi-stop plan. When the delivery happens, it verifies cryptographic and physical proof of delivery and calculates settlement right away.

| File | Purpose |
|---|---|
| `dataset_generator.py` | Builds `freight_logistics_ledger.json`: 500 transport logs plus 140 carriers on South-Central US lanes. |
| `app.py` | FastAPI corridor matching and proof-of-delivery/settlement service. |
| `requirements.txt` | Locked dependency manifest. |

All distances are in kilometres. Road distance is estimated as great-circle distance × `FREIGHT_CIRCUITY_FACTOR` (1.18), and travel time uses `FREIGHT_AVG_SPEED_KMH` (72).

---

## 1. Route-optimisation pipeline

```
 Driver app (origin = current GPS, destination = home/next domicile, vehicle profile, HOS clock)
        │  GET /api/v1/freight/match-loads
        ▼
 ┌─────────────────────────────────────────────────────────────────────────────────────────┐
 │ 1 Vehicle profile: carrier_id → registered vehicle, payload, volume, HAZMAT endorsement   │
 │ 2 Hard filters      status=POSTED · equipment compatibility · weight · volume · hazmat   │
 │ 3 Corridor geometry cross-track |xt| ≤ width and along-track 0 to L (spherical formulas)  │
 │                     pickup must precede drop-off along the route (no backtracking)       │
 │ 4 Time feasibility  ETA_pickup ≤ pickup.window_end; wait if early; +dwell;               │
 │                     ETA_dropoff ≤ dropoff.window_end; drive minutes ≤ HOS remaining      │
 │ 5 Economics         detour = (O→P + P→D + D→Dest) − (O→Dest); payout incl. fuel          │
 │                     revenue/detour-km, revenue/total-km, deadhead reduction %            │
 │ 6 Score             0.5·min(1, rev_per_detour_km/3) + 0.3·deadhead_reduction             │
 │                     + 0.2·max(weight_util, volume_util)                                  │
 │ 7 Multi-stop        greedy bundle (≤ FREIGHT_MAX_MULTI_STOP_LOADS) with stop-by-stop     │
 │                     time-window and on-board capacity simulation                         │
 └─────────────────────────────────────────────────────────────────────────────────────────┘
        │  ranked matches + multi_stop_plan + rejected_summary (why other loads didn't fit)
        ▼
 Driver accepts → dispatch assigns (ASSIGNED) → POD validation token issued to driver app
```

### 1.1 Corridor geometry

For origin O, destination D and stop P (all on a sphere of radius R):

```
δ13 = angular distance O→P        θ13 = bearing O→P        θ12 = bearing O→D
cross-track  xt = asin( sin δ13 · sin(θ13 − θ12) ) · R
along-track  at = acos( cos δ13 / cos(xt/R) ) · R      (negative if P is behind O)
```

A load qualifies when both of its stops satisfy `|xt| ≤ width` and `−width ≤ at ≤ L + width`, and `at(pickup) < at(dropoff)`. This keeps freight moving in the direction the driver is already going.

### 1.2 Equipment compatibility

| Vehicle | Can serve loads requiring |
|---|---|
| CARGO_VAN | CARGO_VAN |
| BOX_TRUCK_16FT | CARGO_VAN, BOX_TRUCK_16FT |
| BOX_TRUCK_26FT | CARGO_VAN, BOX_TRUCK_16FT, BOX_TRUCK_26FT |
| REEFER_26FT | REEFER_26FT plus dry box/van loads (a reefer can run dry freight) |
| DRY_VAN_53FT | DRY_VAN_53FT, BOX_TRUCK_26FT, BOX_TRUCK_16FT, CARGO_VAN |
| FLATBED_48FT | FLATBED_48FT only |

Hazmat loads require the `HAZMAT` endorsement, taken from the carrier record when `carrier_id` is supplied.

---

## 2. Multi-stop freight matching architecture

```
ranked candidates ──► for each candidate (best first):
                        trial = chosen ∪ {candidate}
                        events = all pickups + drop-offs, ordered by along-track position
                        simulate: drive legs → ETA ≤ window_end? wait to window_start → dwell
                                  on-board weight/volume ≤ capacity after every pickup?
                                  drop-off only after its own pickup?
                        if feasible: chosen = trial
                      until FREIGHT_MAX_MULTI_STOP_LOADS reached
```

The plan returned has an ordered `stops[]` list, each with an ETA, its window and the on-board load after the stop. It also reports total route km, detour versus the empty baseline, combined payout, revenue per km, peak utilisation and the arrival time at the destination. Every stop is checked against capacity and time windows, so a plan that comes back is feasible as given. It is a fast greedy heuristic, not a guaranteed optimum. The README's scaling section describes how to switch in an exact solver.

---

## 3. Transactional data flows

### 3.1 Shipment lifecycle

```
POSTED ──assign──► ASSIGNED ──pickup scan──► IN_TRANSIT ──POD accepted──► DELIVERED ──payout──► SETTLED
   └────────────── CANCELLED (shipper)                         (settlement may be ON_HOLD_CLAIMS_REVIEW)
```

### 3.2 Proof-of-delivery verification (`POST /api/v1/freight/proof-of-delivery`)

| # | Check | Failure |
|---|---|---|
| 1 | Idempotency on `pod_id` | Replays the original response |
| 2 | Shipment exists and is `ASSIGNED` or `IN_TRANSIT` | `404` / `409 ALREADY_DELIVERED` / `409 INVALID_STATE` |
| 3 | Carrier and driver hash match the dispatched pair (constant-time comparison) | `403 CARRIER_MISMATCH` / `DRIVER_MISMATCH` |
| 4 | `sha256(validation_token)` equals the stored hash. The token is `HMAC(secret, shipment|carrier|nonce)`, issued to the driver app at assignment. | `403 VALIDATION_TOKEN_INVALID` |
| 5 | Timestamps: arrival is not before pickup departure; delivery is not in the future | `422` |
| 6 | GPS accuracy ≤ 150 m and the fix is inside the drop-off geofence (+min(accuracy, 100 m)) | `422 OUTSIDE_DROPOFF_GEOFENCE` |
| 7 | Photos: minimum count (+1 when exceptions are reported), plausible size, captured during the visit, **hash never used on another shipment**, and a DAMAGE photo for every DAMAGE exception | `422` / `409 PHOTO_REUSED` |
| 8 | Signature present (when required) and signed during the visit | `422 SIGNATURE_REQUIRED` |
| 9 | Piece count compared with the bill of lading; SHORTAGE or OVERAGE is added automatically | Settlement goes on hold for claims |

On success the shipment becomes `DELIVERED`. The `ARRIVED_DROPOFF` and `DELIVERED` milestones are appended, telemetry is updated, photo hashes are registered, and the response includes an HMAC-signed `pod_receipt_hash` for audit.

### 3.3 Settlement calculation (exact `Decimal`)

| Line | Rule |
|---|---|
| `LINEHAUL` | The tendered linehaul (rate per km × demand multiplier × loaded km, with a minimum charge) |
| `FUEL_SURCHARGE` | `linehaul × fuel_surcharge_pct` |
| `DETENTION` | Dwell minus 120 free minutes, billed in started 15-minute steps at $45/h, capped at 8 h |
| `ACCESSORIAL_*` | Paid only if listed in `accessorials_authorized`; anything else is recorded at $0.00 for review |
| `LATE_PENALTY` | 5% of linehaul per started hour past `dropoff.window_end`, capped at 25% |
| Platform fee | `FREIGHT_PLATFORM_FEE_PCT` (8%) of gross |
| Quick-pay fee | `FREIGHT_QUICKPAY_FEE_PCT` (2%) if the carrier is enrolled. Payment goes out the next business day; otherwise standard terms (30 days). |
| Status | `ON_HOLD_CLAIMS_REVIEW` if there is any DAMAGE, SHORTAGE, REFUSED, TEMP_EXCURSION or SEAL_BROKEN exception; otherwise `SCHEDULED` |

---

## 4. Infrastructure installation parameters

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python dataset_generator.py --count 500       # optional; auto-generated on first boot
uvicorn app:app --host 0.0.0.0 --port 8000
```

If you set `FREIGHT_POD_SECRET`, regenerate the dataset with `--pod-secret "$FREIGHT_POD_SECRET"`.

| Variable (prefix `FREIGHT_`) | Default | Notes |
|---|---|---|
| `API_KEYS` | `["dev-freight-key-change-me"]` | A JSON list |
| `POD_SECRET` | demo value | **Must** be replaced; at least 16 characters |
| `LEDGER_PATH` | `./freight_logistics_ledger.json` | |
| `CIRCUITY_FACTOR` | `1.18` | Road / great-circle ratio |
| `AVG_SPEED_KMH` | `72` | Planning speed including traffic |
| `PICKUP_DWELL_MINUTES` | `60` | Loading or unloading time per stop |
| `DEFAULT_CORRIDOR_KM` | `30` | |
| `MAX_MULTI_STOP_LOADS` | `3` | |
| `GPS_MAX_ACCURACY_M` | `150` | |
| `PHOTO_MIN_BYTES` / `PHOTO_MAX_BYTES` | `20000` / `25000000` | |
| `PLATFORM_FEE_PCT` / `QUICKPAY_FEE_PCT` | `8.00` / `2.00` | |
| `STANDARD_PAYMENT_TERMS_DAYS` | `30` | |
| `DETENTION_MAX_HOURS` | `8` | |

### Examples

```bash
KEY="X-API-Key: dev-freight-key-change-me"

# A 53 ft dry van driving Dallas → Kansas City; corridor 60 km wide
curl -s -H "$KEY" "http://localhost:8000/api/v1/freight/match-loads?origin_lat=32.7767&origin_lon=-96.7970&dest_lat=39.0997&dest_lon=-94.5786&vehicle_type=DRY_VAN_53FT&available_payload_kg=20000&available_volume_m3=95&corridor_width_km=60"

# Same, using a registered carrier (vehicle, capacity and endorsements come from the carrier record)
curl -s -H "$KEY" "http://localhost:8000/api/v1/freight/match-loads?origin_lat=29.76&origin_lon=-95.37&dest_lat=35.47&dest_lon=-97.52&carrier_id=CAR-ABB94F3C&corridor_width_km=80&sort_by=payout"
```

Example proof-of-delivery body:

```json
{
  "pod_id": "1f0a3c56-9a1b-4c55-8d2e-6c0f6f1e2b77",
  "shipment_id": "SHP-26000018",
  "carrier_id": "CAR-7F59D77C",
  "driver_id_hash": "<64-hex>",
  "validation_token": "<token issued to the driver app>",
  "arrived_at": "2026-10-04T03:10:00Z",
  "delivered_at": "2026-10-04T04:05:00Z",
  "gps": {"lat": 39.0662, "lon": -94.3555, "accuracy_m": 9.5},
  "photos": [{"sha256": "<64-hex>", "captured_at": "2026-10-04T04:00:00Z", "content_type": "image/jpeg",
              "size_bytes": 2400000, "kind": "FREIGHT_AT_DOCK"}],
  "signature": {"signer_name": "R. Alvarez", "signature_vector": "<svg path data>", "signed_at": "2026-10-04T04:02:00Z"},
  "pieces_delivered": 12,
  "accessorial_claims": [{"code": "LIFTGATE"}]
}
```

---

## 5. Distributed database validation principles

The reference service keeps state in memory behind locks so it runs immediately. These are the invariants it enforces, with how each one maps to a distributed deployment:

1. **Single writer per shipment.** In this service, a per-shipment lock serialises every POD for that shipment. In production, use PostgreSQL `SELECT * FROM <table> WHERE id = :id FOR UPDATE` on the shipment row, or partition the event stream by `shipment_id` (Kafka key) so one consumer owns each shipment's state transitions.
2. **Legal state transitions only.** Enforce `POSTED → ASSIGNED → IN_TRANSIT → DELIVERED → SETTLED` with a `CHECK` constraint on allowed `(old, new)` pairs, or with a conditional update: `UPDATE shipments SET status='DELIVERED' WHERE id=:id AND status IN ('ASSIGNED','IN_TRANSIT')`. Zero rows updated means 409.
3. **Idempotency keys.** `pod_id` is unique (`UNIQUE` index on `pods.pod_id`). Retries return the stored response and never create a second settlement.
4. **Globally unique evidence.** `UNIQUE (photo_sha256)` in `pod_photos` blocks the same image being reused on another shipment, even across regions, as long as writes go to a single primary or a globally consistent store (Spanner, CockroachDB).
5. **Money integrity.** Store amounts as `NUMERIC(12,2)`. Settlement lines are append-only, and the total is derived. Never hold money in floats.
6. **Exactly-once payouts.** Write the settlement row and an outbox event in one transaction. The payout worker treats `settlement_id` as an idempotency key with the payments provider.
7. **Monotonic milestones.** Milestone timestamps must not decrease (validated here at generation time). In production, reject out-of-order telemetry using a per-shipment `last_event_at` compare-and-set.
8. **Read-your-writes for drivers.** Matching reads can be served from replicas. A driver's own assignment and POD status read from the primary (or check a session LSN).
9. **Geo search at scale.** Use PostGIS (`geography(Point)` plus GiST) and `ST_DWithin(stop, ST_Buffer(route_line, width))` for corridor prefiltering, then refine with the exact cross-track maths above.
10. **Exact optimisation.** For dense metro last-mile work, replace the greedy bundler with a vehicle-routing solver for pickup-and-delivery with time windows (OR-Tools routing: precedence, capacity and time-window dimensions), running asynchronously and returning the plan in a follow-up call.

---

## 6. Security notes

* Driver and carrier identity are verified against the dispatched pair. Production should use OIDC device tokens, with the driver hash taken from the token rather than from the request body.
* POD tokens are HMAC-derived and stored server-side only as SHA-256 hashes. The dataset field `issued_token_demo_only` exists purely so the demo can be exercised; remove it in production.
* Photo hash re-use detection and geofence checks cover the most common fraud patterns: recycled photos and "delivered" claims from a truck stop.
* Request bodies are never logged. Every response carries `X-Request-ID` and `X-Process-Time-Ms`.
