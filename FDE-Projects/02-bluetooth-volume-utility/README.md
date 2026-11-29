# Bluetooth Device Volume Fatigue Utility

A backend that works out what volume to set when a Bluetooth accessory connects. A phone-side agent reports Bluetooth link events. The service matches the accessory's MAC address to a saved profile, runs an attenuation pipeline that accounts for acoustics and hearing safety, and returns the exact per-stream gains the agent should apply: Media, Notifications, In-call Voice and System Alerts. It also records latency diagnostics for every event.

| File | Purpose |
|---|---|
| `app.py` | Enterprise FastAPI service with CRUD endpoints, WebSocket push, and safety attenuation pipeline. |
| `db.py` | Persistent SQLite / SQLAlchemy storage layer for profiles, state mutations, and connection history. |
| `distributed_state.py` | Redis distributed caching & horizontal scaling layer with thread-safe in-memory fallback. |
| `test_suite.py` / `tests/` | Automated test suite verifying acoustic math, CRUD, flap suppression, WHO dose, and WebSockets. |
| `dataset_generator.py` | Builds `bluetooth_device_profiles.json`: 500 accessory profiles generated from a fixed seed. |
| `mobile_client_agent/` | Cross-platform Flutter mobile UI client plus native Android Kotlin & iOS Swift agents. |
| `requirements.txt` | Locked dependencies plus the runtime environment variables. |

---

## 1. Bluetooth state-machine architecture

### 1.1 Per-device link state machine

Each MAC address has a `LinkState` record that holds the current state, the last device timestamp, the last connect time, the last result, and a latency window.

```
                 CONNECTED / RECONNECTED
   ┌──────────────┐  (not within debounce)   ┌──────────────┐
   │ DISCONNECTED │ ───────────────────────► │  CONNECTED   │◄─┐ AUDIO_ROUTE_CHANGED
   └──────────────┘                          └──────────────┘──┘ CALL_STARTED / CALL_ENDED
          ▲                                       │    │          (re-evaluate, stay CONNECTED)
          │            DISCONNECTED               │    │
          └───────────────────────────────────────┘    │ CONNECTED again < BTVOL_DEBOUNCE_MS
                (restore phone speaker defaults)       └──► SUPPRESSED_DEBOUNCE (reuse last targets)

   Any event whose device_timestamp is older than the last processed event
   (by more than BTVOL_STALE_EVENT_TOLERANCE_MS) ──► IGNORED_STALE_EVENT (no state change)
   A repeated event_id ──► idempotent replay of the cached result (no state change)
```

### 1.2 Event actions

| Action | When | Agent behaviour |
|---|---|---|
| `APPLY_VOLUME` | A connect, route change or call event with a valid profile | Apply `targets`, following the `ramp` plan |
| `RESTORE_PHONE_DEFAULTS` | `DISCONNECTED` | Apply the phone speaker defaults (avoids music blaring from the phone speaker) |
| `SUPPRESSED_DEBOUNCE` | A reconnect within the debounce window | Do nothing; the gains already applied stay correct |
| `IGNORED_STALE_EVENT` | An event delivered out of order | Do nothing |
| `USER_LOCKED_NO_CHANGE` | The profile has `user_locked=true` | Show the recommendation only; apply nothing |

---

## 2. Data pipeline: MAC discovery to hardware gain adjustment

```
 ┌────────────────────────── PHONE AGENT ──────────────────────────┐
 │ Android: BluetoothDevice.ACTION_ACL_CONNECTED                   │
 │          BluetoothA2dp/BluetoothHeadset CONNECTION_STATE_CHANGED│
 │ iOS:     AVAudioSession.routeChangeNotification (port UID)      │
 │   │                                                             │
 │   ├─► read MAC / port UID, current stream levels (AudioManager) │
 │   ├─► sample ambient noise (mic RMS -> dBA, optional)           │
 │   ├─► attach exposure minutes since last event                  │
 │   └─► POST /api/v1/telemetry/event  {event_id: UUIDv4}          │
 └───────────────────────────────┬─────────────────────────────────┘
                                 │ HTTPS, X-API-Key
 ┌───────────────────────────────▼─────────────────────────────────┐
 │ 1  Pydantic v2 validation                                       │
 │      MAC normalise  aa-bb-cc-dd-ee-ff ─► AA:BB:CC:DD:EE:FF      │
 │      reject null / broadcast / multicast, naive timestamps      │
 │ 2  Idempotency cache (event_id, LRU 50k) ── hit ─► replay       │
 │ 3  Profile lookup (O(1) dict) ── miss ─► conservative fallback  │
 │      ownership check (user_id vs owner_user_id)                 │
 │ 4  Latency stamp: device_to_ingest, skew guard (−2 s / +120 s)  │
 │ 5  Dose ledger += Σ minutes / allowed(L)    (WHO 80 dBA·40 h)   │
 │ 6  Link state machine: stale? debounce? disconnect?             │
 │ 7  Attenuation pipeline (per stream, in dB SPL domain)          │
 │      baseline ─► ambient boost ─► call duck ─► quiet-hours cap  │
 │      ─► car coupling ─► safety ceiling (dose-aware)             │
 │ 8  dB ─► percent ─► platform step (floor) ─► iOS scalar         │
 │ 9  Ramp plan (up 80 ms/step, down 30 ms/step, ≤ 2 s)            │
 │10  Connection-history update, result cached, latency recorded   │
 └───────────────────────────────┬─────────────────────────────────┘
                                 ▼
 ┌────────────────────────── PHONE AGENT ──────────────────────────┐
 │ apply_mode = AVRCP_ABSOLUTE_VOLUME ─► set sink volume via AVRCP │
 │ apply_mode = PHONE_STREAM_GAIN    ─► AudioManager.setStreamVolume│
 │                                     (STREAM_MUSIC, STREAM_RING, etc)│
 │ iOS: MPVolumeView slider ≈ ios_scalar (media only)              │
 └─────────────────────────────────────────────────────────────────┘
```

### 2.1 Acoustic model

Every profile stores `max_output_spl_dba` (the sound level at the listener with the stream at 100% and full-scale content) and a `taper_exponent`:

```
gain_dB(p)   = 20 · exponent · log10(p / 100)          (p in percent)
SPL(p)       = max_output_spl_dba + gain_dB(p)
p(SPL)       = 100 · 10^((SPL − max_spl) / (20 · exponent))
```

All adjustments happen in decibels, which match how loudness is perceived. Only the final value is converted back to a percent and then snapped *down* to the platform's step grid (Android music has 15 steps, ring and notification 7, voice call 5). Rounding down means quantisation can never push the output above a safety ceiling.

### 2.2 Attenuation pipeline (applied in this order)

| # | Stage | Rule |
|---|---|---|
| 1 | Baseline | The profile's per-stream `level_percent` |
| 2 | Ambient compensation | `boost = clamp(0.5 · (ambient − ref), 0, 9 dB)` on Media and Voice. `ref` is 55 dBA, or 60 dBA for car audio. Requires `ambient_compensation_enabled`. |
| 3 | Call ducking | Media −12 dB while a call is active |
| 4 | Quiet hours | Media, Notification and System capped at `media_cap_percent`, using the owner's IANA time zone. Windows that cross midnight are handled. |
| 5 | Car coupling | System alerts (navigation) stay at least as loud as Media −6 dB; Notifications never exceed Media |
| 6 | Safety ceiling | `min(max_safe_spl_dba, BTVOL_ABSOLUTE_MAX_SPL_DBA)`. For personal listening devices, the ceiling drops by 3 dB once the weekly dose reaches 80%, and to 75 dBA once it reaches 100%. |

The safety ceiling is applied **last**, so no earlier stage (ambient boost included) can get around it.

### 2.3 Hearing-dose model

The weekly allowance follows the WHO safe-listening guidance: 80 dBA for 40 hours a week, with a 3 dB exchange rate.

```
allowed_minutes(L) = 40 h · 60 · 2^((80 − L) / 3)
dose               = Σ minutes_i / allowed_minutes(L_i)      (rolling 7 days)
```

At startup, the ledger is seeded from each profile's `est_weekly_listening_minutes` at its baseline media level. After that, it grows from the `exposure_since_last_event` samples sent with each event. The estimates are conservative because they assume full-scale content; real music averages 10 to 20 dB lower.

---

## 3. Setup guide

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python dataset_generator.py --count 500 --seed 424242     # optional; auto-generated on first boot
uvicorn app:app --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

### Example: list frequently used car and party-speaker profiles

```bash
curl -s -H "X-API-Key: dev-btvol-key-change-me" \
  "http://localhost:8000/api/v1/profiles?device_class=CAR_AUDIO&device_class=PARTY_SPEAKER&frequency_tier=DAILY&sort_by=connections_last_30d&order=desc&page_size=10"
```

Filters: `device_class` (repeatable), `frequency_tier` (DAILY/WEEKLY/OCCASIONAL/DORMANT, repeatable), `vendor`, `owner_user_id`, `min_connections_30d`, `max_connections_30d`, `connected_since`, `supports_absolute_volume`, `q`. Sorting uses `sort_by` and `order`; paging uses `page` and `page_size` (at most 200).

### Example: connection event

```bash
MAC=$(python -c "import json;print(json.load(open('bluetooth_device_profiles.json'))['profiles'][0]['mac_address'])")
curl -s -H "X-API-Key: dev-btvol-key-change-me" -H "Content-Type: application/json" \
  -X POST http://localhost:8000/api/v1/telemetry/event -d "{
    \"event_id\": \"$(python -c 'import uuid;print(uuid.uuid4())')\",
    \"event_type\": \"CONNECTED\",
    \"mac_address\": \"$MAC\",
    \"device_timestamp\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\",
    \"platform\": \"ANDROID\",
    \"os_version\": \"15\",
    \"current_levels\": {\"media\": 80, \"notification\": 60, \"in_call_voice\": 50, \"system_alert\": 40},
    \"ambient_noise_dba\": 68,
    \"hci_to_agent_latency_ms\": 42,
    \"exposure_since_last_event\": [{\"minutes\": 35, \"avg_media_percent\": 55}]
  }"
```

The response includes `action`, `apply_mode`, per-stream `targets` (`percent`, `step`, `max_steps`, `ios_scalar`, `gain_dbfs`, `estimated_spl_dba`, `adjustments`), `ramp`, `exposure`, a `decision_trace` written for people to read, and `diagnostics` (`device_to_ingest_ms`, `processing_ms`, `end_to_end_ms`, and per-device p50/p95).

---

## 4. Local configuration lifecycle policies

| Artifact | Created | Mutated | Retired |
|---|---|---|---|
| Device profile | At pairing (the agent uploads its signature) | `connection_history` on every connect and disconnect; `profile_version` bumps when the user edits baselines | Profiles `DORMANT` for over 365 days are archived to cold storage (recommended job) |
| Stream baselines | When the user first sets "remember this volume" | Only on an explicit user action, never by the engine | With the profile |
| Dose ledger | At boot (seeded) and on each exposure sample | Append-only | Entries older than 7 days are trimmed on every read |
| Link state | First event for a MAC | Every event | Process lifetime; rebuilt on restart (the next event re-establishes it) |
| Idempotency cache | Each processed `event_id` | — | LRU eviction above `BTVOL_IDEMPOTENCY_CACHE_SIZE` |

**Agent-side cache.** The agent should keep the most recent `EventResult` for each MAC on the device (Android `DataStore` or iOS `UserDefaults`). On a connect event with no network, it applies the cached targets immediately and sends the event when connectivity returns. Volume is never left unmanaged.

---

## 5. Optimising for rapid hardware transitions

* **Debounce.** Car head units and cheap earbuds often drop and re-establish the link within seconds (supervision timeouts, ignition cranking). Any connect within `BTVOL_DEBOUNCE_MS` (4 s by default) reuses the previous result without recomputing, re-ramping or double-counting connections.
* **Out-of-order protection.** Mobile networks can reorder POSTs. An event older than the newest processed event for that MAC is ignored, so a late `CONNECTED` cannot overwrite a newer `DISCONNECTED`.
* **Idempotent retries.** The agent retries with the same `event_id`. The server replays the cached result in constant time.
* **Constant-time hot path.** Profile lookup is a dictionary access, and the decision pipeline is about a hundred floating-point operations. Measured `processing_ms` is typically under 1 ms.
* **Asymmetric ramps.** Volume rises gently (80 ms per step) to avoid startling the listener and falls quickly (30 ms per step) to protect hearing. Ramps are capped at 2 s.
* **Sharding (scale-out).** The link state table is currently guarded by one process-wide lock. Across replicas, route events by consistent hash of the MAC address (for example, an Envoy ring-hash on an `X-Device-MAC` header) so each device's state machine lives on exactly one replica. Alternatively, move `LinkState` to Redis using `WATCH`/`MULTI` per MAC.
* **Event-loop isolation.** Handlers are synchronous `def` functions, so the CPU-bound work runs in FastAPI's thread pool and never blocks the asyncio loop.

---

## 6. Security and privacy

* MAC addresses are personal data under GDPR. In production, store them salted and hashed (HMAC-SHA256 with a key held in a KMS) and keep plaintext only in the agent. The dataset uses only fictional, locally administered OUIs.
* Accessory profiles are bound to the owner. When an event carries a `user_id` that does not match the profile's owner, the service returns `403 PROFILE_OWNERSHIP_MISMATCH`.
* API keys are compared in constant time and each key has its own rate limit. Every request model sets `extra="forbid"`.
* Request bodies are never logged. Only the method, path, status, latency and request ID are.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `clock_skew_detected: true` | The phone's clock is off by more than −2 s or +120 s | Server time is used for evaluation. Check NTP on the device. |
| Always `UNREGISTERED_FALLBACK` | The MAC isn't in the profile set (common on iOS, which only exposes port UIDs) | Register the profile, or map the port UID to a MAC in the agent |
| Media drops to about 25% | Weekly dose ≥ 100% (`risk_level: EXCEEDED`) | Working as intended; the dose recovers over a rolling 7-day window |
| `SUPPRESSED_DEBOUNCE` on legitimate reconnects | The debounce window is too long | Lower `BTVOL_DEBOUNCE_MS` |
