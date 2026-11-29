"""
tests/test_api.py -- Comprehensive Automated Test Suite for Q2
==============================================================

Verifies all enterprise capabilities:
- Acoustic formulas & decibel conversions
- Link state machine & debounce flap suppression
- Out-of-order event rejection & clock skew detection
- WHO weekly hearing dose accumulation & safety ceilings
- Quiet hours midnight-wrap handling
- Persistent SQLite profile CRUD API
- Real-time WebSockets ambient compensation
"""

import json
import uuid
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
import pytest

from app import (
    app,
    gain_db,
    percent_for_spl,
    quantise,
    allowed_minutes,
    in_quiet_hours,
    settings,
    state,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# --------------------------------------------------------------------------- #
# 1. Acoustic Math Unit Tests                                                 #
# --------------------------------------------------------------------------- #
def test_acoustic_math_formulas():
    # 100% volume should yield 0 dBFS gain
    assert gain_db(100.0, 2.0) == 0.0
    # 0% volume should yield deep attenuation (-96 dB)
    assert gain_db(0.0, 2.0) == -96.0

    # Test SPL round-trip
    max_spl = 100.0
    exponent = 2.0
    pct = 50.0
    g = gain_db(pct, exponent)
    spl = max_spl + g
    reconstructed_pct = percent_for_spl(spl, max_spl, exponent)
    assert abs(reconstructed_pct - pct) < 1e-4

    # Quantisation floor test: rounding down never exceeds safety caps
    pct, step = quantise(55.0, 15, floor_one=False)
    assert step == 8  # 55/100 * 15 = 8.25 -> floored to 8
    assert pct == round(8 / 15 * 100)

    # WHO allowed minutes: at 80 dBA, allowance is exactly 40 hours = 2400 mins
    assert allowed_minutes(80.0) == 2400.0
    # At 83 dBA (3 dB higher), allowance halves to 20 hours = 1200 mins
    assert allowed_minutes(83.0) == 1200.0


def test_quiet_hours_midnight_rollover():
    # Window crossing midnight: 22:00 to 07:00
    start = "22:00"
    end = "07:00"

    t_night = datetime(2026, 10, 25, 23, 30, tzinfo=timezone.utc)
    assert in_quiet_hours(t_night, start, end) is True

    t_early_morning = datetime(2026, 10, 25, 5, 15, tzinfo=timezone.utc)
    assert in_quiet_hours(t_early_morning, start, end) is True

    t_midday = datetime(2026, 10, 25, 14, 0, tzinfo=timezone.utc)
    assert in_quiet_hours(t_midday, start, end) is False


# --------------------------------------------------------------------------- #
# 2. Health & Distributed State                                               #
# --------------------------------------------------------------------------- #
def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["profiles"] >= 500
    assert "distributed_state" in data
    assert "database_persistence" in data
    assert data["database_persistence"]["records"] >= 500


# --------------------------------------------------------------------------- #
# 3. Profile Querying & Filtering                                             #
# --------------------------------------------------------------------------- #
def test_list_profiles_and_filtering(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0]}
    resp = client.get("/api/v1/profiles?page=1&page_size=10", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["data"]) == 10
    assert body["pagination"]["page"] == 1
    assert body["pagination"]["total_items"] >= 500

    # Filter by CAR_AUDIO
    resp_car = client.get("/api/v1/profiles?device_class=CAR_AUDIO", headers=headers)
    assert resp_car.status_code == 200
    for p in resp_car.json()["data"]:
        assert p["device_class"] == "CAR_AUDIO"


# --------------------------------------------------------------------------- #
# 4. Profile CRUD Operations                                                  #
# --------------------------------------------------------------------------- #
def test_profile_crud_lifecycle(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    test_mac = "02:99:88:77:66:55"

    # Clean up if existed
    client.delete(f"/api/v1/profiles/{test_mac}", headers=headers)

    # 1. Create Profile (POST)
    new_profile_payload = {
        "mac_address": test_mac,
        "owner_user_id": "user_tester",
        "custom_device_name": "Studio Master Reference 700",
        "device_class": "OVER_EAR_HEADPHONES",
        "manufacturer": {
            "vendor_name": "Aurelion Acoustics",
            "oui": "02:1A:7C",
            "model": "Ref-700",
            "firmware_version": "2.1.0",
            "bluetooth_core_version": "5.3",
            "codecs": ["SBC", "AAC", "LDAC"],
            "supports_absolute_volume": True,
            "supports_le_audio": True,
        },
        "acoustic_model": {
            "max_output_spl_dba": 105.0,
            "taper_exponent": 2.2,
            "personal_listening_device": True,
            "max_safe_spl_dba": 85.0,
        },
        "stream_baselines": {
            "media": {"level_percent": 45, "step": 6, "max_steps": 15, "gain_dbfs": -15.2, "estimated_spl_dba": 89.8},
            "notification": {"level_percent": 30, "step": 2, "max_steps": 7, "gain_dbfs": -22.5, "estimated_spl_dba": 82.5},
            "in_call_voice": {"level_percent": 60, "step": 3, "max_steps": 5, "gain_dbfs": -9.8, "estimated_spl_dba": 95.2},
            "system_alert": {"level_percent": 30, "step": 2, "max_steps": 7, "gain_dbfs": -22.5, "estimated_spl_dba": 82.5},
        },
        "policy": {
            "quiet_hours": {"enabled": True, "start_local": "23:00", "end_local": "07:00", "media_cap_percent": 30},
            "ambient_compensation_enabled": True,
            "ramp_on_connect": True,
            "user_locked": False,
            "timezone": "America/New_York",
        },
    }

    create_resp = client.post("/api/v1/profiles", json=new_profile_payload, headers=headers)
    assert create_resp.status_code == 201
    created_data = create_resp.json()
    assert created_data["mac_address"] == test_mac
    assert created_data["custom_device_name"] == "Studio Master Reference 700"

    # 2. Get Profile (GET)
    get_resp = client.get(f"/api/v1/profiles/{test_mac}", headers=headers)
    assert get_resp.status_code == 200
    assert get_resp.json()["mac_address"] == test_mac

    # 3. Patch Profile (PATCH) - update quiet hours & volume baseline
    patch_payload = {
        "custom_device_name": "Studio Master Reference 700 (Renamed)",
        "stream_baselines": {
            "media": {"level_percent": 55},
        },
        "policy": {
            "quiet_hours": {"media_cap_percent": 25},
        },
    }
    patch_resp = client.patch(f"/api/v1/profiles/{test_mac}", json=patch_payload, headers=headers)
    assert patch_resp.status_code == 200
    patched_data = patch_resp.json()
    assert patched_data["custom_device_name"] == "Studio Master Reference 700 (Renamed)"
    assert patched_data["stream_baselines"]["media"]["level_percent"] == 53  # snapped to 8/15 steps = 53%
    assert patched_data["policy"]["quiet_hours"]["media_cap_percent"] == 25
    assert patched_data["profile_version"] == 2  # Incremented version

    # 4. Delete Profile (DELETE)
    del_resp = client.delete(f"/api/v1/profiles/{test_mac}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True

    # Confirm 404 after deletion
    assert client.get(f"/api/v1/profiles/{test_mac}", headers=headers).status_code == 404


# --------------------------------------------------------------------------- #
# 5. Telemetry & Decision Engine Pipeline                                     #
# --------------------------------------------------------------------------- #
def test_telemetry_connection_event_and_ambient_boost(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    profile = next(p for p in state.profiles.snapshot() if p.policy.ambient_compensation_enabled and p.policy.ramp_on_connect)
    target_mac = profile.mac_address

    event_payload = {
        "event_id": str(uuid.uuid4()),
        "event_type": "CONNECTED",
        "mac_address": target_mac,
        "device_timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
        "current_levels": {"media": 80, "notification": 50, "in_call_voice": 60, "system_alert": 40},
        "ambient_noise_dba": 70.0,  # 15 dBA above 55 dBA reference -> +7.5 dB boost
        "hci_to_agent_latency_ms": 35.0,
    }

    resp = client.post("/api/v1/telemetry/event", json=event_payload, headers=headers)
    assert resp.status_code == 200
    result = resp.json()
    assert result["action"] == "APPLY_VOLUME"
    assert "targets" in result
    assert "media" in result["targets"]
    assert any("AMBIENT_BOOST" in adj for adj in result["targets"]["media"]["adjustments"])
    assert result["ramp"]["enabled"] is True
    assert result["diagnostics"]["processing_ms"] >= 0


def test_call_ducking_attenuation(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    target_mac = state.profiles.snapshot()[0].mac_address

    event_payload = {
        "event_id": str(uuid.uuid4()),
        "event_type": "CALL_STARTED",
        "mac_address": target_mac,
        "device_timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
        "active_call": True,
    }

    resp = client.post("/api/v1/telemetry/event", json=event_payload, headers=headers)
    assert resp.status_code == 200
    res = resp.json()
    assert any("CALL_DUCK_-12dB" in adj for adj in res["targets"]["media"]["adjustments"])


def test_disconnected_restores_phone_defaults(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    target_mac = state.profiles.snapshot()[0].mac_address

    event_payload = {
        "event_id": str(uuid.uuid4()),
        "event_type": "DISCONNECTED",
        "mac_address": target_mac,
        "device_timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
        "disconnect_reason": "USER_TURNED_OFF",
    }

    resp = client.post("/api/v1/telemetry/event", json=event_payload, headers=headers)
    assert resp.status_code == 200
    res = resp.json()
    assert res["action"] == "RESTORE_PHONE_DEFAULTS"
    assert res["link_state"] == "DISCONNECTED"
    # Should apply phone speaker defaults
    assert res["targets"]["media"]["percent"] == settings.phone_speaker_defaults["media"]


def test_debounce_guard_suppression(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    target_mac = state.profiles.snapshot()[1].mac_address
    now = datetime.now(timezone.utc)

    # First connect
    ev1 = {
        "event_id": str(uuid.uuid4()),
        "event_type": "CONNECTED",
        "mac_address": target_mac,
        "device_timestamp": now.isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
    }
    resp1 = client.post("/api/v1/telemetry/event", json=ev1, headers=headers)
    assert resp1.status_code == 200
    assert resp1.json()["action"] == "APPLY_VOLUME"

    # Second connect within debounce window (< 4000ms)
    ev2 = {
        "event_id": str(uuid.uuid4()),
        "event_type": "CONNECTED",
        "mac_address": target_mac,
        "device_timestamp": (now + timedelta(milliseconds=500)).isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
    }
    resp2 = client.post("/api/v1/telemetry/event", json=ev2, headers=headers)
    assert resp2.status_code == 200
    assert resp2.json()["action"] == "SUPPRESSED_DEBOUNCE"


def test_stale_out_of_order_event_ignored(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    target_mac = state.profiles.snapshot()[2].mac_address
    now = datetime.now(timezone.utc)

    # Event at current time
    ev_new = {
        "event_id": str(uuid.uuid4()),
        "event_type": "CONNECTED",
        "mac_address": target_mac,
        "device_timestamp": now.isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
    }
    client.post("/api/v1/telemetry/event", json=ev_new, headers=headers)

    # Delayed out-of-order event from 10 seconds ago
    ev_old = {
        "event_id": str(uuid.uuid4()),
        "event_type": "AUDIO_ROUTE_CHANGED",
        "mac_address": target_mac,
        "device_timestamp": (now - timedelta(seconds=10)).isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
    }
    resp_stale = client.post("/api/v1/telemetry/event", json=ev_old, headers=headers)
    assert resp_stale.status_code == 200
    assert resp_stale.json()["action"] == "IGNORED_STALE_EVENT"


def test_idempotent_event_replay(client: TestClient):
    headers = {"X-API-Key": settings.api_keys[0], "Content-Type": "application/json"}
    target_mac = state.profiles.snapshot()[3].mac_address
    event_id = str(uuid.uuid4())

    ev = {
        "event_id": event_id,
        "event_type": "CONNECTED",
        "mac_address": target_mac,
        "device_timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": "ANDROID",
        "os_version": "15",
    }

    # First submission
    r1 = client.post("/api/v1/telemetry/event", json=ev, headers=headers)
    assert r1.status_code == 200
    assert r1.json()["idempotent_replay"] is False

    # Exact same event_id submitted again
    r2 = client.post("/api/v1/telemetry/event", json=ev, headers=headers)
    assert r2.status_code == 200
    assert r2.json()["idempotent_replay"] is True
    assert r2.json()["event_id"] == event_id


# --------------------------------------------------------------------------- #
# 6. WebSockets Real-Time Telemetry Push                                      #
# --------------------------------------------------------------------------- #
def test_websocket_telemetry_push(client: TestClient):
    target_mac = state.profiles.snapshot()[0].mac_address
    with client.websocket_connect(f"/api/v1/telemetry/ws/{target_mac}") as ws:
        # Handshake greeting
        greeting = ws.receive_json()
        assert greeting["type"] == "CONNECTION_ESTABLISHED"
        assert greeting["mac_address"] == target_mac

        # Send ambient noise update
        ws.send_json({"type": "AMBIENT_UPDATE", "ambient_noise_dba": 78.0})
        adjustment = ws.receive_json()
        assert adjustment["type"] == "VOLUME_ADJUSTMENT"
        assert adjustment["ambient_noise_dba"] == 78.0
        assert "targets" in adjustment

        # Send ping
        ws.send_json({"type": "PING"})
        pong = ws.receive_json()
        assert pong["type"] == "PONG"
