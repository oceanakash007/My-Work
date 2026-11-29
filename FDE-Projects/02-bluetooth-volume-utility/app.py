"""
app.py -- Bluetooth Device Volume Fatigue Utility (Enterprise State-Machine Backend)
====================================================================================

A FastAPI + Pydantic v2 enterprise service that receives Bluetooth connection telemetry
from a phone-side agent (an Android ``BroadcastReceiver`` for
``ACTION_ACL_CONNECTED`` / ``BluetoothA2dp.ACTION_CONNECTION_STATE_CHANGED``,
or an iOS ``AVAudioSession.routeChangeNotification`` observer). It replies
with the exact per-stream volume configuration the agent should force for
that accessory.

Enterprise Features
-------------------
1. Distributed State & Horizontal Scaling (Redis with in-memory fallback for
   link states, 7-day WHO dose ledger via sorted sets, and SETNX idempotency).
2. Database Persistence Layer (SQLAlchemy + SQLite/Postgres for profiles and history).
3. Full Profile CRUD API (POST /profiles, GET /profiles/{mac}, PATCH /profiles/{mac}, DELETE).
4. Real-time WebSockets Telemetry Push (/api/v1/telemetry/ws/{mac}) for dynamic ambient compensation.
5. Asymmetric Ramping, Out-of-Order Guards, Debounce Suppression, and WHO Safety Modeling.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import re
import statistics
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from datetime import time as dtime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from db import DatabaseStorage
from distributed_state import DistributedStateManager, LinkStateRecord

BASE_DIR = Path(__file__).resolve().parent
STREAMS: tuple[str, str, str, str] = ("media", "notification", "in_call_voice", "system_alert")
MAC_RE = re.compile(r"^[0-9A-F]{12}$")


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BTVOL_", env_file=".env", extra="ignore")

    app_name: str = "Bluetooth Volume Automation Utility"
    app_version: str = "2.0.0"
    log_level: str = "INFO"
    profiles_path: Path = BASE_DIR / "bluetooth_device_profiles.json"
    database_url: str = Field(default="sqlite:///./bluetooth_profiles.db")
    redis_url: str | None = Field(default=None)
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-btvol-key-change-me"])
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    debounce_ms: int = Field(default=4000, ge=0, le=60_000)
    max_clock_skew_ms: int = Field(default=120_000, ge=0)
    stale_event_tolerance_ms: int = Field(default=500, ge=0)
    idempotency_cache_size: int = Field(default=50_000, ge=100)
    latency_window: int = Field(default=512, ge=16)

    absolute_max_spl_dba: float = Field(default=100.0, ge=70.0, le=120.0)
    who_reference_dba: float = 80.0
    who_reference_hours_per_week: float = 40.0
    exchange_rate_db: float = 3.0
    dose_warning_fraction: float = Field(default=0.8, gt=0, le=1)
    dose_exceeded_cap_dba: float = 75.0
    ambient_reference_dba: float = 55.0
    ambient_gain_slope: float = Field(default=0.5, ge=0, le=1)
    ambient_max_boost_db: float = Field(default=9.0, ge=0, le=20)
    call_media_duck_db: float = Field(default=12.0, ge=0, le=40)
    reject_unregistered: bool = False

    phone_speaker_defaults: dict[str, int] = Field(
        default_factory=lambda: {"media": 40, "notification": 50, "in_call_voice": 60, "system_alert": 50}
    )

    @field_validator("phone_speaker_defaults")
    @classmethod
    def _defaults_valid(cls, v: dict[str, int]) -> dict[str, int]:
        if set(v) != set(STREAMS):
            raise ValueError(f"phone_speaker_defaults must define exactly {STREAMS}")
        if any(not 0 <= p <= 100 for p in v.values()):
            raise ValueError("phone_speaker_defaults values must be 0..100")
        return v


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("btvol")


# =========================================================================== #
# Domain models (dataset & API)                                               #
# =========================================================================== #
class DeviceClass(str, Enum):
    CAR_AUDIO = "CAR_AUDIO"
    TRUE_WIRELESS_EARBUDS = "TRUE_WIRELESS_EARBUDS"
    OVER_EAR_HEADPHONES = "OVER_EAR_HEADPHONES"
    PARTY_SPEAKER = "PARTY_SPEAKER"
    SOUNDBAR = "SOUNDBAR"
    HEARING_AID_LE_AUDIO = "HEARING_AID_LE_AUDIO"
    MONO_CALL_HEADSET = "MONO_CALL_HEADSET"


class FrequencyTier(str, Enum):
    DAILY = "DAILY"
    WEEKLY = "WEEKLY"
    OCCASIONAL = "OCCASIONAL"
    DORMANT = "DORMANT"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Manufacturer(_Strict):
    vendor_name: str
    oui: str = Field(pattern=r"^[0-9A-F]{2}(:[0-9A-F]{2}){2}$")
    model: str
    firmware_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    bluetooth_core_version: Literal["4.2", "5.0", "5.1", "5.2", "5.3", "5.4", "6.0"]
    codecs: list[str] = Field(min_length=1)
    supports_absolute_volume: bool
    supports_le_audio: bool


class AcousticModel(_Strict):
    max_output_spl_dba: float = Field(ge=60, le=130)
    taper_exponent: float = Field(gt=0.5, le=4.0)
    personal_listening_device: bool
    max_safe_spl_dba: float = Field(ge=60, le=110)


class StreamBaseline(_Strict):
    level_percent: int = Field(ge=0, le=100)
    step: int = Field(ge=0, le=100)
    max_steps: int = Field(ge=1, le=100)
    gain_dbfs: float
    estimated_spl_dba: float

    @model_validator(mode="after")
    def _step_bounds(self) -> "StreamBaseline":
        if self.step > self.max_steps:
            raise ValueError("step exceeds max_steps")
        return self


class StreamBaselines(_Strict):
    media: StreamBaseline
    notification: StreamBaseline
    in_call_voice: StreamBaseline
    system_alert: StreamBaseline


class QuietHours(_Strict):
    enabled: bool
    start_local: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end_local: str = Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    media_cap_percent: int = Field(ge=0, le=100)


class Policy(_Strict):
    quiet_hours: QuietHours
    ambient_compensation_enabled: bool
    ramp_on_connect: bool
    user_locked: bool
    timezone: str

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown IANA timezone {v}") from exc
        return v


class ConnectionHistory(_Strict):
    first_paired_at: datetime
    last_connected_at: datetime
    total_connections: int = Field(ge=0)
    connections_last_30d: int = Field(ge=0)
    frequency_tier: FrequencyTier
    avg_session_minutes: float = Field(ge=0)
    est_weekly_listening_minutes: float = Field(ge=0)
    avg_rssi_dbm: int = Field(ge=-127, le=20)
    last_disconnect_reason: str
    history_token: str = Field(pattern=r"^bth_[0-9a-f]{32}$")


class DeviceProfile(_Strict):
    profile_id: str = Field(pattern=r"^bvp_[0-9a-f]{16}$")
    mac_address: str = Field(pattern=r"^[0-9A-F]{2}(:[0-9A-F]{2}){5}$")
    owner_user_id: str
    custom_device_name: str = Field(min_length=1, max_length=64)
    manufacturer: Manufacturer
    device_class: DeviceClass
    acoustic_model: AcousticModel
    stream_baselines: StreamBaselines
    policy: Policy
    connection_history: ConnectionHistory
    profile_version: int = Field(ge=1)
    updated_at: datetime


# CRUD DTOs
class CreateDeviceProfileRequest(_Strict):
    mac_address: str = Field(min_length=12, max_length=17)
    owner_user_id: str = Field(min_length=2, max_length=64)
    custom_device_name: str = Field(min_length=1, max_length=64)
    manufacturer: Manufacturer
    device_class: DeviceClass
    acoustic_model: AcousticModel
    stream_baselines: StreamBaselines
    policy: Policy
    profile_id: str | None = None

    @field_validator("mac_address")
    @classmethod
    def _normalise_mac(cls, v: str) -> str:
        compact = re.sub(r"[:\-.\s]", "", v).upper()
        if not MAC_RE.match(compact):
            raise ValueError("mac_address must be 12 hex digits")
        if compact in ("000000000000", "FFFFFFFFFFFF"):
            raise ValueError("null and broadcast MAC addresses are not valid")
        if int(compact[:2], 16) & 0x01:
            raise ValueError("multicast MAC addresses are not valid")
        return ":".join(compact[i:i + 2] for i in range(0, 12, 2))


class UpdateBaselineLevel(_Strict):
    level_percent: int = Field(ge=0, le=100)


class UpdateStreamBaselines(_Strict):
    media: UpdateBaselineLevel | None = None
    notification: UpdateBaselineLevel | None = None
    in_call_voice: UpdateBaselineLevel | None = None
    system_alert: UpdateBaselineLevel | None = None


class UpdateQuietHours(_Strict):
    enabled: bool | None = None
    start_local: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end_local: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    media_cap_percent: int | None = Field(default=None, ge=0, le=100)


class UpdatePolicy(_Strict):
    quiet_hours: UpdateQuietHours | None = None
    ambient_compensation_enabled: bool | None = None
    ramp_on_connect: bool | None = None
    user_locked: bool | None = None
    timezone: str | None = None

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str | None) -> str | None:
        if v is None:
            return None
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown IANA timezone {v}") from exc
        return v


class UpdateDeviceProfileRequest(_Strict):
    custom_device_name: str | None = Field(default=None, min_length=1, max_length=64)
    stream_baselines: UpdateStreamBaselines | None = None
    policy: UpdatePolicy | None = None
    acoustic_model: AcousticModel | None = None


# =========================================================================== #
# API schemas                                                                 #
# =========================================================================== #
class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class PaginationMeta(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_previous: bool


class ProfilesPage(BaseModel):
    data: list[DeviceProfile]
    pagination: PaginationMeta
    filters_applied: dict[str, Any]


class EventType(str, Enum):
    CONNECTED = "CONNECTED"
    RECONNECTED = "RECONNECTED"
    DISCONNECTED = "DISCONNECTED"
    AUDIO_ROUTE_CHANGED = "AUDIO_ROUTE_CHANGED"
    CALL_STARTED = "CALL_STARTED"
    CALL_ENDED = "CALL_ENDED"


class StreamLevels(_Strict):
    media: int | None = Field(default=None, ge=0, le=100)
    notification: int | None = Field(default=None, ge=0, le=100)
    in_call_voice: int | None = Field(default=None, ge=0, le=100)
    system_alert: int | None = Field(default=None, ge=0, le=100)


class ExposureSample(_Strict):
    minutes: float = Field(gt=0, le=24 * 60)
    avg_media_percent: int = Field(ge=0, le=100)


class TelemetryEvent(_Strict):
    event_id: uuid.UUID
    event_type: EventType
    mac_address: str = Field(min_length=12, max_length=17)
    user_id: str | None = Field(default=None, min_length=3, max_length=64)
    device_timestamp: datetime
    platform: Literal["ANDROID", "IOS"]
    os_version: str = Field(min_length=1, max_length=32)
    agent_version: str = Field(default="1.0.0", max_length=32)
    current_levels: StreamLevels | None = None
    ambient_noise_dba: float | None = Field(default=None, ge=20, le=130)
    active_call: bool = False
    exposure_since_last_event: list[ExposureSample] = Field(default_factory=list, max_length=96)
    rssi_dbm: int | None = Field(default=None, ge=-127, le=20)
    accessory_battery_percent: int | None = Field(default=None, ge=0, le=100)
    hci_to_agent_latency_ms: float | None = Field(default=None, ge=0, le=60_000)
    disconnect_reason: str | None = Field(default=None, max_length=48)

    @field_validator("mac_address")
    @classmethod
    def _normalise_mac(cls, v: str) -> str:
        compact = re.sub(r"[:\-.\s]", "", v).upper()
        if not MAC_RE.match(compact):
            raise ValueError("mac_address must be 12 hex digits (separators ':', '-', '.' allowed)")
        if compact in ("000000000000", "FFFFFFFFFFFF"):
            raise ValueError("null and broadcast MAC addresses are not valid accessories")
        if int(compact[:2], 16) & 0x01:
            raise ValueError("multicast MAC addresses are not valid accessories")
        return ":".join(compact[i:i + 2] for i in range(0, 12, 2))

    @field_validator("device_timestamp")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("device_timestamp must include a timezone offset")
        return v.astimezone(timezone.utc)


class EventAction(str, Enum):
    APPLY_VOLUME = "APPLY_VOLUME"
    RESTORE_PHONE_DEFAULTS = "RESTORE_PHONE_DEFAULTS"
    SUPPRESSED_DEBOUNCE = "SUPPRESSED_DEBOUNCE"
    IGNORED_STALE_EVENT = "IGNORED_STALE_EVENT"
    USER_LOCKED_NO_CHANGE = "USER_LOCKED_NO_CHANGE"


class StreamTarget(BaseModel):
    percent: int
    step: int
    max_steps: int
    ios_scalar: float
    gain_dbfs: float
    estimated_spl_dba: float | None
    delta_from_current_percent: int | None
    adjustments: list[str]


class RampPlan(BaseModel):
    enabled: bool
    from_percent: int | None
    to_percent: int
    steps: int
    step_interval_ms: int
    duration_ms: int


class ExposureStatus(BaseModel):
    weekly_dose_percent: float
    risk_level: Literal["LOW", "MODERATE", "HIGH", "EXCEEDED", "NOT_APPLICABLE"]
    target_media_spl_dba: float | None
    allowed_minutes_at_target_this_week: float | None


class LatencyDiagnostics(BaseModel):
    server_received_at: datetime
    device_to_ingest_ms: float | None
    clock_skew_detected: bool
    hci_to_agent_latency_ms: float | None
    processing_ms: float
    end_to_end_ms: float | None
    device_p50_ms: float | None
    device_p95_ms: float | None
    samples: int


class EventResult(BaseModel):
    event_id: uuid.UUID
    idempotent_replay: bool
    mac_address: str
    profile_match: Literal["REGISTERED", "UNREGISTERED_FALLBACK"]
    profile_id: str | None
    profile_version: int | None
    device_class: str
    device_name: str | None
    link_state: Literal["CONNECTED", "DISCONNECTED"]
    action: EventAction
    apply_mode: Literal["AVRCP_ABSOLUTE_VOLUME", "PHONE_STREAM_GAIN", "NONE"]
    targets: dict[str, StreamTarget]
    ramp: RampPlan
    exposure: ExposureStatus
    decision_trace: list[str]
    diagnostics: LatencyDiagnostics


# =========================================================================== #
# Acoustic math                                                               #
# =========================================================================== #
def gain_db(percent: float, exponent: float) -> float:
    if percent <= 0:
        return -96.0
    return 20.0 * exponent * math.log10(min(percent, 100.0) / 100.0)


def percent_for_spl(spl: float, max_spl: float, exponent: float) -> float:
    if spl >= max_spl:
        return 100.0
    p = 100.0 * 10 ** ((spl - max_spl) / (20.0 * exponent))
    return max(0.0, min(100.0, p))


def quantise(percent: float, max_steps: int, floor_one: bool) -> tuple[int, int]:
    """Snap to the platform step grid, rounding *down* so safety caps are never exceeded."""
    step = int(math.floor(percent / 100.0 * max_steps + 1e-9))
    if floor_one and percent > 0 and step == 0:
        step = 1
    step = max(0, min(max_steps, step))
    return int(round(step / max_steps * 100)), step


def allowed_minutes(spl: float) -> float:
    """Weekly allowance at a level: 40 h × 2^((80 − L)/3)."""
    hours = settings.who_reference_hours_per_week * 2 ** ((settings.who_reference_dba - spl) / settings.exchange_rate_db)
    return hours * 60.0


def in_quiet_hours(local: datetime, start: str, end: str) -> bool:
    s = dtime(int(start[:2]), int(start[3:]))
    e = dtime(int(end[:2]), int(end[3:]))
    t = local.time()
    if s == e:
        return False
    if s < e:
        return s <= t < e
    return t >= s or t < e  # window wraps midnight


def frequency_tier(conn_30d: int) -> FrequencyTier:
    if conn_30d >= 20:
        return FrequencyTier.DAILY
    if conn_30d >= 4:
        return FrequencyTier.WEEKLY
    if conn_30d >= 1:
        return FrequencyTier.OCCASIONAL
    return FrequencyTier.DORMANT


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# =========================================================================== #
# Persistent Profile Store                                                    #
# =========================================================================== #
class ProfileStore:
    SORTS = {
        "mac_address": lambda p: p.mac_address,
        "custom_device_name": lambda p: (p.custom_device_name.lower(), p.mac_address),
        "last_connected_at": lambda p: (p.connection_history.last_connected_at, p.mac_address),
        "connections_last_30d": lambda p: (p.connection_history.connections_last_30d, p.mac_address),
        "total_connections": lambda p: (p.connection_history.total_connections, p.mac_address),
    }

    def __init__(self, profiles: list[DeviceProfile], storage: DatabaseStorage) -> None:
        self._storage = storage
        self._lock = threading.RLock()
        self._by_mac: dict[str, DeviceProfile] = {}
        for p in profiles:
            self._by_mac[p.mac_address] = p

    @classmethod
    def initialize(cls, storage: DatabaseStorage, json_path: Path) -> "ProfileStore":
        db_count = storage.count()
        if db_count == 0:
            logger.info("Database empty, bootstrapping from %s", json_path)
            if not json_path.exists():
                logger.warning("Profiles JSON file missing -- generating synthetic dataset")
                import dataset_generator

                payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT,
                                                          dataset_generator.DEFAULT_SEED,
                                                          utcnow().replace(microsecond=0))
                dataset_generator.write_atomic(str(json_path), payload)
            raw = json.loads(json_path.read_text(encoding="utf-8"))
            profiles_raw = raw.get("profiles", [])
            storage.seed_from_profiles(profiles_raw)

        loaded_raw = storage.load_all()
        profiles = [DeviceProfile.model_validate(p) for p in loaded_raw]
        return cls(profiles, storage)

    def get(self, mac: str) -> DeviceProfile | None:
        with self._lock:
            return self._by_mac.get(mac)

    def snapshot(self) -> list[DeviceProfile]:
        with self._lock:
            return list(self._by_mac.values())

    def __len__(self) -> int:
        return len(self._by_mac)

    def save_profile(self, profile: DeviceProfile) -> None:
        with self._lock:
            self._by_mac[profile.mac_address] = profile
            self._storage.upsert_profile(profile.model_dump(mode="json"))

    def delete(self, mac: str) -> bool:
        with self._lock:
            self._by_mac.pop(mac, None)
            return self._storage.delete_profile(mac)

    def record_connection(self, mac: str, at: datetime, rssi: int | None) -> DeviceProfile | None:
        with self._lock:
            p = self._by_mac.get(mac)
            if p is None:
                return None
            h = p.connection_history
            n30 = h.connections_last_30d + 1
            rssi_avg = h.avg_rssi_dbm if rssi is None else int(round(h.avg_rssi_dbm * 0.9 + rssi * 0.1))
            new_h = h.model_copy(update={
                "last_connected_at": max(h.last_connected_at, at),
                "total_connections": h.total_connections + 1,
                "connections_last_30d": n30,
                "frequency_tier": frequency_tier(n30),
                "avg_rssi_dbm": rssi_avg,
            })
            updated = p.model_copy(update={"connection_history": new_h, "updated_at": at})
            self._by_mac[mac] = updated
            self._storage.upsert_profile(updated.model_dump(mode="json"))
            return updated

    def record_disconnect(self, mac: str, at: datetime, reason: str | None) -> None:
        with self._lock:
            p = self._by_mac.get(mac)
            if p is None:
                return
            new_h = p.connection_history.model_copy(
                update={"last_disconnect_reason": (reason or "UNSPECIFIED").upper()[:48]}
            )
            updated = p.model_copy(update={"connection_history": new_h, "updated_at": at})
            self._by_mac[mac] = updated
            self._storage.upsert_profile(updated.model_dump(mode="json"))


# =========================================================================== #
# Decision Engine                                                             #
# =========================================================================== #
FALLBACK_ACOUSTIC = AcousticModel(max_output_spl_dba=100.0, taper_exponent=2.0,
                                  personal_listening_device=True, max_safe_spl_dba=85.0)
FALLBACK_LEVELS = {"media": 30, "notification": 30, "in_call_voice": 50, "system_alert": 30}
STEP_GRID = {"media": 15, "notification": 7, "in_call_voice": 5, "system_alert": 7}


class VolumeDecisionEngine:
    def __init__(self, profiles: ProfileStore, state_manager: DistributedStateManager) -> None:
        self.profiles = profiles
        self.state_manager = state_manager

    @staticmethod
    def _risk(dose_fraction: float, personal: bool) -> str:
        if not personal:
            return "NOT_APPLICABLE"
        if dose_fraction >= 1.0:
            return "EXCEEDED"
        if dose_fraction >= settings.dose_warning_fraction:
            return "HIGH"
        if dose_fraction >= 0.5:
            return "MODERATE"
        return "LOW"

    def compute(
        self,
        event: TelemetryEvent,
        profile: DeviceProfile | None,
        now: datetime,
        trace: list[str],
    ) -> tuple[dict[str, StreamTarget], ExposureStatus, str]:
        acoustic = profile.acoustic_model if profile else FALLBACK_ACOUSTIC
        max_spl, exp = acoustic.max_output_spl_dba, acoustic.taper_exponent
        device_class = profile.device_class if profile else None
        baselines: dict[str, tuple[int, int]] = {}
        for s in STREAMS:
            if profile:
                b: StreamBaseline = getattr(profile.stream_baselines, s)
                baselines[s] = (b.level_percent, b.max_steps)
            else:
                baselines[s] = (FALLBACK_LEVELS[s], STEP_GRID[s])

        target_spl: dict[str, float] = {s: max_spl + gain_db(baselines[s][0], exp) for s in STREAMS}
        notes: dict[str, list[str]] = {s: ["BASELINE"] for s in STREAMS}

        # 1. Ambient compensation (media + voice), linear in dB above the reference.
        compensation_on = profile.policy.ambient_compensation_enabled if profile else False
        if compensation_on and event.ambient_noise_dba is not None:
            reference = settings.ambient_reference_dba + (5.0 if device_class == DeviceClass.CAR_AUDIO else 0.0)
            boost = max(0.0, min(settings.ambient_max_boost_db,
                                 settings.ambient_gain_slope * (event.ambient_noise_dba - reference)))
            if boost > 0:
                for s in ("media", "in_call_voice"):
                    target_spl[s] += boost
                    notes[s].append(f"AMBIENT_BOOST_+{boost:.1f}dB")
                trace.append(f"ambient {event.ambient_noise_dba:.1f} dBA vs ref {reference:.1f} -> +{boost:.1f} dB")

        # 2. Active call: duck media so voice dominates.
        if event.active_call or event.event_type == EventType.CALL_STARTED:
            target_spl["media"] -= settings.call_media_duck_db
            notes["media"].append(f"CALL_DUCK_-{settings.call_media_duck_db:.0f}dB")
            trace.append("active call -> media ducked")

        # 3. Quiet hours in the owner's local time.
        if profile and profile.policy.quiet_hours.enabled:
            local = now.astimezone(ZoneInfo(profile.policy.timezone))
            qh = profile.policy.quiet_hours
            if in_quiet_hours(local, qh.start_local, qh.end_local):
                cap_spl = max_spl + gain_db(qh.media_cap_percent, exp)
                for s in ("media", "notification", "system_alert"):
                    if target_spl[s] > cap_spl:
                        target_spl[s] = cap_spl
                        notes[s].append(f"QUIET_HOURS_CAP_{qh.media_cap_percent}%")
                trace.append(f"quiet hours active ({qh.start_local}-{qh.end_local} {profile.policy.timezone}, "
                             f"local {local.strftime('%H:%M')})")

        # 4. Car coupling: navigation/system prompts must stay intelligible over music.
        if device_class == DeviceClass.CAR_AUDIO:
            floor = target_spl["media"] - 6.0
            if target_spl["system_alert"] < floor:
                target_spl["system_alert"] = floor
                notes["system_alert"].append("CAR_NAV_FLOOR_MEDIA_-6dB")
            if target_spl["notification"] > target_spl["media"]:
                target_spl["notification"] = target_spl["media"]
                notes["notification"].append("CAR_NOTIFICATION_CEILING_MEDIA")

        # 5. Hearing-safety ceilings (applied last).
        personal = acoustic.personal_listening_device
        dose_fraction = self.state_manager.get_weekly_dose(event.mac_address, now)
        ceiling = min(acoustic.max_safe_spl_dba, settings.absolute_max_spl_dba)
        risk = self._risk(dose_fraction, personal)
        if personal and risk == "EXCEEDED":
            ceiling = min(ceiling, settings.dose_exceeded_cap_dba)
            trace.append(f"weekly dose {dose_fraction * 100:.0f}% >= 100% -> ceiling {ceiling:.1f} dBA")
        elif personal and risk == "HIGH":
            ceiling -= settings.exchange_rate_db
            trace.append(f"weekly dose {dose_fraction * 100:.0f}% -> ceiling lowered 3 dB to {ceiling:.1f} dBA")
        for s in STREAMS:
            if target_spl[s] > ceiling:
                target_spl[s] = ceiling
                notes[s].append(f"SAFETY_CEILING_{ceiling:.1f}dBA")

        # 6. Back to percent/steps.
        current = event.current_levels
        targets: dict[str, StreamTarget] = {}
        for s in STREAMS:
            raw_pct = percent_for_spl(target_spl[s], max_spl, exp)
            max_steps = baselines[s][1]
            pct, step = quantise(raw_pct, max_steps, floor_one=(s != "media"))
            g = gain_db(pct, exp)
            cur = getattr(current, s) if current else None
            targets[s] = StreamTarget(
                percent=pct,
                step=step,
                max_steps=max_steps,
                ios_scalar=round(pct / 100.0, 4),
                gain_dbfs=round(g, 2),
                estimated_spl_dba=round(max_spl + g, 1) if pct > 0 else None,
                delta_from_current_percent=(pct - cur) if cur is not None else None,
                adjustments=notes[s],
            )

        media_spl = targets["media"].estimated_spl_dba
        exposure = ExposureStatus(
            weekly_dose_percent=round(dose_fraction * 100, 1),
            risk_level=risk,  # type: ignore[arg-type]
            target_media_spl_dba=media_spl,
            allowed_minutes_at_target_this_week=(
                round(max(0.0, (1.0 - dose_fraction)) * allowed_minutes(media_spl), 1)
                if personal and media_spl is not None else None
            ),
        )
        apply_mode = "AVRCP_ABSOLUTE_VOLUME" if (profile and profile.manufacturer.supports_absolute_volume) \
            else "PHONE_STREAM_GAIN"
        return targets, exposure, apply_mode

    @staticmethod
    def ramp(targets: dict[str, StreamTarget], current: StreamLevels | None, enabled: bool) -> RampPlan:
        media = targets["media"]
        start = current.media if current and current.media is not None else None
        if not enabled:
            return RampPlan(enabled=False, from_percent=start, to_percent=media.percent, steps=0,
                            step_interval_ms=0, duration_ms=0)
        origin = start if start is not None else 0
        delta_steps = abs(round((media.percent - origin) / 100 * media.max_steps))
        if delta_steps == 0:
            return RampPlan(enabled=False, from_percent=start, to_percent=media.percent, steps=0,
                            step_interval_ms=0, duration_ms=0)
        interval = 80 if media.percent > origin else 30
        return RampPlan(enabled=True, from_percent=origin, to_percent=media.percent, steps=delta_steps,
                        step_interval_ms=interval, duration_ms=min(2000, delta_steps * interval))


def phone_defaults() -> dict[str, StreamTarget]:
    out = {}
    for s in STREAMS:
        pct, step = quantise(settings.phone_speaker_defaults[s], STEP_GRID[s], floor_one=(s != "media"))
        out[s] = StreamTarget(percent=pct, step=step, max_steps=STEP_GRID[s], ios_scalar=round(pct / 100, 4),
                              gain_dbfs=round(gain_db(pct, 2.0), 2), estimated_spl_dba=None,
                              delta_from_current_percent=None, adjustments=["PHONE_SPEAKER_DEFAULT"])
    return out


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 2)
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 2)


# =========================================================================== #
# Security & Rate Limiting                                                    #
# =========================================================================== #
class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._w: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        with self._lock:
            w, c = self._w.get(key, (window, 0))
            if w != window:
                w, c = window, 0
            c += 1
            self._w[key] = (w, c)
            if len(self._w) > 50_000:
                self._w = {k: v for k, v in self._w.items() if v[0] == window}
        if c > self.per_minute:
            raise HTTPException(429, detail={"code": "RATE_LIMITED", "message": "Too many requests."})


rate_limiter = RateLimiter(settings.rate_limit_per_minute)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> None:
    if settings.require_api_key:
        if not x_api_key:
            raise HTTPException(401, detail={"code": "API_KEY_MISSING", "message": "X-API-Key header is required."})
        if not any(hmac.compare_digest(x_api_key, k) for k in settings.api_keys):
            raise HTTPException(401, detail={"code": "API_KEY_INVALID", "message": "API key is not recognised."})
    ident = x_api_key or (request.client.host if request.client else "anon")
    rate_limiter.hit(hashlib.sha256(ident.encode()).hexdigest()[:16])


# =========================================================================== #
# Lifecycle & Global State                                                    #
# =========================================================================== #
class AppState:
    storage: DatabaseStorage
    state_manager: DistributedStateManager
    profiles: ProfileStore
    engine: VolumeDecisionEngine
    started_at: datetime
    events_processed: int = 0


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.storage = DatabaseStorage(settings.database_url)
    state.state_manager = DistributedStateManager(
        redis_url=settings.redis_url,
        latency_window=settings.latency_window,
        idem_capacity=settings.idempotency_cache_size,
    )
    state.profiles = ProfileStore.initialize(state.storage, settings.profiles_path)
    state.engine = VolumeDecisionEngine(state.profiles, state.state_manager)
    state.started_at = utcnow()

    # Seed dose ledger from historical listening
    for p in state.profiles.snapshot():
        if p.acoustic_model.personal_listening_device and p.connection_history.est_weekly_listening_minutes > 0:
            spl = p.stream_baselines.media.estimated_spl_dba
            frac = p.connection_history.est_weekly_listening_minutes / allowed_minutes(spl)
            state.state_manager.add_dose(p.mac_address, state.started_at - timedelta(days=3), frac)

    if settings.require_api_key and "dev-btvol-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set BTVOL_API_KEYS in production.")
    logger.info("Bluetooth Volume Engine ready. Loaded %d device profiles.", len(state.profiles))
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-Ms"] = f"{ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers.setdefault("Cache-Control", "no-store")
    logger.info("%s %s -> %s %.2fms rid=%s", request.method, request.url.path, response.status_code, ms, rid)
    return response


def _error(request: Request, code_status: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details,
                                         request_id=getattr(request.state, "request_id", None)))
    return JSONResponse(status_code=code_status, content=body.model_dump(mode="json"))


@app.exception_handler(StarletteHTTPException)
async def http_exc(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict):
        return _error(request, exc.status_code, exc.detail.get("code", "HTTP_ERROR"),
                      exc.detail.get("message", ""), exc.detail.get("details"))
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return _error(request, exc.status_code, code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exc(request: Request, exc: RequestValidationError) -> JSONResponse:
    details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return _error(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
    return _error(request, 500, "INTERNAL_ERROR", "An unexpected error occurred.")


# =========================================================================== #
# Routes: Web Application Dashboard & Health                                  #
# =========================================================================== #
STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", tags=["web"], response_class=FileResponse)
def index_web_app():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(404, detail="Web application dashboard not found")
    return FileResponse(index_file)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    lat = list(state.state_manager.global_latencies)
    return {
        "status": "ok",
        "version": settings.app_version,
        "profiles": len(state.profiles),
        "events_processed": state.events_processed,
        "distributed_state": state.state_manager.status_summary(),
        "database_persistence": {
            "url": settings.database_url.split("?")[0],
            "records": state.storage.count(),
        },
        "pipeline_latency_ms": {"p50": percentile(lat, 50), "p95": percentile(lat, 95), "samples": len(lat)},
        "uptime_seconds": int((utcnow() - state.started_at).total_seconds()),
    }


# =========================================================================== #
# Routes: Profiles CRUD                                                       #
# =========================================================================== #
@app.get("/api/v1/profiles", response_model=ProfilesPage, tags=["profiles"])
def list_profiles(
    _: Annotated[None, Depends(require_api_key)],
    device_class: Annotated[list[DeviceClass] | None, Query()] = None,
    frequency_tier_filter: Annotated[list[FrequencyTier] | None, Query(alias="frequency_tier")] = None,
    vendor: Annotated[str | None, Query(max_length=64)] = None,
    owner_user_id: Annotated[str | None, Query(max_length=64)] = None,
    min_connections_30d: Annotated[int | None, Query(ge=0)] = None,
    max_connections_30d: Annotated[int | None, Query(ge=0)] = None,
    connected_since: Annotated[datetime | None, Query()] = None,
    supports_absolute_volume: Annotated[bool | None, Query()] = None,
    q: Annotated[str | None, Query(min_length=2, max_length=64)] = None,
    sort_by: Annotated[Literal["mac_address", "custom_device_name", "last_connected_at",
                               "connections_last_30d", "total_connections"], Query()] = "last_connected_at",
    order: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> ProfilesPage:
    if min_connections_30d is not None and max_connections_30d is not None \
            and min_connections_30d > max_connections_30d:
        raise HTTPException(422, detail={"code": "INVALID_RANGE",
                                         "message": "min_connections_30d must be <= max_connections_30d"})
    if connected_since is not None and connected_since.tzinfo is None:
        connected_since = connected_since.replace(tzinfo=timezone.utc)
    classes = set(device_class) if device_class else None
    tiers = set(frequency_tier_filter) if frequency_tier_filter else None
    vendor_l = vendor.lower() if vendor else None
    q_l = q.lower() if q else None
    rows: list[DeviceProfile] = []
    for p in state.profiles.snapshot():
        h = p.connection_history
        if classes and p.device_class not in classes:
            continue
        if tiers and h.frequency_tier not in tiers:
            continue
        if vendor_l and p.manufacturer.vendor_name.lower() != vendor_l:
            continue
        if owner_user_id and p.owner_user_id != owner_user_id:
            continue
        if min_connections_30d is not None and h.connections_last_30d < min_connections_30d:
            continue
        if max_connections_30d is not None and h.connections_last_30d > max_connections_30d:
            continue
        if connected_since is not None and h.last_connected_at < connected_since:
            continue
        if supports_absolute_volume is not None and p.manufacturer.supports_absolute_volume != supports_absolute_volume:
            continue
        if q_l and q_l not in f"{p.custom_device_name} {p.manufacturer.model} {p.mac_address}".lower():
            continue
        rows.append(p)
    rows.sort(key=ProfileStore.SORTS[sort_by], reverse=(order == "desc"))
    total = len(rows)
    start = (page - 1) * page_size
    return ProfilesPage(
        data=rows[start:start + page_size],
        pagination=PaginationMeta(page=page, page_size=page_size, total_items=total,
                                  total_pages=math.ceil(total / page_size) if total else 0,
                                  has_next=start + page_size < total, has_previous=page > 1 and total > 0),
        filters_applied={
            "device_class": sorted(c.value for c in classes) if classes else None,
            "frequency_tier": sorted(t.value for t in tiers) if tiers else None,
            "vendor": vendor, "owner_user_id": owner_user_id, "min_connections_30d": min_connections_30d,
            "max_connections_30d": max_connections_30d,
            "connected_since": connected_since.isoformat() if connected_since else None,
            "supports_absolute_volume": supports_absolute_volume, "q": q, "sort_by": sort_by, "order": order,
        },
    )


@app.post("/api/v1/profiles", response_model=DeviceProfile, status_code=status.HTTP_201_CREATED, tags=["profiles"])
def create_profile(
    req: CreateDeviceProfileRequest,
    _: Annotated[None, Depends(require_api_key)],
) -> DeviceProfile:
    existing = state.profiles.get(req.mac_address)
    if existing:
        raise HTTPException(status.HTTP_409_CONFLICT, detail={
            "code": "PROFILE_ALREADY_EXISTS",
            "message": f"Profile for MAC {req.mac_address} already exists.",
        })

    now = utcnow()
    profile_id = req.profile_id or f"bvp_{uuid.uuid4().hex[:16]}"
    conn_hist = ConnectionHistory(
        first_paired_at=now,
        last_connected_at=now,
        total_connections=0,
        connections_last_30d=0,
        frequency_tier=FrequencyTier.OCCASIONAL,
        avg_session_minutes=30.0,
        est_weekly_listening_minutes=120.0,
        avg_rssi_dbm=-65,
        last_disconnect_reason="NONE",
        history_token=f"bth_{uuid.uuid4().hex}",
    )

    new_profile = DeviceProfile(
        profile_id=profile_id,
        mac_address=req.mac_address,
        owner_user_id=req.owner_user_id,
        custom_device_name=req.custom_device_name,
        manufacturer=req.manufacturer,
        device_class=req.device_class,
        acoustic_model=req.acoustic_model,
        stream_baselines=req.stream_baselines,
        policy=req.policy,
        connection_history=conn_hist,
        profile_version=1,
        updated_at=now,
    )
    state.profiles.save_profile(new_profile)
    logger.info("Created new Bluetooth accessory profile for MAC %s (%s)", req.mac_address, req.custom_device_name)
    return new_profile


@app.get("/api/v1/profiles/{mac}", response_model=DeviceProfile, tags=["profiles"])
def get_profile(
    mac: str,
    _: Annotated[None, Depends(require_api_key)],
) -> DeviceProfile:
    norm_mac = TelemetryEvent._normalise_mac(mac)
    p = state.profiles.get(norm_mac)
    if not p:
        raise HTTPException(404, detail={"code": "PROFILE_NOT_FOUND", "message": f"No profile for MAC {norm_mac}"})
    return p


@app.patch("/api/v1/profiles/{mac}", response_model=DeviceProfile, tags=["profiles"])
def update_profile(
    mac: str,
    patch: UpdateDeviceProfileRequest,
    _: Annotated[None, Depends(require_api_key)],
) -> DeviceProfile:
    norm_mac = TelemetryEvent._normalise_mac(mac)
    profile = state.profiles.get(norm_mac)
    if not profile:
        raise HTTPException(404, detail={"code": "PROFILE_NOT_FOUND", "message": f"No profile for MAC {norm_mac}"})

    now = utcnow()
    custom_name = patch.custom_device_name or profile.custom_device_name
    acoustic = patch.acoustic_model or profile.acoustic_model

    # Update baselines
    current_baselines = profile.stream_baselines
    if patch.stream_baselines:
        updates = {}
        for s in STREAMS:
            base_update = getattr(patch.stream_baselines, s)
            current_s: StreamBaseline = getattr(current_baselines, s)
            if base_update is not None:
                new_pct = base_update.level_percent
                pct, step = quantise(new_pct, current_s.max_steps, floor_one=(s != "media"))
                g = gain_db(pct, acoustic.taper_exponent)
                updates[s] = StreamBaseline(
                    level_percent=pct,
                    step=step,
                    max_steps=current_s.max_steps,
                    gain_dbfs=round(g, 2),
                    estimated_spl_dba=round(acoustic.max_output_spl_dba + g, 1),
                )
            else:
                updates[s] = current_s
        new_baselines = StreamBaselines(**updates)
    else:
        new_baselines = current_baselines

    # Update policy
    current_policy = profile.policy
    if patch.policy:
        cur_qh = current_policy.quiet_hours
        p_qh = patch.policy.quiet_hours
        new_qh = QuietHours(
            enabled=p_qh.enabled if p_qh and p_qh.enabled is not None else cur_qh.enabled,
            start_local=p_qh.start_local if p_qh and p_qh.start_local else cur_qh.start_local,
            end_local=p_qh.end_local if p_qh and p_qh.end_local else cur_qh.end_local,
            media_cap_percent=p_qh.media_cap_percent if p_qh and p_qh.media_cap_percent is not None else cur_qh.media_cap_percent,
        )
        new_policy = Policy(
            quiet_hours=new_qh,
            ambient_compensation_enabled=(patch.policy.ambient_compensation_enabled
                                          if patch.policy.ambient_compensation_enabled is not None
                                          else current_policy.ambient_compensation_enabled),
            ramp_on_connect=(patch.policy.ramp_on_connect
                             if patch.policy.ramp_on_connect is not None
                             else current_policy.ramp_on_connect),
            user_locked=(patch.policy.user_locked
                         if patch.policy.user_locked is not None
                         else current_policy.user_locked),
            timezone=patch.policy.timezone if patch.policy.timezone else current_policy.timezone,
        )
    else:
        new_policy = current_policy

    updated = profile.model_copy(update={
        "custom_device_name": custom_name,
        "acoustic_model": acoustic,
        "stream_baselines": new_baselines,
        "policy": new_policy,
        "profile_version": profile.profile_version + 1,
        "updated_at": now,
    })
    state.profiles.save_profile(updated)
    logger.info("Updated profile for %s (version %d)", norm_mac, updated.profile_version)
    return updated


@app.delete("/api/v1/profiles/{mac}", tags=["profiles"])
def delete_profile(
    mac: str,
    _: Annotated[None, Depends(require_api_key)],
) -> dict[str, Any]:
    norm_mac = TelemetryEvent._normalise_mac(mac)
    p = state.profiles.get(norm_mac)
    if not p:
        raise HTTPException(404, detail={"code": "PROFILE_NOT_FOUND", "message": f"No profile for MAC {norm_mac}"})
    state.profiles.delete(norm_mac)
    return {"deleted": True, "mac_address": norm_mac, "profile_id": p.profile_id}


# =========================================================================== #
# Routes: Telemetry Ingest & Link Events                                      #
# =========================================================================== #
@app.post("/api/v1/telemetry/event", response_model=EventResult, tags=["telemetry"])
def process_event(event: TelemetryEvent, _: Annotated[None, Depends(require_api_key)]) -> EventResult:
    t0 = time.perf_counter()
    received = utcnow()

    # Idempotency check via DistributedStateManager
    cached_dict = state.state_manager.get_idempotent_result(event.event_id)
    if cached_dict is not None:
        cached = EventResult.model_validate(cached_dict)
        return cached.model_copy(update={"idempotent_replay": True})

    profile = state.profiles.get(event.mac_address)
    if profile is None and settings.reject_unregistered:
        raise HTTPException(404, detail={"code": "PROFILE_NOT_FOUND",
                                         "message": f"No profile registered for {event.mac_address}"})
    if profile is not None and event.user_id is not None and event.user_id != profile.owner_user_id:
        raise HTTPException(403, detail={"code": "PROFILE_OWNERSHIP_MISMATCH",
                                         "message": "This accessory profile belongs to a different user."})

    # Latency accounting with clock-skew guard
    skew_ms = (received - event.device_timestamp).total_seconds() * 1000
    clock_skew = skew_ms < -2000 or skew_ms > settings.max_clock_skew_ms
    device_to_ingest = None if clock_skew else round(max(0.0, skew_ms), 2)

    trace: list[str] = [f"event {event.event_type.value} from {event.platform} {event.os_version}"]
    if profile is None:
        trace.append("no registered profile -> conservative fallback (registration recommended)")
    eval_time = received if clock_skew else event.device_timestamp

    link = state.state_manager.get_link_state(event.mac_address)

    # Hearing dose accounting
    acoustic = profile.acoustic_model if profile else FALLBACK_ACOUSTIC
    for sample in event.exposure_since_last_event:
        spl = acoustic.max_output_spl_dba + gain_db(sample.avg_media_percent, acoustic.taper_exponent)
        state.state_manager.add_dose(event.mac_address, eval_time, sample.minutes / allowed_minutes(spl))

    # Out-of-order event check
    tolerance = timedelta(milliseconds=settings.stale_event_tolerance_ms)
    if link.last_event_device_ts is not None and event.device_timestamp + tolerance < link.last_event_device_ts:
        trace.append("event older than last processed event for this device -> ignored")
        action = EventAction.IGNORED_STALE_EVENT
        prev = EventResult.model_validate(json.loads(link.last_result_json)) if link.last_result_json else None
        targets = prev.targets if prev else phone_defaults()
        result = _build_result(event, profile, link.state, action, "NONE", targets,
                               RampPlan(enabled=False, from_percent=None, to_percent=targets["media"].percent,
                                        steps=0, step_interval_ms=0, duration_ms=0),
                               prev.exposure if prev else _empty_exposure(), trace, received,
                               device_to_ingest, clock_skew, t0, link)
        state.state_manager.put_idempotent_result(event.event_id, result.model_dump(mode="json"))
        return result

    link.last_event_device_ts = max(link.last_event_device_ts or event.device_timestamp, event.device_timestamp)

    # Disconnected event
    if event.event_type == EventType.DISCONNECTED:
        link.state = "DISCONNECTED"
        state.profiles.record_disconnect(event.mac_address, received, event.disconnect_reason)
        trace.append("link down -> restore phone speaker defaults")
        targets = phone_defaults()
        result = _build_result(event, profile, "DISCONNECTED", EventAction.RESTORE_PHONE_DEFAULTS,
                               "PHONE_STREAM_GAIN", targets,
                               VolumeDecisionEngine.ramp(targets, event.current_levels, enabled=True),
                               _empty_exposure(), trace, received, device_to_ingest, clock_skew, t0, link)
        link.last_result_json = json.dumps(result.model_dump(mode="json"), default=str)
        state.state_manager.save_link_state(event.mac_address, link)
        state.state_manager.put_idempotent_result(event.event_id, result.model_dump(mode="json"))
        return result

    # Debounce guard for reconnect flapping
    is_connect = event.event_type in (EventType.CONNECTED, EventType.RECONNECTED)
    prev = EventResult.model_validate(json.loads(link.last_result_json)) if link.last_result_json else None
    if is_connect and link.state == "CONNECTED" and link.last_connect_server_ts is not None \
            and prev is not None \
            and (received - link.last_connect_server_ts) < timedelta(milliseconds=settings.debounce_ms):
        trace.append(f"connect within {settings.debounce_ms} ms of previous connect -> debounced")
        result = _build_result(event, profile, "CONNECTED", EventAction.SUPPRESSED_DEBOUNCE, prev.apply_mode,
                               prev.targets,
                               RampPlan(enabled=False, from_percent=None, to_percent=prev.targets["media"].percent,
                                        steps=0, step_interval_ms=0, duration_ms=0),
                               prev.exposure, trace, received, device_to_ingest, clock_skew, t0, link)
        state.state_manager.put_idempotent_result(event.event_id, result.model_dump(mode="json"))
        return result

    if is_connect:
        link.last_connect_server_ts = received
        if profile is not None:
            profile = state.profiles.record_connection(event.mac_address, received, event.rssi_dbm) or profile
    link.state = "CONNECTED"

    targets, exposure, apply_mode = state.engine.compute(event, profile, eval_time, trace)
    if profile is not None and profile.policy.user_locked:
        trace.append("profile is user-locked -> report targets without enforcement")
        action = EventAction.USER_LOCKED_NO_CHANGE
        apply_mode = "NONE"
        ramp = RampPlan(enabled=False, from_percent=None, to_percent=targets["media"].percent, steps=0,
                        step_interval_ms=0, duration_ms=0)
    else:
        action = EventAction.APPLY_VOLUME
        ramp_enabled = (profile.policy.ramp_on_connect if profile else True) and is_connect
        ramp = VolumeDecisionEngine.ramp(targets, event.current_levels,
                                         enabled=ramp_enabled or event.event_type == EventType.AUDIO_ROUTE_CHANGED)

    result = _build_result(event, profile, "CONNECTED", action, apply_mode, targets, ramp, exposure, trace,
                           received, device_to_ingest, clock_skew, t0, link)
    link.last_result_json = json.dumps(result.model_dump(mode="json"), default=str)
    state.state_manager.save_link_state(event.mac_address, link)
    state.state_manager.put_idempotent_result(event.event_id, result.model_dump(mode="json"))
    return result


# =========================================================================== #
# Real-Time Telemetry WebSockets                                              #
# =========================================================================== #
@app.websocket("/api/v1/telemetry/ws/{mac}")
async def telemetry_websocket(websocket: WebSocket, mac: str):
    """
    Real-time bidirectional WebSocket channel for continuous ambient noise sampling
    and immediate adaptive volume compensation.
    """
    await websocket.accept()
    norm_mac = re.sub(r"[:\-.\s]", "", mac).upper()
    if len(norm_mac) == 12:
        norm_mac = ":".join(norm_mac[i:i + 2] for i in range(0, 12, 2))

    profile = state.profiles.get(norm_mac)
    now = utcnow()
    await websocket.send_json({
        "type": "CONNECTION_ESTABLISHED",
        "mac_address": norm_mac,
        "profile_registered": profile is not None,
        "device_name": profile.custom_device_name if profile else None,
        "timestamp": now.isoformat(),
    })

    current_levels = StreamLevels(media=50, notification=50, in_call_voice=50, system_alert=50)
    active_call = False

    try:
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type", "AMBIENT_UPDATE")

            if mtype == "PING":
                await websocket.send_json({"type": "PONG", "timestamp": utcnow().isoformat()})
                continue

            if mtype == "CALL_STATE":
                active_call = bool(msg.get("active_call", False))

            if mtype == "LEVEL_OVERRIDE":
                stream = msg.get("stream", "media")
                val = msg.get("level_percent", 50)
                if hasattr(current_levels, stream):
                    setattr(current_levels, stream, val)

            ambient = msg.get("ambient_noise_dba")
            profile = state.profiles.get(norm_mac)

            event = TelemetryEvent(
                event_id=uuid.uuid4(),
                event_type=EventType.AUDIO_ROUTE_CHANGED,
                mac_address=norm_mac,
                device_timestamp=utcnow(),
                platform="ANDROID",
                os_version="WS-Agent",
                current_levels=current_levels,
                ambient_noise_dba=ambient,
                active_call=active_call,
            )

            trace: list[str] = ["real-time ambient stream evaluation"]
            targets, exposure, apply_mode = state.engine.compute(event, profile, utcnow(), trace)
            ramp = VolumeDecisionEngine.ramp(targets, current_levels, enabled=True)

            await websocket.send_json({
                "type": "VOLUME_ADJUSTMENT",
                "mac_address": norm_mac,
                "ambient_noise_dba": ambient,
                "active_call": active_call,
                "apply_mode": apply_mode,
                "targets": {k: v.model_dump() for k, v in targets.items()},
                "ramp": ramp.model_dump(),
                "exposure": exposure.model_dump(),
                "trace": trace,
                "timestamp": utcnow().isoformat(),
            })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected for MAC %s", norm_mac)
    except Exception as exc:
        logger.error("WebSocket error for MAC %s: %s", norm_mac, exc)
        try:
            await websocket.close()
        except Exception:
            pass


def _empty_exposure() -> ExposureStatus:
    return ExposureStatus(weekly_dose_percent=0.0, risk_level="NOT_APPLICABLE", target_media_spl_dba=None,
                          allowed_minutes_at_target_this_week=None)


def _build_result(
    event: TelemetryEvent,
    profile: DeviceProfile | None,
    link_state: str,
    action: EventAction,
    apply_mode: str,
    targets: dict[str, StreamTarget],
    ramp: RampPlan,
    exposure: ExposureStatus,
    trace: list[str],
    received: datetime,
    device_to_ingest: float | None,
    clock_skew: bool,
    t0: float,
    link: LinkStateRecord,
) -> EventResult:
    processing_ms = round((time.perf_counter() - t0) * 1000, 3)
    end_to_end = None
    if device_to_ingest is not None:
        end_to_end = round(device_to_ingest + processing_ms + (event.hci_to_agent_latency_ms or 0.0), 2)
        state.state_manager.record_latency(event.mac_address, end_to_end, link)
    samples = list(link.latencies)
    state.events_processed += 1
    return EventResult(
        event_id=event.event_id,
        idempotent_replay=False,
        mac_address=event.mac_address,
        profile_match="REGISTERED" if profile else "UNREGISTERED_FALLBACK",
        profile_id=profile.profile_id if profile else None,
        profile_version=profile.profile_version if profile else None,
        device_class=profile.device_class.value if profile else "UNKNOWN",
        device_name=profile.custom_device_name if profile else None,
        link_state=link_state,  # type: ignore[arg-type]
        action=action,
        apply_mode=apply_mode,  # type: ignore[arg-type]
        targets=targets,
        ramp=ramp,
        exposure=exposure,
        decision_trace=trace,
        diagnostics=LatencyDiagnostics(
            server_received_at=received,
            device_to_ingest_ms=device_to_ingest,
            clock_skew_detected=clock_skew,
            hci_to_agent_latency_ms=event.hci_to_agent_latency_ms,
            processing_ms=processing_ms,
            end_to_end_ms=end_to_end,
            device_p50_ms=percentile(samples, 50),
            device_p95_ms=percentile(samples, 95),
            samples=len(samples),
        ),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
