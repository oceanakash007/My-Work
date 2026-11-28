"""
app.py -- Geofenced Workplace Reservation & Automatic Release Service
=====================================================================

FastAPI + Pydantic v2 microservice that keeps meeting rooms, focus pods,
hot desks and shared equipment truthful. A booking must be claimed by a
physical-presence check-in: an NFC tap, a salted Wi-Fi SSID/BSSID hash, or BLE
iBeacon proximity. The check-in must happen inside the window that opens 10
minutes before the start and closes ``auto_release_minutes`` (5 by default)
after it. Bookings that miss the window are automatically released: the
resource returns to AVAILABLE, analytics are recorded, and a calendar-sync
job is queued so Outlook or Google free/busy matches reality.

Endpoints
---------
GET  /api/v1/resources/availability   Real-time state by building and floor, filterable by capability.
POST /api/v1/resources/checkin        Validate presence proof; auto-release on expired windows.
GET  /health                          Liveness, sweeper state and reclaim analytics.
"""

import asyncio
import hashlib
import heapq
import hmac
import json
import logging
import math
import statistics
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Union

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent
HEX64 = r"^[0-9a-f]{64}$"


# =========================================================================== #
# Configuration                                                               #
# =========================================================================== #
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WORKSPACE_", env_file=".env", extra="ignore")

    app_name: str = "Geofenced Workplace Reservation & Auto-Release"
    app_version: str = "1.0.0"
    log_level: str = "INFO"
    bookings_path: Path = BASE_DIR / "corporate_resource_bookings.json"
    auto_generate_dataset: bool = True

    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: ["dev-workspace-key-change-me"])
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    checkin_opens_before_minutes: int = Field(default=10, ge=0, le=60)
    default_auto_release_minutes: int = Field(default=5, ge=1, le=60)
    max_failed_attempts: int = Field(default=5, ge=1, le=20)
    allow_alternate_methods: bool = True
    ble_path_loss_exponent: float = Field(default=2.0, ge=1.6, le=4.0)
    client_clock_skew_seconds: int = Field(default=60, ge=0)
    sweep_interval_seconds: int = Field(default=30, ge=5)
    analytics_retention: int = Field(default=50_000, ge=100)


settings = Settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                    format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("workspace")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class ResourceType(str, Enum):
    BOARDROOM = "BOARDROOM"
    MEETING_ROOM = "MEETING_ROOM"
    FOCUS_POD = "FOCUS_POD"
    HOT_DESK = "HOT_DESK"
    EQUIPMENT = "EQUIPMENT"


class VerificationMethod(str, Enum):
    NFC = "NFC"
    WIFI_SSID_HASH = "WIFI_SSID_HASH"
    BLE_BEACON = "BLE_BEACON"


class BookingStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    CHECKED_IN = "CHECKED_IN"
    COMPLETED = "COMPLETED"
    AUTO_RELEASED = "AUTO_RELEASED"
    CANCELLED = "CANCELLED"


ACTIVE_STATUSES = {BookingStatus.CONFIRMED, BookingStatus.CHECKED_IN}


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Building(_M):
    building_id: str
    name: str
    timezone: str
    floors: int = Field(ge=1, le=200)
    wifi_salt: str
    wifi_ssid_hash: str = Field(pattern=HEX64)
    ibeacon_uuid: str
    business_hours: dict[str, str]


class WifiVerifier(_M):
    ssid_hash: str = Field(pattern=HEX64)
    allowed_bssid_hashes: list[str] = Field(min_length=1)
    min_rssi_dbm: int = Field(ge=-100, le=-30)


class BleVerifier(_M):
    uuid: str
    major: int = Field(ge=0, le=65535)
    minor: int = Field(ge=0, le=65535)
    tx_power_dbm_at_1m: int = Field(ge=-100, le=0)
    max_distance_m: float = Field(gt=0, le=50)


class Verifiers(_M):
    nfc_tag_uid: str = Field(pattern=r"^([0-9A-F]{2}:){3,9}[0-9A-F]{2}$")
    wifi: WifiVerifier
    ble: BleVerifier


class Resource(_M):
    resource_id: str
    name: str
    resource_type: ResourceType
    building_id: str
    floor: int = Field(ge=1)
    zone: str
    capacity: int = Field(ge=1, le=500)
    capabilities: list[str]
    in_service: bool
    auto_release_minutes: int = Field(ge=1, le=60)
    allowed_verification_methods: list[VerificationMethod] = Field(min_length=1)
    verifiers: Verifiers


class ResourceDescriptor(_M):
    name: str
    type: ResourceType
    building_id: str
    floor: int


class Slot(_M):
    start_utc: datetime
    end_utc: datetime
    timezone: str
    start_local: str
    duration_minutes: int = Field(ge=5, le=24 * 60)

    @model_validator(mode="after")
    def _order(self) -> "Slot":
        if self.end_utc <= self.start_utc:
            raise ValueError("slot end must be after start")
        return self


class Occupancy(_M):
    capacity: int = Field(ge=1)
    expected_attendees: int = Field(ge=1)
    utilisation_ratio: float = Field(ge=0)


class CheckinWindow(_M):
    opens_at: datetime
    expires_at: datetime
    auto_release_minutes: int = Field(ge=1, le=60)


class CalendarLink(_M):
    provider: Literal["MICROSOFT_GRAPH", "GOOGLE_CALENDAR"]
    event_id: str
    ical_uid: str
    etag: str


class Booking(_M):
    booking_id: str = Field(pattern=r"^BKG-\d{5}$")
    resource_id: str
    resource_descriptor: ResourceDescriptor
    employee_marker: str = Field(pattern=r"^EMP-[0-9A-F]{8}$")
    delegate_markers: list[str]
    slot: Slot
    verification_method: VerificationMethod
    occupancy: Occupancy
    checkin_window: CheckinWindow
    status: BookingStatus
    checked_in_at: datetime | None
    calendar: CalendarLink
    created_at: datetime
    failed_attempts: int = 0
    released_at: datetime | None = None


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


class ResourceState(str, Enum):
    AVAILABLE = "AVAILABLE"
    RESERVED_AWAITING_CHECKIN = "RESERVED_AWAITING_CHECKIN"
    RESERVED = "RESERVED"
    OCCUPIED = "OCCUPIED"
    OUT_OF_SERVICE = "OUT_OF_SERVICE"


class BookingSummary(BaseModel):
    booking_id: str
    status: BookingStatus
    start_utc: datetime
    end_utc: datetime
    checkin_opens_at: datetime
    checkin_expires_at: datetime
    expected_attendees: int
    organizer_marker_masked: str


class ResourceAvailability(BaseModel):
    resource_id: str
    name: str
    resource_type: ResourceType
    building_id: str
    floor: int
    zone: str
    capacity: int
    capabilities: list[str]
    state: ResourceState
    current_booking: BookingSummary | None
    next_booking: BookingSummary | None
    free_until: datetime | None
    free_for_minutes: int | None
    verification_methods: list[VerificationMethod]


class FloorSummary(BaseModel):
    building_id: str
    floor: int
    total: int
    available: int
    awaiting_checkin: int
    reserved: int
    occupied: int
    out_of_service: int
    occupancy_pct: float


class AnalyticsSnapshot(BaseModel):
    auto_released_total: int
    auto_released_last_24h: int
    reclaimed_minutes_last_24h: int
    checkins_last_24h: int
    no_show_rate_last_24h: float
    median_checkin_offset_seconds_last_24h: float | None


class AvailabilityPage(BaseModel):
    evaluated_at: datetime
    data: list[ResourceAvailability]
    floors: list[FloorSummary]
    analytics: AnalyticsSnapshot
    page: int
    page_size: int
    total_items: int
    total_pages: int


class NfcProof(_M):
    method: Literal["NFC"]
    tag_uid: str = Field(min_length=8, max_length=40)

    @field_validator("tag_uid")
    @classmethod
    def _norm(cls, v: str) -> str:
        compact = "".join(ch for ch in v.upper() if ch in "0123456789ABCDEF")
        if len(compact) % 2 or not 8 <= len(compact) <= 20:
            raise ValueError("tag_uid must be 4-10 bytes of hex")
        return ":".join(compact[i:i + 2] for i in range(0, len(compact), 2))


class WifiProof(_M):
    method: Literal["WIFI_SSID_HASH"]
    ssid_hash: str = Field(pattern=HEX64)
    bssid_hash: str = Field(pattern=HEX64)
    rssi_dbm: int = Field(ge=-110, le=0)


class BleProof(_M):
    method: Literal["BLE_BEACON"]
    uuid: str = Field(min_length=32, max_length=36)
    major: int = Field(ge=0, le=65535)
    minor: int = Field(ge=0, le=65535)
    rssi_samples_dbm: list[int] = Field(min_length=1, max_length=30)
    advertised_tx_power_dbm: int | None = Field(default=None, ge=-100, le=0)

    @field_validator("rssi_samples_dbm")
    @classmethod
    def _rssi(cls, v: list[int]) -> list[int]:
        if any(s < -110 or s > 0 for s in v):
            raise ValueError("RSSI samples must be within -110..0 dBm")
        return v


PresenceProof = Annotated[Union[NfcProof, WifiProof, BleProof], Field(discriminator="method")]


class CheckinRequest(_M):
    booking_id: str = Field(pattern=r"^BKG-\d{5}$")
    employee_marker: str = Field(pattern=r"^EMP-[0-9A-F]{8}$")
    client_timestamp: datetime
    device_id: str = Field(min_length=3, max_length=64)
    proof: PresenceProof
    attendees_present: int | None = Field(default=None, ge=1, le=500)

    @field_validator("client_timestamp")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("client_timestamp must include a timezone offset")
        return v.astimezone(timezone.utc)


class VerificationDetail(BaseModel):
    method: VerificationMethod
    expected_method: VerificationMethod
    method_substituted: bool
    passed: bool
    reason: str
    estimated_distance_m: float | None = None
    rssi_dbm: float | None = None


class CheckinResponse(BaseModel):
    booking_id: str
    result: Literal["CHECKED_IN", "ALREADY_CHECKED_IN"]
    booking_status: BookingStatus
    resource_id: str
    resource_state: ResourceState
    verification: VerificationDetail | None
    checked_in_at: datetime
    checkin_offset_seconds: float
    window_opens_at: datetime
    window_expires_at: datetime
    capacity_warning: str | None
    client_clock_skew_seconds: float
    analytics_event_id: str | None


class ReleaseEvent(BaseModel):
    event_id: str
    booking_id: str
    resource_id: str
    building_id: str
    floor: int
    resource_type: ResourceType
    released_at: datetime
    window_expired_at: datetime
    detection_lag_seconds: float
    reclaimed_minutes: int
    failed_attempts: int
    trigger: Literal["SWEEPER", "CHECKIN_ATTEMPT", "AVAILABILITY_QUERY"]
    calendar_sync: dict[str, str]


# =========================================================================== #
# Domain store                                                                #
# =========================================================================== #
class WorkspaceStore:
    def __init__(self, buildings: list[Building], resources: list[Resource], bookings: list[Booking],
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.lock = threading.RLock()
        self.buildings = {b.building_id: b for b in buildings}
        self.resources = {r.resource_id: r for r in resources}
        self.bookings: dict[str, Booking] = {}
        self.by_resource: dict[str, list[str]] = defaultdict(list)
        self.expiry_heap: list[tuple[datetime, str]] = []
        self.release_events: deque[ReleaseEvent] = deque(maxlen=settings.analytics_retention)
        self.checkin_events: deque[tuple[datetime, float]] = deque(maxlen=settings.analytics_retention)
        self.calendar_outbox: deque[dict[str, str]] = deque(maxlen=settings.analytics_retention)
        self.auto_released_total = 0
        for r in resources:
            if r.building_id not in self.buildings:
                raise ValueError(f"{r.resource_id}: unknown building {r.building_id}")
        for b in bookings:
            if b.booking_id in self.bookings:
                raise ValueError(f"duplicate booking {b.booking_id}")
            if b.resource_id not in self.resources:
                raise ValueError(f"{b.booking_id}: unknown resource {b.resource_id}")
            self.bookings[b.booking_id] = b
            self.by_resource[b.resource_id].append(b.booking_id)
            if b.status == BookingStatus.CONFIRMED:
                heapq.heappush(self.expiry_heap, (b.checkin_window.expires_at, b.booking_id))
        for rid, ids in self.by_resource.items():
            ids.sort(key=lambda i: self.bookings[i].slot.start_utc)
            active = [self.bookings[i] for i in ids if self.bookings[i].status in ACTIVE_STATUSES]
            for a, b in zip(active, active[1:]):
                if b.slot.start_utc < a.slot.end_utc:
                    raise ValueError(f"overlapping active bookings on {rid}: {a.booking_id}/{b.booking_id}")

    @classmethod
    def from_file(cls, path: Path) -> "WorkspaceStore":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for k in ("buildings", "resources", "bookings"):
            if k not in raw:
                raise ValueError(f"{path} missing '{k}'")
        errs: list[str] = []

        def parse(model: type[BaseModel], rows: list[dict[str, Any]], label: str) -> list[Any]:
            out = []
            for i, r in enumerate(rows):
                try:
                    out.append(model.model_validate(r))
                except ValidationError as exc:
                    errs.append(f"{label}[{i}]: {exc.errors()[0]['loc']} {exc.errors()[0]['msg']}")
            return out

        b = parse(Building, raw["buildings"], "buildings")
        r = parse(Resource, raw["resources"], "resources")
        k = parse(Booking, raw["bookings"], "bookings")
        if errs:
            raise ValueError(f"{len(errs)} invalid rows; first: {errs[:3]}")
        return cls(b, r, k, raw.get("metadata", {}))

    # ---- automated cancellation loop -------------------------------------
    def release(self, booking: Booking, now: datetime, trigger: str) -> ReleaseEvent:
        reclaimed = max(0, int((booking.slot.end_utc - max(now, booking.checkin_window.expires_at)).total_seconds()
                               // 60))
        updated = booking.model_copy(update={"status": BookingStatus.AUTO_RELEASED, "released_at": now})
        self.bookings[booking.booking_id] = updated
        res = self.resources[booking.resource_id]
        sync = {"provider": booking.calendar.provider, "event_id": booking.calendar.event_id,
                "ical_uid": booking.calendar.ical_uid, "if_match": booking.calendar.etag,
                "operation": "REMOVE_RESOURCE_ATTENDEE" if booking.calendar.provider == "MICROSOFT_GRAPH"
                else "PATCH_ATTENDEE_DECLINED",
                "resource_id": booking.resource_id}
        event = ReleaseEvent(
            event_id=f"REL-{uuid.uuid4().hex[:12].upper()}", booking_id=booking.booking_id,
            resource_id=booking.resource_id, building_id=res.building_id, floor=res.floor,
            resource_type=res.resource_type, released_at=now,
            window_expired_at=booking.checkin_window.expires_at,
            detection_lag_seconds=round((now - booking.checkin_window.expires_at).total_seconds(), 3),
            reclaimed_minutes=reclaimed, failed_attempts=booking.failed_attempts,
            trigger=trigger,  # type: ignore[arg-type]
            calendar_sync=sync,
        )
        self.release_events.append(event)
        self.calendar_outbox.append(sync)
        self.auto_released_total += 1
        logger.info("AUTO_RELEASE %s on %s (trigger=%s, reclaimed=%d min, failed_attempts=%d)", booking.booking_id,
                    booking.resource_id, trigger, reclaimed, booking.failed_attempts)
        return event

    def sweep(self, now: datetime, trigger: str = "SWEEPER") -> list[ReleaseEvent]:
        """Release every CONFIRMED booking whose check-in window has expired; complete finished check-ins."""
        released: list[ReleaseEvent] = []
        with self.lock:
            while self.expiry_heap and self.expiry_heap[0][0] < now:
                expires, bid = heapq.heappop(self.expiry_heap)
                b = self.bookings.get(bid)
                if b is None or b.status != BookingStatus.CONFIRMED or b.checkin_window.expires_at != expires:
                    continue
                released.append(self.release(b, now, trigger))
            for bid, b in list(self.bookings.items()):
                if b.status == BookingStatus.CHECKED_IN and b.slot.end_utc <= now:
                    self.bookings[bid] = b.model_copy(update={"status": BookingStatus.COMPLETED})
        return released

    # ---- state evaluation --------------------------------------------------
    @staticmethod
    def mask(marker: str) -> str:
        return marker[:6] + "****"

    def summary(self, b: Booking) -> BookingSummary:
        return BookingSummary(booking_id=b.booking_id, status=b.status, start_utc=b.slot.start_utc,
                              end_utc=b.slot.end_utc, checkin_opens_at=b.checkin_window.opens_at,
                              checkin_expires_at=b.checkin_window.expires_at,
                              expected_attendees=b.occupancy.expected_attendees,
                              organizer_marker_masked=self.mask(b.employee_marker))

    def resource_state(self, r: Resource, at: datetime) -> tuple[ResourceState, Booking | None, Booking | None]:
        if not r.in_service:
            nxt = None
            return ResourceState.OUT_OF_SERVICE, None, nxt
        current: Booking | None = None
        nxt: Booking | None = None
        for bid in self.by_resource.get(r.resource_id, []):
            b = self.bookings[bid]
            if b.status not in ACTIVE_STATUSES:
                continue
            if b.checkin_window.opens_at <= at < b.slot.end_utc and current is None:
                current = b
            elif b.slot.start_utc > at and (nxt is None or b.slot.start_utc < nxt.slot.start_utc):
                if current is None or b.booking_id != current.booking_id:
                    nxt = b
        if current is None:
            return ResourceState.AVAILABLE, None, nxt
        if current.status == BookingStatus.CHECKED_IN:
            return ResourceState.OCCUPIED, current, nxt
        if current.checkin_window.opens_at <= at <= current.checkin_window.expires_at:
            return ResourceState.RESERVED_AWAITING_CHECKIN, current, nxt
        return ResourceState.RESERVED, current, nxt

    def analytics(self, now: datetime) -> AnalyticsSnapshot:
        """24 h rolling metrics; the booking ledger is the single source of truth."""
        since = now - timedelta(hours=24)
        checkins = [b for b in self.bookings.values() if b.checked_in_at is not None and b.checked_in_at >= since]
        released = [b for b in self.bookings.values()
                    if b.status == BookingStatus.AUTO_RELEASED and b.checkin_window.expires_at >= since]
        offsets = [(b.checked_in_at - b.slot.start_utc).total_seconds() for b in checkins if b.checked_in_at]
        denom = len(checkins) + len(released)
        return AnalyticsSnapshot(
            auto_released_total=self.auto_released_total,
            auto_released_last_24h=len(released),
            reclaimed_minutes_last_24h=sum(e.reclaimed_minutes for e in self.release_events if e.released_at >= since),
            checkins_last_24h=len(checkins),
            no_show_rate_last_24h=round(len(released) / denom, 4) if denom else 0.0,
            median_checkin_offset_seconds_last_24h=round(statistics.median(offsets), 1) if offsets else None,
        )


# =========================================================================== #
# Geofence verification                                                       #
# =========================================================================== #
class GeofenceVerifier:
    @staticmethod
    def ble_distance(rssi: float, tx_power: float) -> float:
        """Log-distance path loss: d = 10^((TxPower − RSSI) / (10·n))."""
        return 10 ** ((tx_power - rssi) / (10 * settings.ble_path_loss_exponent))

    def verify(self, resource: Resource, booking: Booking, proof: NfcProof | WifiProof | BleProof) -> VerificationDetail:
        method = VerificationMethod(proof.method)
        expected = booking.verification_method
        substituted = method != expected
        base = {"method": method, "expected_method": expected, "method_substituted": substituted}
        if substituted and not (settings.allow_alternate_methods and method in resource.allowed_verification_methods):
            return VerificationDetail(**base, passed=False,
                                      reason=f"Booking requires {expected.value}; {method.value} not permitted here.")
        v = resource.verifiers
        if isinstance(proof, NfcProof):
            ok = hmac.compare_digest(proof.tag_uid, v.nfc_tag_uid)
            return VerificationDetail(**base, passed=ok,
                                      reason="NFC tag matches the resource" if ok else "NFC tag belongs to another resource")
        if isinstance(proof, WifiProof):
            if not hmac.compare_digest(proof.ssid_hash, v.wifi.ssid_hash):
                return VerificationDetail(**base, passed=False, reason="Not connected to this building's corporate SSID",
                                          rssi_dbm=proof.rssi_dbm)
            if proof.bssid_hash not in v.wifi.allowed_bssid_hashes:
                return VerificationDetail(**base, passed=False,
                                          reason="Associated access point is not on this resource's floor",
                                          rssi_dbm=proof.rssi_dbm)
            if proof.rssi_dbm < v.wifi.min_rssi_dbm:
                return VerificationDetail(**base, passed=False,
                                          reason=f"Signal {proof.rssi_dbm} dBm weaker than {v.wifi.min_rssi_dbm} dBm "
                                                 f"floor threshold", rssi_dbm=proof.rssi_dbm)
            return VerificationDetail(**base, passed=True, reason="Floor access point verified", rssi_dbm=proof.rssi_dbm)
        # BLE
        if proof.uuid.upper() != v.ble.uuid.upper() or proof.major != v.ble.major or proof.minor != v.ble.minor:
            return VerificationDetail(**base, passed=False, reason="Beacon identity does not match this resource")
        rssi = float(statistics.median(proof.rssi_samples_dbm))  # median rejects multipath spikes
        tx = proof.advertised_tx_power_dbm if proof.advertised_tx_power_dbm is not None else v.ble.tx_power_dbm_at_1m
        dist = self.ble_distance(rssi, tx)
        ok = dist <= v.ble.max_distance_m
        return VerificationDetail(**base, passed=ok,
                                  reason=(f"Within {v.ble.max_distance_m} m of beacon" if ok else
                                          f"Estimated {dist:.1f} m from beacon (limit {v.ble.max_distance_m} m)"),
                                  estimated_distance_m=round(dist, 2), rssi_dbm=rssi)


# =========================================================================== #
# Security                                                                    #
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
        if c > self.per_minute:
            raise HTTPException(429, detail={"code": "RATE_LIMITED", "message": "Too many requests."})


rate_limiter = RateLimiter(settings.rate_limit_per_minute)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
    if settings.require_api_key:
        if not x_api_key:
            raise HTTPException(401, detail={"code": "API_KEY_MISSING", "message": "X-API-Key header is required."})
        if not any(hmac.compare_digest(x_api_key, k) for k in settings.api_keys):
            raise HTTPException(401, detail={"code": "API_KEY_INVALID", "message": "API key is not recognised."})
    ident = x_api_key or (request.client.host if request.client else "anon")
    actor = hashlib.sha256(ident.encode()).hexdigest()[:12]
    rate_limiter.hit(actor)
    return actor


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    store: WorkspaceStore
    verifier: GeofenceVerifier
    sweeper: asyncio.Task | None = None
    started_at: datetime


state = AppState()


def load_store(path: Path) -> WorkspaceStore:
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py")
        logger.warning("Bookings file missing -- generating %s", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0))
        dataset_generator.write_atomic(str(path), payload)
    return WorkspaceStore.from_file(path)


async def sweeper_loop() -> None:
    while True:
        try:
            await asyncio.sleep(settings.sweep_interval_seconds)
            released = await asyncio.to_thread(state.store.sweep, utcnow(), "SWEEPER")
            if released:
                logger.info("sweeper auto-released %d booking(s)", len(released))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("auto-release sweeper iteration failed")


@asynccontextmanager
async def lifespan(_: FastAPI):
    state.store = load_store(settings.bookings_path)
    state.verifier = GeofenceVerifier()
    state.started_at = utcnow()
    initial = state.store.sweep(state.started_at, "SWEEPER")
    logger.info("Loaded %d resources / %d bookings; startup sweep released %d", len(state.store.resources),
                len(state.store.bookings), len(initial))
    if settings.require_api_key and "dev-workspace-key-change-me" in settings.api_keys:
        logger.warning("Default development API key active -- set WORKSPACE_API_KEYS in production.")
    state.sweeper = asyncio.create_task(sweeper_loop())
    try:
        yield
    finally:
        if state.sweeper:
            state.sweeper.cancel()
            try:
                await state.sweeper
            except asyncio.CancelledError:
                pass


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}})
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                   allow_headers=["*"], expose_headers=["X-Request-ID"])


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


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    now = utcnow()
    with state.store.lock:
        snap = state.store.analytics(now)
        outbox = len(state.store.calendar_outbox)
    return {"status": "ok", "version": settings.app_version, "resources": len(state.store.resources),
            "bookings": len(state.store.bookings), "sweeper_running": bool(state.sweeper and not state.sweeper.done()),
            "calendar_sync_outbox": outbox, "analytics": snap.model_dump(mode="json"),
            "uptime_seconds": int((now - state.started_at).total_seconds())}


@app.get("/api/v1/resources/availability", response_model=AvailabilityPage, tags=["resources"])
def availability(
    _: Annotated[str, Depends(require_api_key)],
    at: Annotated[datetime | None, Query(description="Evaluate at this instant (ISO-8601 with offset)")] = None,
    building_id: Annotated[str | None, Query(max_length=32)] = None,
    floor: Annotated[int | None, Query(ge=1, le=200)] = None,
    resource_type: Annotated[list[ResourceType] | None, Query()] = None,
    capabilities: Annotated[list[str] | None, Query(description="All listed capabilities are required")] = None,
    min_capacity: Annotated[int | None, Query(ge=1, le=500)] = None,
    state_filter: Annotated[list[ResourceState] | None, Query(alias="state")] = None,
    free_for_minutes: Annotated[int | None, Query(ge=5, le=24 * 60)] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=500)] = 100,
) -> AvailabilityPage:
    now = utcnow()
    if at is not None and at.tzinfo is None:
        raise HTTPException(422, detail={"code": "NAIVE_DATETIME", "message": "'at' must include a timezone offset"})
    when = (at or now).astimezone(timezone.utc)
    if building_id and building_id not in state.store.buildings:
        raise HTTPException(404, detail={"code": "BUILDING_NOT_FOUND", "message": f"Unknown building {building_id}",
                                         "details": {"buildings": sorted(state.store.buildings)}})
    state.store.sweep(now, "AVAILABILITY_QUERY")
    wanted_caps = {c.strip().upper() for c in capabilities} if capabilities else set()
    types = set(resource_type) if resource_type else None
    states = set(state_filter) if state_filter else None

    rows: list[ResourceAvailability] = []
    floors: dict[tuple[str, int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with state.store.lock:
        for r in state.store.resources.values():
            if building_id and r.building_id != building_id:
                continue
            if floor is not None and r.floor != floor:
                continue
            st, current, nxt = state.store.resource_state(r, when)
            fkey = (r.building_id, r.floor)
            floors[fkey]["total"] += 1
            floors[fkey][st.value] += 1
            if types and r.resource_type not in types:
                continue
            if wanted_caps and not wanted_caps.issubset(set(r.capabilities)):
                continue
            if min_capacity is not None and r.capacity < min_capacity:
                continue
            if states and st not in states:
                continue
            free_until = None
            free_mins = None
            if st == ResourceState.AVAILABLE:
                if nxt is not None:
                    free_until = nxt.checkin_window.opens_at
                    free_mins = max(0, int((free_until - when).total_seconds() // 60))
                else:
                    free_mins = 24 * 60
            if free_for_minutes is not None and (free_mins is None or free_mins < free_for_minutes):
                continue
            rows.append(ResourceAvailability(
                resource_id=r.resource_id, name=r.name, resource_type=r.resource_type, building_id=r.building_id,
                floor=r.floor, zone=r.zone, capacity=r.capacity, capabilities=r.capabilities, state=st,
                current_booking=state.store.summary(current) if current else None,
                next_booking=state.store.summary(nxt) if nxt else None,
                free_until=free_until, free_for_minutes=free_mins,
                verification_methods=r.allowed_verification_methods,
            ))
        snapshot = state.store.analytics(now)

    floor_rows = []
    for (b, f), c in sorted(floors.items()):
        in_service = c["total"] - c[ResourceState.OUT_OF_SERVICE.value]
        busy = c[ResourceState.OCCUPIED.value]
        floor_rows.append(FloorSummary(
            building_id=b, floor=f, total=c["total"], available=c[ResourceState.AVAILABLE.value],
            awaiting_checkin=c[ResourceState.RESERVED_AWAITING_CHECKIN.value],
            reserved=c[ResourceState.RESERVED.value], occupied=busy,
            out_of_service=c[ResourceState.OUT_OF_SERVICE.value],
            occupancy_pct=round(100 * busy / in_service, 1) if in_service else 0.0))
    rows.sort(key=lambda x: (x.building_id, x.floor, x.resource_type.value, x.resource_id))
    total = len(rows)
    start = (page - 1) * page_size
    return AvailabilityPage(evaluated_at=when, data=rows[start:start + page_size], floors=floor_rows,
                            analytics=snapshot, page=page, page_size=page_size, total_items=total,
                            total_pages=math.ceil(total / page_size) if total else 0)


@app.post("/api/v1/resources/checkin", response_model=CheckinResponse, tags=["resources"])
def checkin(req: CheckinRequest, actor: Annotated[str, Depends(require_api_key)]) -> CheckinResponse:
    now = utcnow()
    skew = (req.client_timestamp - now).total_seconds()
    if abs(skew) > settings.client_clock_skew_seconds:
        logger.warning("client clock skew %.1fs on device %s exceeds %ds; server time used for window checks",
                       skew, req.device_id, settings.client_clock_skew_seconds)
    store = state.store
    with store.lock:
        booking = store.bookings.get(req.booking_id)
        if booking is None:
            raise HTTPException(404, detail={"code": "BOOKING_NOT_FOUND", "message": "Unknown booking_id."})
        if req.employee_marker != booking.employee_marker and req.employee_marker not in booking.delegate_markers:
            raise HTTPException(403, detail={"code": "NOT_BOOKING_OWNER",
                                             "message": "Only the organiser or a delegate can check in."})
        resource = store.resources[booking.resource_id]
        if not resource.in_service:
            raise HTTPException(409, detail={"code": "RESOURCE_OUT_OF_SERVICE",
                                             "message": "Resource is out of service; contact workplace support."})
        window = booking.checkin_window

        if booking.status == BookingStatus.CHECKED_IN:
            st, _, _ = store.resource_state(resource, now)
            return CheckinResponse(
                booking_id=booking.booking_id, result="ALREADY_CHECKED_IN", booking_status=booking.status,
                resource_id=resource.resource_id, resource_state=st, verification=None,
                checked_in_at=booking.checked_in_at or now,
                checkin_offset_seconds=round(((booking.checked_in_at or now) - booking.slot.start_utc).total_seconds(), 1),
                window_opens_at=window.opens_at, window_expires_at=window.expires_at, capacity_warning=None,
                client_clock_skew_seconds=round(skew, 3), analytics_event_id=None)
        if booking.status == BookingStatus.AUTO_RELEASED:
            raise HTTPException(410, detail={"code": "BOOKING_AUTO_RELEASED",
                                             "message": "Check-in window expired; the resource was released.",
                                             "details": {"released_at": booking.released_at.isoformat()
                                                         if booking.released_at else None}})
        if booking.status != BookingStatus.CONFIRMED:
            raise HTTPException(409, detail={"code": "BOOKING_NOT_ACTIVE",
                                             "message": f"Booking is {booking.status.value}."})
        # The server clock is authoritative for window enforcement (prevents clock-spoofed check-ins).
        if now < window.opens_at:
            raise HTTPException(409, detail={"code": "CHECKIN_WINDOW_NOT_OPEN",
                                             "message": "Check-in opens "
                                                        f"{settings.checkin_opens_before_minutes} minutes before start.",
                                             "details": {"opens_at": window.opens_at.isoformat(),
                                                         "seconds_until_open": int((window.opens_at - now).total_seconds())}})
        if now > window.expires_at:
            event = store.release(booking, now, "CHECKIN_ATTEMPT")
            raise HTTPException(410, detail={"code": "BOOKING_AUTO_RELEASED",
                                             "message": f"No verified check-in within {window.auto_release_minutes} "
                                                        "minutes of start; booking cancelled and resource released.",
                                             "details": event.model_dump(mode="json")})
        if booking.failed_attempts >= settings.max_failed_attempts:
            raise HTTPException(429, detail={"code": "TOO_MANY_FAILED_ATTEMPTS",
                                             "message": "Check-in locked after repeated failed proofs; the booking "
                                                        "will auto-release when the window closes.",
                                             "details": {"window_expires_at": window.expires_at.isoformat()}})

        detail = state.verifier.verify(resource, booking, req.proof)
        if not detail.passed:
            failed = booking.failed_attempts + 1
            store.bookings[booking.booking_id] = booking.model_copy(update={"failed_attempts": failed})
            raise HTTPException(403, detail={"code": "GEOFENCE_VERIFICATION_FAILED", "message": detail.reason,
                                             "details": {"verification": detail.model_dump(mode="json"),
                                                         "attempts_used": failed,
                                                         "attempts_remaining": max(0, settings.max_failed_attempts - failed),
                                                         "window_expires_in_seconds":
                                                             int((window.expires_at - now).total_seconds())}})

        updated = booking.model_copy(update={"status": BookingStatus.CHECKED_IN, "checked_in_at": now})
        store.bookings[booking.booking_id] = updated
        offset = (now - booking.slot.start_utc).total_seconds()
        store.checkin_events.append((now, offset))
        cap_warning = None
        if req.attendees_present is not None and req.attendees_present > resource.capacity:
            cap_warning = (f"{req.attendees_present} attendees exceed the posted capacity of {resource.capacity}; "
                           f"fire-code limits apply.")
        st, _, _ = store.resource_state(resource, now)
        event_id = f"CHK-{uuid.uuid4().hex[:12].upper()}"
        logger.info("CHECKIN %s on %s via %s offset=%.0fs actor=%s", booking.booking_id, resource.resource_id,
                    detail.method.value, offset, actor)
        return CheckinResponse(
            booking_id=booking.booking_id, result="CHECKED_IN", booking_status=updated.status,
            resource_id=resource.resource_id, resource_state=st, verification=detail, checked_in_at=now,
            checkin_offset_seconds=round(offset, 1), window_opens_at=window.opens_at,
            window_expires_at=window.expires_at, capacity_warning=cap_warning,
            client_clock_skew_seconds=round(skew, 3), analytics_event_id=event_id)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
