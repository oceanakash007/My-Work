"""
app.py -- Smart Parking Availability & Dynamic Pricing
======================================================

FastAPI + Pydantic v2 microservice behind a city-parking app. It combines live
bay sensors, reservations and historic demand curves to answer "where can I
park, and what will it cost?", and it books bays without double-booking.

Pricing is performance-based, in the style of SFpark and LA Express Park:
rates rise when predicted occupancy goes above the 60–85% target band and fall
below it. Each 15-minute slice of a stay is priced on its own, from that
hour's demand forecast blended with live facility occupancy. On-street meters
charge only inside enforcement hours. EV energy, event surcharges and parking
tax are itemised.

Endpoints
---------
GET  /api/v1/parking/spots      Available bays near a point for an arrival window, with live quotes.
POST /api/v1/parking/reserve    Reserve a bay (or auto-assign within a facility), lock the price, issue access codes.
GET  /health                    Liveness and readiness.
"""

from zoneinfo import ZoneInfo

import hashlib
import hmac
import json
import logging
import math
import secrets
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-parking-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``PARKING_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="PARKING_", env_file=".env", extra="ignore")

    app_version: str = "1.0.0"
    log_level: str = "INFO"
    auto_generate_dataset: bool = True
    require_api_key: bool = True
    api_keys: list[str] = Field(default_factory=lambda: [DEV_API_KEY])
    rate_limit_per_minute: int = Field(default=1200, ge=1)
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    idempotency_cache_size: int = Field(default=50_000, ge=100)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def money(value: Decimal) -> Decimal:
    """Round half-up to the cent (banking-style display rounding)."""
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def require_aware(value: datetime | None, label: str) -> datetime | None:
    """Reject naive timestamps; normalise aware ones to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError(f"{label} must include a timezone offset")
    return value.astimezone(timezone.utc)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
    request_id: str | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorBody


class PageMeta(BaseModel):
    page: int
    page_size: int
    total_items: int
    total_pages: int
    has_next: bool
    has_previous: bool


def paginate(rows: list[Any], page: int, page_size: int) -> tuple[list[Any], PageMeta]:
    total = len(rows)
    start = (page - 1) * page_size
    meta = PageMeta(page=page, page_size=page_size, total_items=total,
                    total_pages=math.ceil(total / page_size) if total else 0,
                    has_next=start + page_size < total, has_previous=page > 1 and total > 0)
    return rows[start:start + page_size], meta


def api_error(status_code: int, code: str, message: str, details: Any = None) -> HTTPException:
    return HTTPException(status_code, detail={"code": code, "message": message, "details": details})


class RateLimiter:
    """Fixed-window, per-credential limiter (in-process; use Redis INCR+EXPIRE across replicas)."""

    def __init__(self) -> None:
        self._windows: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> None:
        window = int(time.time() // 60)
        with self._lock:
            current, count = self._windows.get(key, (window, 0))
            if current != window:
                current, count = window, 0
            count += 1
            self._windows[key] = (current, count)
            if len(self._windows) > 50_000:
                self._windows = {k: v for k, v in self._windows.items() if v[0] == window}
        if count > settings.rate_limit_per_minute:
            raise api_error(429, "RATE_LIMITED", "Too many requests; retry in the next minute.")


rate_limiter = RateLimiter()


class IdempotencyCache:
    """Bounded LRU of idempotency key -> response model."""

    def __init__(self) -> None:
        self._data: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            value = self._data.get(key)
            if value is not None:
                self._data.move_to_end(key)
            return value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > settings.idempotency_cache_size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


def require_api_key(request: Request, x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None) -> str:
    """Constant-time API-key check plus rate limiting; returns a pseudonymous actor id."""
    if settings.require_api_key:
        if not x_api_key:
            raise api_error(401, "API_KEY_MISSING", "X-API-Key header is required.")
        if not any(hmac.compare_digest(x_api_key, key) for key in settings.api_keys):
            raise api_error(401, "API_KEY_INVALID", "API key is not recognised.")
    identity = x_api_key or (request.client.host if request.client else "anonymous")
    actor = "key:" + hashlib.sha256(identity.encode()).hexdigest()[:12]
    rate_limiter.hit(actor)
    return actor


def configure_logging(name: str) -> logging.Logger:
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    return logging.getLogger(name)


def load_dataset(path: Path) -> dict[str, Any]:
    """Load the JSON dataset, generating it with dataset_generator.py on first boot if allowed."""
    if not path.exists():
        if not settings.auto_generate_dataset:
            raise FileNotFoundError(f"{path} not found; run dataset_generator.py first")
        logging.getLogger("bootstrap").warning("Dataset %s missing -- generating it now", path)
        import dataset_generator

        payload = dataset_generator.build_payload(dataset_generator.DEFAULT_COUNT, dataset_generator.DEFAULT_SEED,
                                                  utcnow().replace(microsecond=0))
        dataset_generator.write_atomic(str(path), payload)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def parse_rows(model: type[BaseModel], raw: dict[str, Any], key: str) -> list[Any]:
    """Validate every record with Pydantic; refuse to boot on any invalid row."""
    if key not in raw or not isinstance(raw[key], list):
        raise ValueError(f"dataset is missing the '{key}' array")
    rows, errors = [], []
    for index, record in enumerate(raw[key]):
        try:
            rows.append(model.model_validate(record))
        except ValidationError as exc:
            first = exc.errors()[0]
            errors.append(f"{key}[{index}] {list(first.get('loc', []))}: {first.get('msg')}")
    if errors:
        raise ValueError(f"{len(errors)} invalid {key} record(s); first: {errors[:3]}")
    return rows


def _error_response(request: Request, status_code: int, code: str, message: str, details: Any = None) -> JSONResponse:
    body = ErrorEnvelope(error=ErrorBody(code=code, message=message, details=details,
                                         request_id=getattr(request.state, "request_id", None)))
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"),
                        headers={"Cache-Control": "no-store"})


def install_infra(application: FastAPI) -> None:
    """CORS, request-id/timing/security-header middleware and the uniform error envelope."""
    application.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                               allow_headers=["*"], expose_headers=["X-Request-ID", "X-Process-Time-Ms"])
    access_log = logging.getLogger("access")

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed:.2f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if "Cache-Control" not in response.headers:
            response.headers["Cache-Control"] = "no-store"
        access_log.info("%s %s -> %s %.2fms rid=%s", request.method, request.url.path, response.status_code,
                        elapsed, request_id)
        return response

    @application.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict):
            return _error_response(request, exc.status_code, exc.detail.get("code", "HTTP_ERROR"),
                                   exc.detail.get("message", "Request failed."), exc.detail.get("details"))
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        return _error_response(request, exc.status_code, code, str(exc.detail))

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
        return _error_response(request, 422, "VALIDATION_ERROR", "Request failed validation.", details)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logging.getLogger("errors").exception("Unhandled error rid=%s", getattr(request.state, "request_id", None))
        return _error_response(request, 500, "INTERNAL_ERROR", "An unexpected error occurred.")

    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logging.getLogger("security").warning("Default development API key is active -- set PARKING_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Smart Parking Availability & Dynamic Pricing"
    dataset_path: Path = BASE_DIR / "parking_inventory.json"
    signing_secret: str = Field(default="dev-parking-signing-secret-change-me", min_length=16)
    parking_tax_pct: Decimal = Field(default=Decimal("8.25"), ge=0, le=30)
    target_occupancy_low: float = Field(default=0.60, gt=0, lt=1)
    target_occupancy_high: float = Field(default=0.85, gt=0, le=1)
    multiplier_floor: float = Field(default=0.70, gt=0, le=1)
    multiplier_cap: float = Field(default=1.60, ge=1, le=5)
    sensor_stale_minutes: int = Field(default=20, ge=1)
    sensor_low_battery_pct: int = Field(default=10, ge=0, le=100)
    occupied_turnover_minutes: int = Field(default=90, ge=0, le=1440)
    free_cancellation_minutes: int = Field(default=30, ge=0)
    walking_speed_kmh: float = Field(default=4.8, gt=0)
    max_booking_horizon_days: int = Field(default=30, ge=1)

    @model_validator(mode="after")
    def _band(self) -> "Settings":
        if self.target_occupancy_low >= self.target_occupancy_high:
            raise ValueError("target_occupancy_low must be below target_occupancy_high")
        return self


settings = Settings()
logger = configure_logging("parking")
SLICE = timedelta(minutes=15)


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class FacilityType(str, Enum):
    GARAGE = "GARAGE"
    SURFACE_LOT = "SURFACE_LOT"
    ON_STREET = "ON_STREET"


class SpotType(str, Enum):
    STANDARD = "STANDARD"
    COMPACT = "COMPACT"
    EV_CHARGER = "EV_CHARGER"
    ACCESSIBLE = "ACCESSIBLE"
    MOTORCYCLE = "MOTORCYCLE"
    OVERSIZE = "OVERSIZE"


class OccupancyState(str, Enum):
    FREE = "FREE"
    OCCUPIED = "OCCUPIED"
    OUT_OF_SERVICE = "OUT_OF_SERVICE"


class EventSurcharge(StrictModel):
    name: str
    start: datetime
    end: datetime
    surcharge_flat: Decimal = Field(ge=0)


class Facility(StrictModel):
    facility_id: str = Field(pattern=r"^FAC-\d{3}$")
    name: str
    facility_type: FacilityType
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    timezone: str
    operating_hours: dict[str, str]
    levels: int = Field(ge=1, le=30)
    height_limit_m: float | None = Field(default=None, gt=1.5, le=6)
    rate_band: dict[str, Decimal]
    max_stay_minutes: int | None = Field(default=None, ge=15)
    grace_period_minutes: int = Field(ge=0, le=60)
    event_surcharges: list[EventSurcharge]
    demand_curve_weekday: list[float] = Field(min_length=24, max_length=24)
    demand_curve_weekend: list[float] = Field(min_length=24, max_length=24)

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str) -> str:
        ZoneInfo(v)
        return v


class Sensor(StrictModel):
    sensor_id: str
    sensor_type: Literal["MAGNETOMETER", "ULTRASONIC", "CAMERA"]
    battery_pct: int = Field(ge=0, le=100)
    last_heartbeat: datetime


class Reservation(StrictModel):
    reservation_id: str
    start: datetime
    end: datetime
    plate_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class Spot(StrictModel):
    spot_id: str
    facility_id: str
    level: int = Field(ge=1)
    bay_label: str
    spot_type: SpotType
    ev_charger_kw: float | None = Field(default=None, gt=0)
    ev_energy_rate_per_kwh: Decimal | None = Field(default=None, ge=0)
    length_m: float = Field(gt=0, le=20)
    sensor: Sensor
    occupancy_state: OccupancyState
    occupied_since: datetime | None
    base_rate_per_hour: Decimal = Field(ge=0)
    permit_zone: str | None
    reservations: list[Reservation]


class VehicleType(str, Enum):
    CAR = "CAR"
    SUV = "SUV"
    VAN = "VAN"
    PICKUP = "PICKUP"
    MOTORCYCLE = "MOTORCYCLE"


VEHICLE_LENGTH_M = {VehicleType.CAR: 4.6, VehicleType.SUV: 5.0, VehicleType.VAN: 6.0, VehicleType.PICKUP: 5.9,
                    VehicleType.MOTORCYCLE: 2.3}


class Availability(BaseModel):
    available: bool
    reason: str | None
    confidence: float


class PriceSlice(BaseModel):
    hour_start: datetime
    minutes: int
    predicted_occupancy: float
    multiplier: float
    amount: Decimal


class Quote(BaseModel):
    currency: str
    parking_amount: Decimal
    ev_energy_kwh: float
    ev_energy_amount: Decimal
    event_surcharge: Decimal
    tax: Decimal
    total: Decimal
    effective_hourly_rate: Decimal
    slices: list[PriceSlice]


class SpotOffer(BaseModel):
    spot_id: str
    facility_id: str
    facility_name: str
    facility_type: FacilityType
    level: int
    bay_label: str
    spot_type: SpotType
    ev_charger_kw: float | None
    distance_km: float | None
    walk_minutes: int | None
    reservable: bool
    availability: Availability
    quote: Quote


class FacilitySummary(BaseModel):
    facility_id: str
    name: str
    in_service_spots: int
    occupied: int
    live_occupancy: float
    pricing_signal: Literal["DISCOUNT", "TARGET", "SURGE"]


class SpotsPage(BaseModel):
    arrival_at: datetime
    departure_at: datetime
    data: list[SpotOffer]
    facilities: list[FacilitySummary]
    pagination: PageMeta


class VehicleSpec(StrictModel):
    vehicle_type: VehicleType = VehicleType.CAR
    height_m: float = Field(default=1.6, gt=0.8, le=4.5)
    is_ev: bool = False
    max_charge_kw: float | None = Field(default=None, gt=0, le=350)


class ReserveRequest(StrictModel):
    reservation_request_id: uuid.UUID
    spot_id: str | None = None
    facility_id: str | None = Field(default=None, pattern=r"^FAC-\d{3}$")
    preferred_spot_type: SpotType | None = None
    start: datetime
    end: datetime
    plate: str = Field(min_length=2, max_length=10)
    vehicle: VehicleSpec = Field(default_factory=VehicleSpec)
    needs_ev_charging: bool = False
    accessible_permit_id: str | None = Field(default=None, min_length=4, max_length=32)
    payment_token: str = Field(pattern=r"^tok_[A-Za-z0-9]{8,64}$")

    @field_validator("start", "end")
    @classmethod
    def _aware(cls, v: datetime) -> datetime:
        return require_aware(v, "start/end")  # type: ignore[return-value]

    @field_validator("plate")
    @classmethod
    def _plate(cls, v: str) -> str:
        cleaned = "".join(ch for ch in v.upper() if ch.isalnum())
        if not 2 <= len(cleaned) <= 8:
            raise ValueError("plate must contain 2-8 letters/digits")
        return cleaned

    @model_validator(mode="after")
    def _target(self) -> "ReserveRequest":
        if not self.spot_id and not self.facility_id:
            raise ValueError("provide spot_id or facility_id (auto-assign)")
        if self.end <= self.start:
            raise ValueError("end must be after start")
        if self.needs_ev_charging and not self.vehicle.is_ev:
            raise ValueError("needs_ev_charging requires vehicle.is_ev = true")
        return self


class AccessCredentials(BaseModel):
    gate_pin: str
    qr_payload: str
    valid_from: datetime
    valid_until: datetime


class ReserveResponse(BaseModel):
    reservation_id: str
    reservation_request_id: uuid.UUID
    idempotent_replay: bool
    spot_id: str
    facility_id: str
    facility_name: str
    bay_label: str
    level: int
    start: datetime
    end: datetime
    quote: Quote
    access: AccessCredentials
    free_cancellation_until: datetime
    grace_period_ends: datetime
    warnings: list[str]


# =========================================================================== #
# Domain engine                                                               #
# =========================================================================== #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end


def performance_multiplier(p: float) -> float:
    lo, hi = settings.target_occupancy_low, settings.target_occupancy_high
    if p >= hi:
        m = 1.25 + (p - hi) * 2.0
    elif p < lo:
        m = 1.0 - (lo - p)
    else:
        m = 1.0 + (p - lo) / (hi - lo) * 0.15
    return round(max(settings.multiplier_floor, min(settings.multiplier_cap, m)), 3)


class ParkingStore:
    def __init__(self, facilities: list[Facility], spots: list[Spot], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.facilities = {f.facility_id: f for f in facilities}
        self.spots: dict[str, Spot] = {}
        self.by_facility: dict[str, list[str]] = defaultdict(list)
        self.lock = threading.RLock()
        for s in spots:
            if s.spot_id in self.spots:
                raise ValueError(f"duplicate spot {s.spot_id}")
            if s.facility_id not in self.facilities:
                raise ValueError(f"{s.spot_id}: unknown facility")
            self.spots[s.spot_id] = s
            self.by_facility[s.facility_id].append(s.spot_id)

    def live_occupancy(self, facility_id: str) -> tuple[int, int, float]:
        ids = self.by_facility.get(facility_id, [])
        in_service = [self.spots[i] for i in ids if self.spots[i].occupancy_state != OccupancyState.OUT_OF_SERVICE]
        occupied = sum(1 for s in in_service if s.occupancy_state == OccupancyState.OCCUPIED)
        return len(in_service), occupied, (occupied / len(in_service)) if in_service else 0.0

    def enforcement_active(self, fac: Facility, local: datetime) -> bool:
        if fac.facility_type != FacilityType.ON_STREET:
            return True
        open_h, open_m = (int(x) for x in fac.operating_hours["open"].split(":"))
        close_h, close_m = (int(x) for x in fac.operating_hours["close"].split(":"))
        minutes = local.hour * 60 + local.minute
        return open_h * 60 + open_m <= minutes < close_h * 60 + close_m

    def quote(self, spot: Spot, start: datetime, end: datetime, now: datetime, ev_kw: float | None) -> Quote:
        fac = self.facilities[spot.facility_id]
        tz = ZoneInfo(fac.timezone)
        _, _, live = self.live_occupancy(fac.facility_id)
        band_lo, band_hi = fac.rate_band["min"], fac.rate_band["max"]
        slices: dict[datetime, list[Any]] = {}
        t = start
        parking = Decimal("0")
        while t < end:
            slice_end = min(t + SLICE, end)
            minutes = (slice_end - t).total_seconds() / 60
            local = t.astimezone(tz)
            curve = fac.demand_curve_weekend if local.weekday() >= 5 else fac.demand_curve_weekday
            predicted = curve[local.hour]
            if abs((t - now).total_seconds()) < 3600:
                predicted = 0.5 * predicted + 0.5 * live  # blend live sensors into the current hour
            mult = performance_multiplier(predicted)
            if self.enforcement_active(fac, local):
                hourly = spot.base_rate_per_hour * Decimal(str(mult))
                hourly = max(band_lo * Decimal(str(settings.multiplier_floor)),
                             min(band_hi * Decimal(str(settings.multiplier_cap)), hourly))
                amount = hourly * Decimal(str(minutes)) / Decimal(60)
            else:
                amount = Decimal("0")
            parking += amount
            key = t.replace(minute=0, second=0, microsecond=0)
            bucket = slices.setdefault(key, [0.0, predicted, mult, Decimal("0")])
            bucket[0] += minutes
            bucket[3] += amount
            t = slice_end
        parking = money(parking)
        hours = (end - start).total_seconds() / 3600
        kwh = 0.0
        ev_amount = Decimal("0.00")
        if ev_kw and spot.ev_charger_kw and spot.ev_energy_rate_per_kwh is not None:
            kwh = round(min(ev_kw, spot.ev_charger_kw) * hours * 0.85, 2)
            ev_amount = money(Decimal(str(kwh)) * spot.ev_energy_rate_per_kwh)
        event = Decimal("0.00")
        for ev in fac.event_surcharges:
            if overlaps(start, end, ev.start, ev.end):
                event = max(event, ev.surcharge_flat)
        tax = money((parking + event) * settings.parking_tax_pct / Decimal(100))
        total = money(parking + ev_amount + event + tax)
        eff = money(parking / Decimal(str(hours))) if hours > 0 else Decimal("0.00")
        return Quote(currency="USD", parking_amount=parking, ev_energy_kwh=kwh, ev_energy_amount=ev_amount,
                     event_surcharge=money(event), tax=tax, total=total, effective_hourly_rate=eff,
                     slices=[PriceSlice(hour_start=k, minutes=int(round(v[0])), predicted_occupancy=round(v[1], 3),
                                        multiplier=v[2], amount=money(v[3])) for k, v in sorted(slices.items())])

    def availability(self, spot: Spot, start: datetime, end: datetime, now: datetime) -> Availability:
        fac = self.facilities[spot.facility_id]
        if spot.occupancy_state == OccupancyState.OUT_OF_SERVICE:
            return Availability(available=False, reason="OUT_OF_SERVICE", confidence=1.0)
        if fac.max_stay_minutes is not None and (end - start) > timedelta(minutes=fac.max_stay_minutes):
            return Availability(available=False, reason=f"EXCEEDS_MAX_STAY_{fac.max_stay_minutes}_MIN", confidence=1.0)
        for r in spot.reservations:
            if overlaps(start, end, r.start, r.end):
                return Availability(available=False, reason="RESERVED", confidence=1.0)
        stale = now - spot.sensor.last_heartbeat > timedelta(minutes=settings.sensor_stale_minutes)
        if spot.occupancy_state == OccupancyState.OCCUPIED:
            lead = (start - now).total_seconds() / 60
            if lead < settings.occupied_turnover_minutes:
                return Availability(available=False, reason="CURRENTLY_OCCUPIED", confidence=0.9 if not stale else 0.5)
            parked_for = ((now - spot.occupied_since).total_seconds() / 60) if spot.occupied_since else 0
            return Availability(available=True, reason="EXPECTED_TURNOVER",
                                confidence=round(min(0.85, 0.55 + lead / 600 + parked_for / 1200), 2))
        return Availability(available=True, reason="SENSOR_STALE" if stale else None, confidence=0.6 if stale else 0.97)

    @staticmethod
    def compatible(spot: Spot, fac: Facility, vehicle: VehicleSpec, needs_ev: bool, accessible_permit: bool) -> str | None:
        if fac.height_limit_m is not None and vehicle.height_m > fac.height_limit_m:
            return f"VEHICLE_TOO_TALL (limit {fac.height_limit_m} m)"
        if VEHICLE_LENGTH_M[vehicle.vehicle_type] > spot.length_m:
            return "VEHICLE_TOO_LONG_FOR_BAY"
        if spot.spot_type == SpotType.MOTORCYCLE and vehicle.vehicle_type != VehicleType.MOTORCYCLE:
            return "MOTORCYCLE_ONLY"
        if spot.spot_type == SpotType.ACCESSIBLE and not accessible_permit:
            return "ACCESSIBLE_PERMIT_REQUIRED"
        if spot.spot_type == SpotType.EV_CHARGER and not needs_ev:
            return "EV_CHARGING_ONLY"
        if needs_ev and spot.spot_type != SpotType.EV_CHARGER:
            return "NO_CHARGER"
        return None


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    store: ParkingStore
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.store = ParkingStore(parse_rows(Facility, raw, "facilities"), parse_rows(Spot, raw, "spots"),
                               raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    if settings.signing_secret.startswith("dev-"):
        logger.warning("Demo signing secret in use -- set PARKING_SIGNING_SECRET in production.")
    logger.info("Loaded %d facilities, %d spots", len(state.store.facilities), len(state.store.spots))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    with state.store.lock:
        occupied = sum(1 for s in state.store.spots.values() if s.occupancy_state == OccupancyState.OCCUPIED)
        reservations = sum(len(s.reservations) for s in state.store.spots.values())
    return {"status": "ok", "version": settings.app_version, "facilities": len(state.store.facilities),
            "spots": len(state.store.spots), "occupied": occupied, "reservations": reservations,
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/parking/spots", response_model=SpotsPage, tags=["parking"])
def find_spots(
    _: Annotated[str, Depends(require_api_key)],
    lat: Annotated[float | None, Query(ge=-90, le=90)] = None,
    lon: Annotated[float | None, Query(ge=-180, le=180)] = None,
    radius_km: Annotated[float, Query(gt=0, le=20)] = 1.0,
    facility_id: Annotated[str | None, Query(pattern=r"^FAC-\d{3}$")] = None,
    arrival_at: Annotated[datetime | None, Query()] = None,
    duration_minutes: Annotated[int, Query(ge=15, le=1440)] = 120,
    spot_type: Annotated[list[SpotType] | None, Query()] = None,
    vehicle_type: Annotated[VehicleType, Query()] = VehicleType.CAR,
    vehicle_height_m: Annotated[float, Query(gt=0.8, le=4.5)] = 1.6,
    needs_ev_charging: Annotated[bool, Query()] = False,
    min_ev_kw: Annotated[float | None, Query(gt=0, le=350)] = None,
    accessible_permit: Annotated[bool, Query()] = False,
    max_total_price: Annotated[Decimal | None, Query(ge=0)] = None,
    available_only: Annotated[bool, Query()] = True,
    sort_by: Annotated[Literal["distance", "price", "confidence"], Query()] = "distance",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
) -> SpotsPage:
    if (lat is None) != (lon is None):
        raise api_error(422, "INCOMPLETE_LOCATION", "lat and lon must be supplied together")
    if lat is None and facility_id is None:
        raise api_error(422, "LOCATION_OR_FACILITY_REQUIRED", "Provide lat/lon or facility_id.")
    if facility_id and facility_id not in state.store.facilities:
        raise api_error(404, "FACILITY_NOT_FOUND", f"Unknown facility {facility_id}")
    now = utcnow()
    if arrival_at is not None and arrival_at.tzinfo is None:
        raise api_error(422, "NAIVE_DATETIME", "arrival_at must include a timezone offset")
    start = (arrival_at or now).astimezone(timezone.utc)
    end = start + timedelta(minutes=duration_minutes)
    types = set(spot_type) if spot_type else None
    vehicle = VehicleSpec(vehicle_type=vehicle_type, height_m=vehicle_height_m, is_ev=needs_ev_charging,
                          max_charge_kw=min_ev_kw)
    offers: list[SpotOffer] = []
    fac_summaries: list[FacilitySummary] = []
    with state.store.lock:
        for fac in state.store.facilities.values():
            if facility_id and fac.facility_id != facility_id:
                continue
            dist = haversine_km(lat, lon, fac.lat, fac.lon) if lat is not None else None
            if dist is not None and dist > radius_km:
                continue
            total, occ, live = state.store.live_occupancy(fac.facility_id)
            signal = "SURGE" if live >= settings.target_occupancy_high else (
                "DISCOUNT" if live < settings.target_occupancy_low else "TARGET")
            fac_summaries.append(FacilitySummary(facility_id=fac.facility_id, name=fac.name, in_service_spots=total,
                                                 occupied=occ, live_occupancy=round(live, 3),
                                                 pricing_signal=signal))  # type: ignore[arg-type]
            for sid in state.store.by_facility[fac.facility_id]:
                spot = state.store.spots[sid]
                if types and spot.spot_type not in types:
                    continue
                if min_ev_kw and (spot.ev_charger_kw or 0) < min_ev_kw:
                    continue
                incompatible = ParkingStore.compatible(spot, fac, vehicle, needs_ev_charging, accessible_permit)
                if incompatible:
                    if available_only:
                        continue
                    avail = Availability(available=False, reason=incompatible, confidence=1.0)
                else:
                    avail = state.store.availability(spot, start, end, now)
                if available_only and not avail.available:
                    continue
                quote = state.store.quote(spot, start, end, now, min_ev_kw or (spot.ev_charger_kw if needs_ev_charging else None))
                if max_total_price is not None and quote.total > max_total_price:
                    continue
                offers.append(SpotOffer(
                    spot_id=spot.spot_id, facility_id=fac.facility_id, facility_name=fac.name,
                    facility_type=fac.facility_type, level=spot.level, bay_label=spot.bay_label,
                    spot_type=spot.spot_type, ev_charger_kw=spot.ev_charger_kw,
                    distance_km=round(dist, 3) if dist is not None else None,
                    walk_minutes=int(math.ceil(dist * 1.3 / settings.walking_speed_kmh * 60)) if dist is not None else None,
                    reservable=fac.facility_type != FacilityType.ON_STREET, availability=avail, quote=quote))
    keys = {"distance": lambda o: (o.distance_km or 0, o.quote.total),
            "price": lambda o: (o.quote.total, o.distance_km or 0),
            "confidence": lambda o: (-o.availability.confidence, o.quote.total)}
    offers.sort(key=keys[sort_by])
    window, meta = paginate(offers, page, page_size)
    fac_summaries.sort(key=lambda f: f.facility_id)
    return SpotsPage(arrival_at=start, departure_at=end, data=window, facilities=fac_summaries, pagination=meta)


@app.post("/api/v1/parking/reserve", response_model=ReserveResponse, tags=["parking"])
def reserve(req: ReserveRequest, actor: Annotated[str, Depends(require_api_key)]) -> ReserveResponse:
    cached = state.idempotency.get(str(req.reservation_request_id))
    if cached is not None:
        return cached.model_copy(update={"idempotent_replay": True})
    now = utcnow()
    if req.start < now - timedelta(minutes=5):
        raise api_error(422, "START_IN_PAST", "Reservations must start in the future.")
    if req.start > now + timedelta(days=settings.max_booking_horizon_days):
        raise api_error(422, "BEYOND_BOOKING_HORIZON", f"Bookings open {settings.max_booking_horizon_days} days ahead.")
    plate_hash = hashlib.sha256(f"plate|{req.plate}".encode()).hexdigest()
    warnings: list[str] = []
    with state.store.lock:
        if req.spot_id:
            spot = state.store.spots.get(req.spot_id)
            if spot is None:
                raise api_error(404, "SPOT_NOT_FOUND", f"Unknown spot {req.spot_id}")
            candidates = [spot]
        else:
            if req.facility_id not in state.store.facilities:
                raise api_error(404, "FACILITY_NOT_FOUND", f"Unknown facility {req.facility_id}")
            candidates = [state.store.spots[i] for i in state.store.by_facility[req.facility_id]]
            def stale(s: Spot) -> bool:
                return now - s.sensor.last_heartbeat > timedelta(minutes=settings.sensor_stale_minutes)

            # Prefer the requested type, then live-verified sensors, then lower levels (shorter walk/drive).
            candidates.sort(key=lambda s: (req.preferred_spot_type is not None and s.spot_type != req.preferred_spot_type,
                                           stale(s), s.level, s.spot_id))
        chosen: Spot | None = None
        last_reason = "NO_COMPATIBLE_SPOT"
        for spot in candidates:
            fac = state.store.facilities[spot.facility_id]
            if fac.facility_type == FacilityType.ON_STREET:
                last_reason = "ON_STREET_NOT_RESERVABLE"
                continue
            if any(r.plate_hash == plate_hash and overlaps(req.start, req.end, r.start, r.end)
                   for s in state.store.spots.values() for r in s.reservations):
                raise api_error(409, "PLATE_ALREADY_BOOKED", "This vehicle already holds an overlapping reservation.")
            reason = ParkingStore.compatible(spot, fac, req.vehicle, req.needs_ev_charging,
                                             req.accessible_permit_id is not None)
            if reason:
                last_reason = reason
                continue
            avail = state.store.availability(spot, req.start, req.end, now)
            if not avail.available or avail.confidence < 0.6:
                last_reason = avail.reason or "UNAVAILABLE"
                continue
            chosen = spot
            break
        if chosen is None:
            if last_reason == "ON_STREET_NOT_RESERVABLE":
                raise api_error(409, "NOT_RESERVABLE", "On-street bays are first come, first served.",
                                {"reason": last_reason})
            code = 409 if last_reason in ("RESERVED", "CURRENTLY_OCCUPIED", "OUT_OF_SERVICE") else 422
            raise api_error(code, "SPOT_UNAVAILABLE" if code == 409 else "SPOT_INCOMPATIBLE",
                            "No bay can satisfy this reservation.", {"reason": last_reason})
        fac = state.store.facilities[chosen.facility_id]
        if now - chosen.sensor.last_heartbeat > timedelta(minutes=settings.sensor_stale_minutes):
            warnings.append("SENSOR_STALE: occupancy is not live-verified; a field check has been queued.")
        if chosen.sensor.battery_pct <= settings.sensor_low_battery_pct:
            warnings.append("SENSOR_LOW_BATTERY: maintenance ticket raised.")
        ev_kw = (req.vehicle.max_charge_kw or chosen.ev_charger_kw) if req.needs_ev_charging else None
        quote = state.store.quote(chosen, req.start, req.end, now, ev_kw)
        reservation_id = f"RSV-{uuid.uuid4().hex[:12].upper()}"
        state.store.spots[chosen.spot_id] = chosen.model_copy(update={"reservations": sorted(
            chosen.reservations + [Reservation(reservation_id=reservation_id, start=req.start, end=req.end,
                                               plate_hash=plate_hash)], key=lambda r: r.start)})
    valid_from = req.start - timedelta(minutes=fac.grace_period_minutes)
    valid_until = req.end + timedelta(minutes=fac.grace_period_minutes)
    body = json.dumps({"r": reservation_id, "s": chosen.spot_id, "f": int(valid_from.timestamp()),
                       "u": int(valid_until.timestamp())}, separators=(",", ":"))
    sig = hmac.new(settings.signing_secret.encode(), body.encode(), hashlib.sha256).hexdigest()[:32]
    response = ReserveResponse(
        reservation_id=reservation_id, reservation_request_id=req.reservation_request_id, idempotent_replay=False,
        spot_id=chosen.spot_id, facility_id=fac.facility_id, facility_name=fac.name, bay_label=chosen.bay_label,
        level=chosen.level, start=req.start, end=req.end, quote=quote,
        access=AccessCredentials(gate_pin=f"{secrets.randbelow(10 ** 6):06d}", qr_payload=f"{body}.{sig}",
                                 valid_from=valid_from, valid_until=valid_until),
        free_cancellation_until=req.start - timedelta(minutes=settings.free_cancellation_minutes),
        grace_period_ends=valid_until, warnings=warnings)
    state.idempotency.put(str(req.reservation_request_id), response)
    logger.info("reserved %s on %s %s-%s total=%s actor=%s", reservation_id, chosen.spot_id, req.start, req.end,
                quote.total, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
