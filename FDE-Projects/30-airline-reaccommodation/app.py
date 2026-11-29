"""
app.py -- Airline Disruption Re-accommodation
=============================================

FastAPI + Pydantic v2 engine for an airline's irregular-operations (IRROPS)
day. It finds the passengers a schedule disruption has broken, builds
re-protection options, allocates scarce seats by priority and estimates the
compensation and refund exposure.

* **Impact detection.** Cancellations and delays are applied to the two-day
  schedule. A booking needs rebooking when one of its segments is cancelled
  or when a connection fails the minimum connecting time (MCT): new arrival +
  MCT > next departure. The domestic MCT applies when both flights stay in one
  customs and immigration area (US, Schengen); otherwise the airport's
  international MCT applies. A delay notice without an ETA is estimated as
  new departure + scheduled block time.
* **Alternatives.** The journey is re-planned from its origin when the
  disruption was announced before the first open segment departs, otherwise
  from the connecting airport. Direct and one-stop-via-hub paths to the final
  destination honour MCT (with extra time for unaccompanied minors and
  passengers needing assistance), cabin availability and an optional,
  flagged downgrade. Paths are scored by arrival delay at the final
  destination plus penalties for stops and downgrades.
* **Priority and seat allocation.** UMNR first, then reduced-mobility and
  assistance requests (WCHR, WCHC, BLND, DPNA), elite tiers, international
  connections, families and premium cabins. Parties linked across PNRs move
  together or not at all. Seats come from live inventory and are never
  overbooked; seats on abandoned original segments are released, and a
  second pass retries anyone left unprotected.
* **Compensation.** EU261: EUR 250 / 400 / 600 by great-circle distance (up
  to 1500 km; 1500-3500 km or intra-EU over 1500 km; over 3500 km), owed for
  cancellations (unless rerouted within the Article 5 window) and for
  arrival delays of 3 h or more, halved when the rerouted arrival delay stays
  within 2 / 3 / 4 h, and not owed under extraordinary circumstances; plus
  Article 10 downgrade reimbursement (30 / 50 / 75 % of the segment fare).
  US DOT: refund eligibility for cancellations and significant changes
  (3 h domestic / 6 h international time change, extra connection,
  downgrade). Every rule value is read from the dataset.

Endpoints
---------
GET  /api/v1/disruptions/passengers   Impacted passengers with filters, alternatives and an exposure summary.
POST /api/v1/reaccommodation/plan      Build a re-accommodation plan (PREVIEW, or COMMIT to consume seats).
GET  /health                           Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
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
DEV_API_KEY = "dev-irrops-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``IRROPS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="IRROPS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set IRROPS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Airline Disruption Re-accommodation"
    dataset_path: Path = BASE_DIR / "irrops_day.json"
    min_notice_minutes: int = Field(default=45, ge=0, le=600)
    allow_earlier_departure_minutes: int = Field(default=120, ge=0, le=720)
    search_window_hours: int = Field(default=36, ge=2, le=72)
    max_stops: int = Field(default=1, ge=0, le=2)
    max_connection_hours: float = Field(default=8.0, gt=0, le=24)
    relaxed_connection_hours: float = Field(default=23.0, gt=0, le=48)
    stop_penalty_minutes: int = Field(default=45, ge=0, le=600)
    downgrade_penalty_minutes: int = Field(default=180, ge=0, le=1440)
    umnr_extra_connection_minutes: int = Field(default=30, ge=0, le=240)
    prm_extra_connection_minutes: int = Field(default=15, ge=0, le=240)
    umnr_max_stops: int = Field(default=1, ge=0, le=2)
    alternatives_per_pnr: int = Field(default=3, ge=1, le=10)
    alternatives_page_size_limit: int = Field(default=50, ge=1, le=200)
    home_carrier: str = Field(default="XZ", pattern=r"^[A-Z0-9]{2}$")
    allow_interline: bool = True
    max_plan_pnrs: int = Field(default=400, ge=1, le=2000)
    # Duty of care (EU 261/2004 Articles 8 and 9). Unit costs are illustrative.
    care_currency: Literal["USD", "EUR"] = "USD"
    eur_per_usd: float = Field(default=0.92, gt=0, le=5)
    meal_voucher_cost: Decimal = Field(default=Decimal("18.00"), ge=0, max_digits=8, decimal_places=2)
    meal_interval_minutes: int = Field(default=240, ge=30, le=1440)
    max_meal_vouchers: int = Field(default=4, ge=1, le=12)
    hotel_night_cost: Decimal = Field(default=Decimal("185.00"), ge=0, max_digits=8, decimal_places=2)
    pax_per_room: int = Field(default=2, ge=1, le=4)
    ground_transport_cost: Decimal = Field(default=Decimal("42.00"), ge=0, max_digits=8, decimal_places=2)
    pax_per_vehicle: int = Field(default=4, ge=1, le=9)
    communications_allowance: Decimal = Field(default=Decimal("6.00"), ge=0, max_digits=8, decimal_places=2)
    stranded_care_minutes: int = Field(default=720, ge=0, le=4320)
    night_hour_utc: int = Field(default=2, ge=0, le=23)
    # Involuntary denied boarding, 14 CFR 250.5. Percentages and caps are illustrative.
    dbc_exempt_hours: float = Field(default=1.0, gt=0, le=12)
    dbc_domestic_tier2_hours: float = Field(default=2.0, gt=0, le=24)
    dbc_international_tier2_hours: float = Field(default=4.0, gt=0, le=24)
    dbc_tier1_pct: int = Field(default=200, ge=0, le=1000)
    dbc_tier2_pct: int = Field(default=400, ge=0, le=1000)
    dbc_tier1_cap_usd: Decimal = Field(default=Decimal("775.00"), ge=0, max_digits=10, decimal_places=2)
    dbc_tier2_cap_usd: Decimal = Field(default=Decimal("1550.00"), ge=0, max_digits=10, decimal_places=2)

    @model_validator(mode="after")
    def _ladders(self) -> "Settings":
        if self.relaxed_connection_hours < self.max_connection_hours:
            raise ValueError("relaxed_connection_hours must not be below max_connection_hours")
        if self.dbc_domestic_tier2_hours < self.dbc_exempt_hours or self.dbc_international_tier2_hours < self.dbc_exempt_hours:
            raise ValueError("denied-boarding tier 2 thresholds must not be below the exemption threshold")
        if self.dbc_tier2_pct < self.dbc_tier1_pct or self.dbc_tier2_cap_usd < self.dbc_tier1_cap_usd:
            raise ValueError("denied-boarding tier 2 must pay at least as much as tier 1")
        return self


settings = Settings()
logger = configure_logging("irrops")

CABINS = ("J", "W", "Y")
CABIN_RANK = {"J": 3, "W": 2, "Y": 1}
PRM_SSR = {"WCHR", "WCHC", "BLND", "DPNA"}
TIER_POINTS = {"PLATINUM": 400, "GOLD": 300, "SILVER": 150, "NONE": 0}
CABIN_POINTS = {"J": 75, "W": 40, "Y": 0}
STATUSES = ("UNAFFECTED", "DELAYED", "CANCELLED_SEGMENT", "MISCONNECT", "REBOOKED", "UNPROTECTED")
ZERO = Decimal("0")

Cabin = Literal["J", "W", "Y"]
Tier = Literal["NONE", "SILVER", "GOLD", "PLATINUM"]
Ssr = Literal["UMNR", "WCHR", "WCHC", "BLND", "DPNA", "PETC"]
Status = Literal["UNAFFECTED", "DELAYED", "CANCELLED_SEGMENT", "MISCONNECT", "REBOOKED", "UNPROTECTED"]


def mins(td: timedelta) -> int:
    return int(td.total_seconds() // 60)


def great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance on a sphere of mean Earth radius 6371 km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Airport(StrictModel):
    code: str = Field(pattern=r"^[A-Z]{3}$")
    name: str
    city: str
    country: str = Field(pattern=r"^[A-Z]{2}$")
    area: str = Field(min_length=2, max_length=20, description="Customs and immigration area (US, SCHENGEN, IE)")
    eu: bool
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    hub: bool
    mct_domestic_minutes: int = Field(ge=10, le=240)
    mct_international_minutes: int = Field(ge=10, le=300)


class Flight(StrictModel):
    flight_id: str = Field(pattern=r"^[A-Z0-9]{2}\d{1,4}-\d{4}-\d{2}-\d{2}$")
    flight_number: str = Field(pattern=r"^[A-Z0-9]{2}\d{1,4}$")
    origin: str = Field(pattern=r"^[A-Z]{3}$")
    destination: str = Field(pattern=r"^[A-Z]{3}$")
    scheduled_departure_utc: datetime
    scheduled_arrival_utc: datetime
    aircraft_type: str
    capacity: dict[Cabin, int]
    seats_sold: dict[Cabin, int]

    @model_validator(mode="after")
    def _check(self) -> "Flight":
        require_aware(self.scheduled_departure_utc, "scheduled_departure_utc")
        require_aware(self.scheduled_arrival_utc, "scheduled_arrival_utc")
        if self.origin == self.destination:
            raise ValueError("origin and destination must differ")
        block = self.scheduled_arrival_utc - self.scheduled_departure_utc
        if not timedelta(minutes=20) <= block <= timedelta(hours=20):
            raise ValueError("block time must be between 20 minutes and 20 hours")
        for cabin, sold in self.seats_sold.items():
            cap = self.capacity.get(cabin)
            if cap is None or not 0 <= sold <= cap:
                raise ValueError(f"seats_sold[{cabin}] must be between 0 and the cabin capacity")
        if not self.capacity or any(v <= 0 for v in self.capacity.values()):
            raise ValueError("capacity must list at least one cabin with seats")
        return self


class Disruption(StrictModel):
    disruption_id: str
    flight_id: str
    type: Literal["CANCELLED", "DELAYED"]
    reason_code: Literal["WEATHER", "ATC", "TECHNICAL", "CREW", "ROTATION", "SECURITY", "HELD_FOR_CONNECTIONS"]
    extraordinary_circumstances: bool
    announced_utc: datetime
    new_departure_utc: datetime | None = None
    new_arrival_utc: datetime | None = None
    synthetic_actual_arrival_utc: datetime | None = None

    @model_validator(mode="after")
    def _check(self) -> "Disruption":
        require_aware(self.announced_utc, "announced_utc")
        if self.type == "CANCELLED" and (self.new_departure_utc or self.new_arrival_utc):
            raise ValueError("a cancellation carries no new times")
        if self.type == "DELAYED":
            if self.new_departure_utc is None:
                raise ValueError("a delay needs new_departure_utc")
            require_aware(self.new_departure_utc, "new_departure_utc")
            if self.new_arrival_utc is not None:
                require_aware(self.new_arrival_utc, "new_arrival_utc")
                if self.new_arrival_utc <= self.new_departure_utc:
                    raise ValueError("new_arrival_utc must be after new_departure_utc")
        return self


class Segment(StrictModel):
    flight_id: str
    origin: str = Field(pattern=r"^[A-Z]{3}$")
    destination: str = Field(pattern=r"^[A-Z]{3}$")
    cabin: Cabin


class PassengerRecord(StrictModel):
    pnr: str = Field(pattern=r"^[A-Z0-9]{6}$")
    lead_passenger: str = Field(min_length=2, max_length=80)
    party_id: str | None = None
    group_size: int = Field(ge=1, le=9)
    group_type: Literal["INDIVIDUAL", "FAMILY", "GROUP"]
    cabin: Cabin
    loyalty_tier: Tier
    ssr: list[Ssr] = Field(default_factory=list, max_length=4)
    connection_status: Literal["NONSTOP", "CONNECTING"]
    fare_paid: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    fare_currency: Literal["USD", "EUR"]
    segments: list[Segment] = Field(min_length=1, max_length=4)
    synthetic_needs_rebooking: bool | None = None
    synthetic_scenario: str | None = None
    synthetic_eu261_band_eur: int | None = None

    @model_validator(mode="after")
    def _check(self) -> "PassengerRecord":
        for a, b in zip(self.segments, self.segments[1:]):
            if a.destination != b.origin:
                raise ValueError("segments must be contiguous")
        if (self.connection_status == "CONNECTING") != (len(self.segments) > 1):
            raise ValueError("connection_status must match the number of segments")
        if len(set(self.ssr)) != len(self.ssr):
            raise ValueError("ssr codes must be unique")
        if "UMNR" in self.ssr and self.group_size != 1:
            raise ValueError("an unaccompanied minor travels on a PNR of one")
        return self


class Eu261Band(StrictModel):
    max_km: int | None = Field(default=None, gt=0)
    amount_eur: Decimal = Field(gt=0)
    reduction_threshold_minutes: int = Field(ge=0)
    downgrade_reimbursement_pct: int = Field(ge=0, le=100)


class RerouteWindow(StrictModel):
    min_notice_days: int = Field(ge=0)
    max_earlier_departure_minutes: int = Field(ge=0)
    max_later_arrival_minutes: int = Field(ge=0)


class Eu261Rules(StrictModel):
    scope: Literal["JOURNEY_ORIGIN_IN_EU", "DISRUPTED_FLIGHT_DEPARTS_EU"]
    operating_carrier_is_eu: bool
    bands: list[Eu261Band] = Field(min_length=1)
    intra_eu_over_1500_km: Eu261Band
    delay_threshold_minutes: int = Field(ge=0)
    reduction_pct: int = Field(ge=0, le=100)
    cancellation_full_exemption_notice_days: int = Field(ge=0)
    reroute_windows: list[RerouteWindow]

    @model_validator(mode="after")
    def _bands(self) -> "Eu261Rules":
        limits = [b.max_km for b in self.bands]
        if limits[-1] is not None or any(x is None for x in limits[:-1]) or limits[:-1] != sorted(limits[:-1]):
            raise ValueError("bands must ascend by max_km and end with an open band (max_km null)")
        return self


class DotRules(StrictModel):
    domestic_change_hours: float = Field(gt=0)
    international_change_hours: float = Field(gt=0)
    cancellation_triggers_refund: bool
    unprotected_triggers_refund: bool
    downgrade_is_significant: bool
    additional_connection_is_significant: bool


class CompensationRules(StrictModel):
    eu261: Eu261Rules
    us_dot: DotRules


class SegmentView(BaseModel):
    flight_id: str
    flight_number: str
    origin: str
    destination: str
    cabin: str
    scheduled_departure_utc: datetime
    scheduled_arrival_utc: datetime
    current_departure_utc: datetime
    current_arrival_utc: datetime
    flight_status: Literal["SCHEDULED", "DELAYED", "CANCELLED"]
    eta_estimated: bool


class ConnectionCheck(BaseModel):
    airport: str
    inbound_flight_id: str
    outbound_flight_id: str
    gap_minutes: int
    mct_minutes: int
    mct_type: Literal["DOMESTIC", "INTERNATIONAL"]
    ok: bool


class Care(BaseModel):
    """EU 261/2004 Article 9 right to care, priced with the carrier's unit costs."""

    entitled: bool
    mandatory_under_eu261: bool
    basis: str
    wait_minutes: int
    threshold_minutes: int
    meal_vouchers: int
    hotel_nights: int
    rooms: int
    ground_transport_trips: int
    vehicles: int
    meal_cost: Decimal
    hotel_cost: Decimal
    ground_transport_cost: Decimal
    communications_cost: Decimal
    total_cost: Decimal
    currency: str
    duties: list[str]


class DeniedBoarding(BaseModel):
    """14 CFR 250.5 involuntary denied-boarding compensation, by arrival delay."""

    applicable: bool
    basis: str
    itinerary_scope: Literal["DOMESTIC", "INTERNATIONAL", "OUT_OF_SCOPE"]
    arrival_delay_minutes: int | None
    tier: Literal["EXEMPT", "TIER_1", "TIER_2", "UNKNOWN", "OUT_OF_SCOPE"]
    percent_of_fare: int
    cap: Decimal
    unflown_fare: Decimal
    per_passenger: Decimal
    total: Decimal
    currency: str


class CostEstimate(BaseModel):
    """Carrier cost of one handling option, converted to EUR for comparison."""

    care_eur: Decimal
    eu261_compensation_eur: Decimal
    downgrade_reimbursement_eur: Decimal
    refund_eur: Decimal
    total_eur: Decimal
    denied_boarding_if_oversale_eur: Decimal


class AltSegment(BaseModel):
    flight_id: str
    flight_number: str
    marketing_carrier: str
    interline: bool
    origin: str
    destination: str
    departure_utc: datetime
    arrival_utc: datetime
    cabin: str
    downgraded: bool
    seats_available: int


class Alternative(BaseModel):
    replan_from: str
    segments: list[AltSegment]
    stops: int
    departure_utc: datetime
    arrival_utc: datetime
    arrival_delay_minutes: int
    same_day: bool
    max_layover_minutes: int
    downgraded: bool
    interline: bool
    score: int
    care: Care
    estimated_cost: CostEstimate


class Compensation(BaseModel):
    provisional: bool
    eu261_applicable: bool
    eu261_eligible: bool
    eu261_reason: str
    distance_km: int
    eu261_band_eur: Decimal | None
    eu261_reduced: bool
    eu261_per_passenger_eur: Decimal
    eu261_total_eur: Decimal
    downgrade_reimbursement: Decimal
    dot_applicable: bool
    dot_refund_eligible: bool
    dot_reasons: list[str]
    refund_estimate: Decimal
    fare_currency: str


class PassengerView(BaseModel):
    pnr: str
    lead_passenger: str
    party_id: str | None
    group_size: int
    group_type: str
    cabin: str
    loyalty_tier: str
    ssr: list[str]
    origin: str
    destination: str
    international: bool
    status: Status
    needs_rebooking: bool
    impact_reason: str
    cause_flight_id: str | None
    disruption_reason: str | None
    extraordinary_circumstances: bool | None
    final_arrival_delay_minutes: int | None
    priority_score: int
    priority_reasons: list[str]
    priority_rank: int | None
    segments: list[SegmentView]
    connections: list[ConnectionCheck]
    plan_id: str | None
    rebooked_itinerary: list[AltSegment] | None
    alternatives: list[Alternative] | None
    compensation: Compensation
    care: Care
    denied_boarding: DeniedBoarding
    estimated_cost: CostEstimate


class PassengerPage(BaseModel):
    as_of: datetime
    operating_day: str | None
    data: list[PassengerView]
    pagination: PageMeta
    summary: dict[str, Any]


class PlanRequest(StrictModel):
    idempotency_key: uuid.UUID
    mode: Literal["PREVIEW", "COMMIT"] = "PREVIEW"
    flight_ids: list[str] = Field(default_factory=list, max_length=50)
    pnrs: list[str] = Field(default_factory=list, max_length=500)
    allow_downgrade: bool = True
    max_stops: int | None = Field(default=None, ge=0, le=2)

    @field_validator("pnrs", "flight_ids")
    @classmethod
    def _norm(cls, values: list[str]) -> list[str]:
        out = [v.strip().upper() for v in values]
        if len(set(out)) != len(out):
            raise ValueError("values must be unique")
        if any(not re.fullmatch(r"[A-Z0-9-]{4,24}", v) for v in out):
            raise ValueError("identifiers may only contain letters, digits and hyphens (4 to 24 characters)")
        return out

    @model_validator(mode="after")
    def _selection(self) -> "PlanRequest":
        if not self.flight_ids and not self.pnrs:
            raise ValueError("select at least one flight_id or pnr")
        return self


class PlanItem(BaseModel):
    rank: int
    pnr: str
    party_id: str | None
    party_pnrs: list[str]
    group_size: int
    priority_score: int
    priority_reasons: list[str]
    impact: str
    outcome: Literal["PROTECTED", "UNPROTECTED"]
    replan_from: str
    itinerary: list[AltSegment]
    arrival_delay_minutes: int | None
    stops: int | None
    same_day: bool
    max_layover_minutes: int
    downgraded: bool
    seats_released: int
    pass_number: int
    unprotected_reason: str | None
    compensation: Compensation
    care: Care
    denied_boarding: DeniedBoarding
    estimated_cost: CostEstimate


class PlanResponse(BaseModel):
    idempotency_key: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    summary: dict[str, Any]
    results: list[PlanItem]
    skipped: list[dict[str, str]]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class FlightState:
    """A scheduled flight with its disruption applied."""

    def __init__(self, flight: Flight, disruption: Disruption | None) -> None:
        self.flight = flight
        self.disruption = disruption
        self.status = "SCHEDULED"
        self.dep = flight.scheduled_departure_utc
        self.arr = flight.scheduled_arrival_utc
        self.eta_estimated = False
        if disruption is not None and disruption.type == "CANCELLED":
            self.status = "CANCELLED"
        elif disruption is not None:
            self.status = "DELAYED"
            self.dep = disruption.new_departure_utc  # type: ignore[assignment]
            if disruption.new_arrival_utc is not None:
                self.arr = disruption.new_arrival_utc
            else:
                self.arr = self.dep + (flight.scheduled_arrival_utc - flight.scheduled_departure_utc)
                self.eta_estimated = True

    @property
    def fid(self) -> str:
        return self.flight.flight_id


class Impact:
    def __init__(self, status: str, index: int | None, cause: FlightState | None, connections: list[ConnectionCheck],
                 final_delay: int, reason: str) -> None:
        self.status = status
        self.index = index
        self.cause = cause
        self.connections = connections
        self.final_delay = final_delay
        self.reason = reason


class Handling:
    def __init__(self, status: str, plan_id: str, start: int, legs: list[tuple[str, str, bool]], at: datetime,
                 actor: str) -> None:
        self.status = status
        self.plan_id = plan_id
        self.start = start
        self.legs = legs
        self.at = at
        self.actor = actor


class Context:
    """Where and when a journey can be re-planned."""

    def __init__(self, start: int, origin: str, dest: str, ready: datetime, prev: FlightState | None, extra: int,
                 stops: int, orig_dep: datetime, orig_arr: datetime) -> None:
        self.start = start
        self.origin = origin
        self.dest = dest
        self.ready = ready
        self.prev = prev
        self.extra = extra
        self.stops = stops
        self.orig_dep = orig_dep
        self.orig_arr = orig_arr
        # When the duty of care starts to run: the inbound's arrival at the hub, or the original departure time.
        self.care_from = prev.arr if prev is not None else orig_dep


class Candidate:
    def __init__(self, path: list[FlightState], cabins: list[list[str]], booked: list[str], downgrades: int,
                 avail: list[int], delay: int, score: int) -> None:
        self.path = path
        self.cabins = cabins
        self.booked = booked
        self.downgrades = downgrades
        self.avail = avail
        self.delay = delay
        self.score = score


class Irrops:
    def __init__(self, airports: list[Airport], flights: list[Flight], disruptions: list[Disruption],
                 rules: CompensationRules, records: list[PassengerRecord]) -> None:
        self.airports = {a.code: a for a in airports}
        self.rules = rules
        self.lock = threading.RLock()
        by_flight: dict[str, Disruption] = {}
        for d in disruptions:
            if d.flight_id in by_flight:
                raise ValueError(f"flight {d.flight_id} has more than one disruption")
            by_flight[d.flight_id] = d
        self.flights: dict[str, FlightState] = {}
        for f in flights:
            for code in (f.origin, f.destination):
                if code not in self.airports:
                    raise ValueError(f"{f.flight_id}: unknown airport {code}")
            if f.flight_id in self.flights:
                raise ValueError(f"duplicate flight {f.flight_id}")
            self.flights[f.flight_id] = FlightState(f, by_flight.get(f.flight_id))
        unknown = set(by_flight) - set(self.flights)
        if unknown:
            raise ValueError(f"disruptions reference unknown flights: {sorted(unknown)[:5]}")
        self.by_origin: dict[str, list[FlightState]] = defaultdict(list)
        for fs in self.flights.values():
            self.by_origin[fs.flight.origin].append(fs)
        for lst in self.by_origin.values():
            lst.sort(key=lambda fs: (fs.dep, fs.fid))
        self.avail = {fid: {c: fs.flight.capacity[c] - fs.flight.seats_sold.get(c, 0) for c in fs.flight.capacity}
                      for fid, fs in self.flights.items()}
        self.records: dict[str, PassengerRecord] = {}
        self.parties: dict[str, list[str]] = defaultdict(list)
        for r in records:
            if r.pnr in self.records:
                raise ValueError(f"duplicate PNR {r.pnr}")
            for s in r.segments:
                fs = self.flights.get(s.flight_id)
                if fs is None or (fs.flight.origin, fs.flight.destination) != (s.origin, s.destination):
                    raise ValueError(f"{r.pnr}: segment {s.flight_id} does not match the schedule")
                if s.cabin not in fs.flight.capacity:
                    raise ValueError(f"{r.pnr}: cabin {s.cabin} not offered on {s.flight_id}")
            self.records[r.pnr] = r
            if r.party_id:
                self.parties[r.party_id].append(r.pnr)
        self.distance_cache: dict[tuple[str, str], float] = {}
        self.impacts = {pnr: self.assess(r) for pnr, r in self.records.items()}
        self.handled: dict[str, Handling] = {}
        self.plans_committed = 0
        self.plan_seq = 0

    # ---- geometry and rules --------------------------------------------- #
    def distance(self, a: str, b: str) -> float:
        key = (a, b)
        if key not in self.distance_cache:
            x, y = self.airports[a], self.airports[b]
            self.distance_cache[key] = great_circle_km(x.lat, x.lon, y.lat, y.lon)
        return self.distance_cache[key]

    def mct(self, inbound: Flight, outbound: Flight) -> tuple[int, str]:
        hub = self.airports[outbound.origin]
        if self.airports[inbound.origin].area == hub.area == self.airports[outbound.destination].area:
            return hub.mct_domestic_minutes, "DOMESTIC"
        return hub.mct_international_minutes, "INTERNATIONAL"

    def fs(self, seg: Segment) -> FlightState:
        return self.flights[seg.flight_id]

    def international(self, r: PassengerRecord) -> bool:
        return any(self.airports[s.origin].country != self.airports[s.destination].country for s in r.segments)

    # ---- detection ------------------------------------------------------- #
    def assess(self, r: PassengerRecord) -> Impact:
        states = [self.fs(s) for s in r.segments]
        conns: list[ConnectionCheck] = []
        first_bad = None
        for i in range(1, len(states)):
            a, b = states[i - 1], states[i]
            need, kind = self.mct(a.flight, b.flight)
            gap = mins(b.dep - a.arr)
            ok = a.status == "CANCELLED" or b.status == "CANCELLED" or a.arr + timedelta(minutes=need) <= b.dep
            conns.append(ConnectionCheck(airport=b.flight.origin, inbound_flight_id=a.fid, outbound_flight_id=b.fid,
                                         gap_minutes=gap, mct_minutes=need, mct_type=kind, ok=ok))  # type: ignore[arg-type]
            if not ok and first_bad is None:
                first_bad = i
        cancelled = next((i for i, s in enumerate(states) if s.status == "CANCELLED"), None)
        last = states[-1]
        delay = mins(last.arr - last.flight.scheduled_arrival_utc) if last.status != "CANCELLED" else 0
        if cancelled is not None:
            idx = cancelled if first_bad is None else min(cancelled, first_bad)
            cause = states[cancelled]
            return Impact("CANCELLED_SEGMENT", idx, cause, conns, 0,
                          f"{cause.fid} {cause.flight.origin}-{cause.flight.destination} is cancelled "
                          f"({cause.disruption.reason_code}).")  # type: ignore[union-attr]
        if first_bad is not None:
            inbound, outbound = states[first_bad - 1], states[first_bad]
            c = conns[first_bad - 1]
            cause = inbound if inbound.status == "DELAYED" else outbound
            eta = " (ETA estimated from block time)" if inbound.eta_estimated else ""
            return Impact("MISCONNECT", first_bad, cause, conns, 0,
                          f"Arrival {inbound.arr:%H:%MZ}{eta} leaves {c.gap_minutes} min at {c.airport} for "
                          f"{outbound.fid}; {c.mct_type.lower()} MCT is {c.mct_minutes} min.")
        delayed = next((i for i, s in enumerate(states) if s.status == "DELAYED"), None)
        if delayed is not None:
            return Impact("DELAYED", delayed, states[delayed], conns, max(0, delay),
                          f"{states[delayed].fid} delayed; connections still valid; arrival at "
                          f"{last.flight.destination} {max(0, delay)} min late.")
        return Impact("UNAFFECTED", None, None, conns, 0, "No disruption on this itinerary.")

    # ---- priority -------------------------------------------------------- #
    def priority(self, r: PassengerRecord) -> tuple[int, list[str]]:
        score, why = 0, []
        if "UMNR" in r.ssr:
            # Dominates every other component, so an unaccompanied minor is always handled first.
            score += 2000
            why.append("UMNR")
        prm = sorted(PRM_SSR & set(r.ssr))
        if prm:
            score += 800
            why.append("ASSISTANCE:" + "/".join(prm))
        if TIER_POINTS[r.loyalty_tier]:
            score += TIER_POINTS[r.loyalty_tier]
            why.append(f"TIER:{r.loyalty_tier}")
        if len(r.segments) > 1 and self.international(r):
            score += 200
            why.append("INTERNATIONAL_CONNECTION")
        if r.group_type == "FAMILY" or r.party_id:
            score += 100
            why.append("FAMILY")
        if CABIN_POINTS[r.cabin]:
            score += CABIN_POINTS[r.cabin]
            why.append(f"CABIN:{r.cabin}")
        return score, why

    def needs_rebooking(self, pnr: str) -> bool:
        h = self.handled.get(pnr)
        return self.impacts[pnr].status in ("CANCELLED_SEGMENT", "MISCONNECT") and (h is None or h.status != "REBOOKED")

    def status_of(self, pnr: str) -> str:
        h = self.handled.get(pnr)
        return h.status if h else self.impacts[pnr].status

    # ---- alternatives ---------------------------------------------------- #
    def context(self, r: PassengerRecord, members: list[PassengerRecord], max_stops: int) -> Context:
        imp = self.impacts[r.pnr]
        cause = imp.cause
        idx = imp.index or 0
        announced = (cause.disruption.announced_utc if cause is not None and cause.disruption is not None
                     else self.fs(r.segments[0]).flight.scheduled_departure_utc)
        cutoff = announced + timedelta(minutes=settings.min_notice_minutes)
        start = idx
        for i in range(idx + 1):
            if self.fs(r.segments[i]).dep >= cutoff:
                start = i
                break
        if start == 0:
            prev = None
            ready = max(cutoff, self.fs(r.segments[0]).flight.scheduled_departure_utc
                        - timedelta(minutes=settings.allow_earlier_departure_minutes))
        else:
            prev = self.fs(r.segments[start - 1])
            ready = max(cutoff, prev.arr)
        ssr = {code for m in members for code in m.ssr}
        extra = (settings.umnr_extra_connection_minutes if "UMNR" in ssr
                 else settings.prm_extra_connection_minutes if ssr & PRM_SSR else 0)
        stops = max(max_stops, len(r.segments) - start - 1)
        if "UMNR" in ssr:
            stops = min(stops, settings.umnr_max_stops)
        return Context(start, r.segments[start].origin, r.segments[-1].destination, ready, prev, extra, stops,
                       self.fs(r.segments[start]).flight.scheduled_departure_utc,
                       self.fs(r.segments[-1]).flight.scheduled_arrival_utc)

    def paths(self, ctx: Context, connection_hours: float | None = None) -> list[list[FlightState]]:
        deadline = ctx.ready + timedelta(hours=settings.search_window_hours)
        max_conn = timedelta(hours=settings.max_connection_hours if connection_hours is None else connection_hours)
        out: list[list[FlightState]] = []

        def walk(loc: str, prev: FlightState | None, earliest: datetime, path: list[FlightState], left: int,
                 seen: set[str]) -> None:
            for fs in self.by_origin.get(loc, []):
                if fs.status == "CANCELLED" or fs.dep < earliest or fs.dep > deadline:
                    continue
                if not settings.allow_interline and fs.flight.flight_number[:2] != settings.home_carrier:
                    continue
                if prev is not None:
                    need = self.mct(prev.flight, fs.flight)[0] + ctx.extra
                    if prev.arr + timedelta(minutes=need) > fs.dep:
                        continue
                    if path and fs.dep - prev.arr > max_conn:
                        continue
                dest = fs.flight.destination
                if dest == ctx.dest:
                    out.append(path + [fs])
                elif left > 0 and self.airports[dest].hub and dest not in seen:
                    walk(dest, fs, fs.arr, path + [fs], left - 1, seen | {dest})

        walk(ctx.origin, ctx.prev, ctx.ready, [], ctx.stops, {ctx.origin})
        out.sort(key=lambda p: (p[-1].arr, len(p)))
        return out[:80]

    @staticmethod
    def desired_cabin(booked: str, flight: Flight) -> str:
        offered = [c for c in CABINS if c in flight.capacity]
        for c in offered:
            if CABIN_RANK[c] <= CABIN_RANK[booked]:
                return c
        return offered[-1]

    def assign(self, path: list[FlightState], members: list[PassengerRecord], inv: dict[str, dict[str, int]],
               allow_downgrade: bool) -> tuple[list[list[str]], int, list[int]] | None:
        used: dict[tuple[str, str], int] = defaultdict(int)
        cabins: list[list[str]] = []
        steps = 0
        for m in members:
            row = []
            for fs in path:
                want = self.desired_cabin(m.cabin, fs.flight)
                options = [want] + ([c for c in CABINS if c in fs.flight.capacity and CABIN_RANK[c] < CABIN_RANK[want]]
                                    if allow_downgrade else [])
                pick = next((c for c in options if inv[fs.fid].get(c, 0) - used[(fs.fid, c)] >= m.group_size), None)
                if pick is None:
                    return None
                used[(fs.fid, pick)] += m.group_size
                # Article 10(2) counts any cabin below the one bought, including one the aircraft cannot offer.
                steps += max(0, CABIN_RANK[m.cabin] - CABIN_RANK[pick])
                row.append(pick)
            cabins.append(row)
        lead_avail = [inv[fs.fid].get(cabins[0][i], 0) for i, fs in enumerate(path)]
        return cabins, steps, lead_avail

    def candidates(self, r: PassengerRecord, members: list[PassengerRecord], ctx: Context,
                   inv: dict[str, dict[str, int]], allow_downgrade: bool,
                   connection_hours: float | None = None) -> list[Candidate]:
        sched_arr = self.fs(r.segments[-1]).flight.scheduled_arrival_utc
        out = []
        for path in self.paths(ctx, connection_hours):
            fit = self.assign(path, members, inv, allow_downgrade)
            if fit is None:
                continue
            cabins, steps, avail = fit
            delay = mins(path[-1].arr - sched_arr)
            score = (max(0, delay) + settings.stop_penalty_minutes * (len(path) - 1)
                     + settings.downgrade_penalty_minutes * steps)
            out.append(Candidate(path, cabins, [m.cabin for m in members], steps, avail, delay, score))
        out.sort(key=lambda c: (c.score, c.path[-1].arr, len(c.path), [fs.fid for fs in c.path]))
        return out

    def search(self, lead: PassengerRecord, members: list[PassengerRecord], ctx: Context,
               inv: dict[str, dict[str, int]], allow_downgrade: bool) -> list[Candidate]:
        """Normal connection windows first; only if nothing fits, allow an overnight layover (hotel priced in care)."""
        found = self.candidates(lead, members, ctx, inv, allow_downgrade)
        if found:
            return found
        return self.candidates(lead, members, ctx, inv, allow_downgrade, settings.relaxed_connection_hours)

    def legs_of(self, r: PassengerRecord, ctx: Context, c: Candidate,
                member_index: int) -> list[tuple[FlightState, str, bool]]:
        """The whole itinerary after re-planning: the retained prefix, then the new path."""
        legs: list[tuple[FlightState, str, bool]] = [(self.fs(s), s.cabin, False) for s in r.segments[:ctx.start]]
        booked = c.booked[member_index]
        for i, fs in enumerate(c.path):
            cabin = c.cabins[member_index][i]
            legs.append((fs, cabin, CABIN_RANK[cabin] < CABIN_RANK[booked]))
        return legs

    def seg_views(self, legs: list[tuple[FlightState, str, bool]], start: int,
                  avail: list[int] | None = None) -> list[AltSegment]:
        out = []
        for i, (fs, cabin, down) in enumerate(legs):
            carrier = fs.flight.flight_number[:2]
            if avail is not None and start <= i < start + len(avail):
                seats = avail[i - start]
            else:
                seats = self.avail[fs.fid].get(cabin, 0)
            out.append(AltSegment(flight_id=fs.fid, flight_number=fs.flight.flight_number, marketing_carrier=carrier,
                                  interline=carrier != settings.home_carrier, origin=fs.flight.origin,
                                  destination=fs.flight.destination, departure_utc=fs.dep, arrival_utc=fs.arr,
                                  cabin=cabin, downgraded=down, seats_available=seats))
        return out

    @staticmethod
    def max_layover(path: list[FlightState]) -> int:
        return max((mins(b.dep - a.arr) for a, b in zip(path, path[1:])), default=0)

    def alt_view(self, r: PassengerRecord, imp: Impact, ctx: Context, c: Candidate,
                 member_index: int = 0) -> Alternative:
        legs = self.legs_of(r, ctx, c, member_index)
        segs = self.seg_views(legs, ctx.start, c.avail)[ctx.start:]
        _comp, care, _dbc, cost = self.quote(r, imp, "PROTECTED", legs, ctx.start, ctx.care_from, True)
        return Alternative(replan_from=ctx.origin, segments=segs, stops=len(c.path) - 1,
                           departure_utc=c.path[0].dep, arrival_utc=c.path[-1].arr, arrival_delay_minutes=c.delay,
                           same_day=c.path[0].dep.date() == ctx.orig_dep.date(),
                           max_layover_minutes=self.max_layover(c.path), downgraded=any(s.downgraded for s in segs),
                           interline=any(s.interline for s in segs), score=c.score, care=care, estimated_cost=cost)

    # ---- compensation ---------------------------------------------------- #
    def eu261_band(self, origin: str, dest: str, dist: float) -> Eu261Band:
        rules = self.rules.eu261
        band = next(b for b in rules.bands if b.max_km is None or dist <= b.max_km)
        first_limit = rules.bands[0].max_km or 0
        if self.airports[origin].eu and self.airports[dest].eu and dist > first_limit:
            return rules.intra_eu_over_1500_km
        return band

    def eu261_scope(self, r: PassengerRecord, imp: Impact) -> tuple[bool, str]:
        rules = self.rules.eu261
        if rules.scope == "JOURNEY_ORIGIN_IN_EU":
            o, d = r.segments[0].origin, r.segments[-1].destination
            label = "journey"
        else:
            if imp.cause is None:
                return False, "No disrupted flight."
            o, d = imp.cause.flight.origin, imp.cause.flight.destination
            label = "disrupted flight"
        if self.airports[o].eu:
            return True, f"The {label} departs from an EU airport ({o})."
        if rules.operating_carrier_is_eu and self.airports[d].eu:
            return True, f"The {label} arrives in the EU on an EU carrier."
        return False, f"The {label} departs from {o}, outside the EU, on a non-EU carrier."

    def compensation(self, r: PassengerRecord, imp: Impact, outcome: str, legs: list[tuple[FlightState, str, bool]] | None,
                     start: int | None, provisional: bool) -> Compensation:
        e_rules, d_rules = self.rules.eu261, self.rules.us_dot
        first, last = self.fs(r.segments[0]).flight, self.fs(r.segments[-1]).flight
        origin, dest = first.origin, last.destination
        dist = self.distance(origin, dest)
        band = self.eu261_band(origin, dest, dist)
        applicable, scope_reason = self.eu261_scope(r, imp)
        delay: int | None = None
        if outcome == "NONE":
            # With no re-protection yet the final arrival is only known for a delay that keeps the itinerary intact.
            delay = imp.final_delay if imp.status in ("UNAFFECTED", "DELAYED") else None
        elif outcome == "PROTECTED" and legs:
            delay = mins(legs[-1][0].arr - last.scheduled_arrival_utc)
        new_part = legs[start:] if legs is not None and start is not None else []
        eligible, reduced = False, False
        if imp.status == "UNAFFECTED":
            reason = "Not disrupted."
        elif not applicable:
            reason = scope_reason
        elif imp.cause is not None and imp.cause.disruption is not None and imp.cause.disruption.extraordinary_circumstances:
            reason = (f"Extraordinary circumstances ({imp.cause.disruption.reason_code}): no compensation; care and "
                      "rerouting duties still apply.")
        elif imp.status == "CANCELLED_SEGMENT":
            cancelled = imp.cause
            notice = cancelled.flight.scheduled_departure_utc - cancelled.disruption.announced_utc  # type: ignore[union-attr]
            notice_days = notice.total_seconds() / 86400
            window = next((w for w in sorted(e_rules.reroute_windows, key=lambda w: -w.min_notice_days)
                           if notice_days >= w.min_notice_days), None)
            if notice_days >= e_rules.cancellation_full_exemption_notice_days:
                reason = f"Cancellation notified {notice_days:.0f} days ahead: no compensation."
            else:
                orig_dep = self.fs(r.segments[start if start is not None else imp.index or 0]).flight.scheduled_departure_utc
                within = (outcome == "PROTECTED" and window is not None and new_part and delay is not None
                          and new_part[0][0].dep >= orig_dep - timedelta(minutes=window.max_earlier_departure_minutes)
                          and delay < window.max_later_arrival_minutes)
                if within:
                    reason = (f"Rerouted within the Article 5 window (departs no more than "
                              f"{window.max_earlier_departure_minutes} min early, arrives {delay} min late, under "  # type: ignore[union-attr]
                              f"{window.max_later_arrival_minutes} min): no compensation.")  # type: ignore[union-attr]
                elif outcome == "PROTECTED":
                    eligible = True
                    reduced = delay is not None and delay <= band.reduction_threshold_minutes
                    reason = f"Cancellation with {notice_days * 24:.1f} h notice; rerouted arrival {delay} min late."
                elif outcome == "UNPROTECTED":
                    eligible = True
                    reason = "Cancellation with no alternative found: full amount (no Article 7(2) reduction)."
                else:
                    eligible = True
                    reason = ("Cancellation, re-protection not yet applied: full amount provisionally "
                              "(Article 7(2) may halve it once a reroute is agreed).")
        elif delay is None:
            eligible = True
            reason = ("Missed connection, no onward arrival time yet: full amount assumed until a reroute is "
                      "agreed (Article 7(2) may then halve it).")
        elif delay >= e_rules.delay_threshold_minutes:
            eligible = True
            # Article 7(2) halves the amount only when the carrier offers rerouting (Sturgeon C-402/07 for delays).
            reduced = outcome == "PROTECTED" and delay <= band.reduction_threshold_minutes
            reason = f"Arrival at {dest} {delay} min late (threshold {e_rules.delay_threshold_minutes} min)."
        else:
            reason = f"Arrival at {dest} {delay} min late, under the {e_rules.delay_threshold_minutes} min threshold."
        per_pax = band.amount_eur if eligible else ZERO
        if reduced:
            per_pax = per_pax * (100 - e_rules.reduction_pct) / 100
            reason += f" Reduced by {e_rules.reduction_pct} % (Article 7(2): rerouted arrival within {band.reduction_threshold_minutes} min)."
        total_km = sum(self.distance(s.origin, s.destination) for s in r.segments) or 1.0
        downgrade = ZERO
        if applicable and outcome == "PROTECTED":
            for fs, _cabin, down in new_part:
                if down:
                    seg_km = self.distance(fs.flight.origin, fs.flight.destination)
                    pct = self.eu261_band(fs.flight.origin, fs.flight.destination, seg_km).downgrade_reimbursement_pct
                    downgrade += r.fare_paid * Decimal(str(round(seg_km / total_km, 6))) * pct / 100
        # US DOT refund eligibility.
        codes = {s.origin for s in r.segments} | {s.destination for s in r.segments}
        if legs:
            codes |= {fs.flight.origin for fs, _c, _d in legs} | {fs.flight.destination for fs, _c, _d in legs}
        dot_applicable = any(self.airports[c].country == "US" for c in codes)
        domestic = all(self.airports[c].country == "US" for c in codes)
        threshold_h = d_rules.domestic_change_hours if domestic else d_rules.international_change_hours
        reasons: list[str] = []
        if dot_applicable and imp.status != "UNAFFECTED":
            if imp.status == "CANCELLED_SEGMENT" and d_rules.cancellation_triggers_refund:
                reasons.append("CANCELLATION")
            if outcome == "UNPROTECTED" and d_rules.unprotected_triggers_refund:
                reasons.append("NO_ALTERNATIVE")
            if outcome == "PROTECTED" and new_part and start is not None:
                orig = self.fs(r.segments[start]).flight
                if abs(new_part[0][0].dep - orig.scheduled_departure_utc) >= timedelta(hours=threshold_h):
                    reasons.append("DEPARTURE_CHANGE")
                if delay is not None and abs(delay) >= threshold_h * 60:
                    reasons.append("ARRIVAL_CHANGE")
                if d_rules.additional_connection_is_significant and legs and len(legs) > len(r.segments):
                    reasons.append("ADDITIONAL_CONNECTION")
                if d_rules.downgrade_is_significant and any(d for _f, _c, d in new_part):
                    reasons.append("DOWNGRADE")
            if outcome == "NONE" and imp.status == "DELAYED" and imp.cause is not None:
                dep_delay = mins(imp.cause.dep - imp.cause.flight.scheduled_departure_utc)
                if max(dep_delay, imp.final_delay) >= threshold_h * 60:
                    reasons.append("SIGNIFICANT_DELAY")
        refund = ZERO
        if reasons:
            from_idx = start if start is not None else (imp.index or 0)
            unflown = sum(self.distance(s.origin, s.destination) for s in r.segments[from_idx:])
            refund = r.fare_paid * Decimal(str(round(unflown / total_km, 6)))
        return Compensation(
            provisional=provisional, eu261_applicable=applicable, eu261_eligible=eligible, eu261_reason=reason,
            distance_km=round(dist), eu261_band_eur=band.amount_eur if applicable else None, eu261_reduced=reduced,
            eu261_per_passenger_eur=money(per_pax), eu261_total_eur=money(per_pax * r.group_size),
            downgrade_reimbursement=money(downgrade), dot_applicable=dot_applicable, dot_refund_eligible=bool(reasons),
            dot_reasons=reasons, refund_estimate=money(refund), fare_currency=r.fare_currency)

    # ---- duty of care, denied boarding, option cost ---------------------- #
    def journey_band(self, r: PassengerRecord) -> Eu261Band:
        o, d = r.segments[0].origin, r.segments[-1].destination
        return self.eu261_band(o, d, self.distance(o, d))

    def to_eur(self, amount: Decimal, currency: str) -> Decimal:
        """Convert to EUR for option comparison (illustrative rate, IRROPS_EUR_PER_USD)."""
        return money(amount if currency == "EUR" else amount * Decimal(str(settings.eur_per_usd)))

    def nights_between(self, start: datetime, end: datetime) -> int:
        """Hotel nights owed: the number of local-night marks the wait covers."""
        nights, day = 0, start.date()
        while day <= end.date():
            mark = datetime(day.year, day.month, day.day, settings.night_hour_utc, tzinfo=timezone.utc)
            if start <= mark < end:
                nights += 1
            day += timedelta(days=1)
        return nights

    def care(self, r: PassengerRecord, imp: Impact, applicable: bool, band: Eu261Band,
             windows: list[tuple[datetime, datetime]], at: str) -> Care:
        """Articles 8 and 9: care thresholds follow the Article 6 bands (120 / 180 / 240 min)."""
        pax = r.group_size
        threshold = band.reduction_threshold_minutes
        wait = sum(max(0, mins(end - begin)) for begin, end in windows)
        ready = windows[0][0] if windows else self.fs(r.segments[0]).flight.scheduled_departure_utc
        entitled = imp.status != "UNAFFECTED" and wait >= threshold
        meals = min(settings.max_meal_vouchers,
                    1 + (wait - threshold) // settings.meal_interval_minutes) if entitled else 0
        nights = sum(self.nights_between(begin, end) for begin, end in windows) if entitled else 0
        rooms = math.ceil(pax / settings.pax_per_room) if nights else 0
        vehicles = math.ceil(pax / settings.pax_per_vehicle) if nights else 0
        trips = 2 * nights
        meal_cost = settings.meal_voucher_cost * meals * pax
        hotel_cost = settings.hotel_night_cost * rooms * nights
        ground_cost = settings.ground_transport_cost * vehicles * trips
        comms = settings.communications_allowance if entitled else ZERO
        duties: list[str] = []
        if imp.status in ("CANCELLED_SEGMENT", "MISCONNECT") or wait >= 300:
            duties.append("ARTICLE_8_REROUTING_OR_REFUND")
        if meals:
            duties.append("ARTICLE_9_MEALS_AND_REFRESHMENTS")
        if nights:
            duties.extend(["ARTICLE_9_HOTEL", "ARTICLE_9_GROUND_TRANSPORT"])
        if entitled:
            duties.append("ARTICLE_9_COMMUNICATIONS")
        if imp.status == "UNAFFECTED":
            basis = "No disruption: no care duty."
        elif not entitled:
            basis = (f"Wait of {wait} min at {at} is under the {threshold} min Article 6 care threshold for this "
                     "distance band.")
        else:
            basis = (f"Wait of {wait} min at {at} from {ready:%Y-%m-%d %H:%MZ} (threshold {threshold} min): "
                     f"{meals} meal voucher(s), {nights} hotel night(s) in {rooms} room(s).")
        if not applicable:
            basis += (" Outside EU 261 scope: provided under the carrier's own IRROPS policy, not Article 9 "
                      "(US law has no federal duty of care).")
        return Care(entitled=entitled, mandatory_under_eu261=entitled and applicable, basis=basis, wait_minutes=wait,
                    threshold_minutes=threshold, meal_vouchers=meals, hotel_nights=nights, rooms=rooms,
                    ground_transport_trips=trips, vehicles=vehicles, meal_cost=money(meal_cost),
                    hotel_cost=money(hotel_cost), ground_transport_cost=money(ground_cost),
                    communications_cost=money(comms),
                    total_cost=money(meal_cost + hotel_cost + ground_cost + comms),
                    currency=settings.care_currency, duties=duties)

    def denied_boarding(self, r: PassengerRecord, imp: Impact, delay: int | None,
                        legs: list[tuple[FlightState, str, bool]] | None, start: int | None) -> DeniedBoarding:
        """14 CFR 250.5 denied-boarding compensation, by the delay of the alternate transportation."""
        codes = [s.origin for s in r.segments] + [s.destination for s in r.segments]
        origins = [s.origin for s in r.segments]
        if legs:
            codes += [fs.flight.origin for fs, _c, _d in legs] + [fs.flight.destination for fs, _c, _d in legs]
            origins += [fs.flight.origin for fs, _c, _d in legs]
        in_scope = any(self.airports[c].country == "US" for c in origins)
        domestic = all(self.airports[c].country == "US" for c in codes)
        cur = r.fare_currency
        fx = Decimal(str(settings.eur_per_usd)) if cur == "EUR" else Decimal("1")
        total_km = sum(self.distance(s.origin, s.destination) for s in r.segments) or 1.0
        from_idx = start if start is not None else (imp.index or 0)
        unflown_km = sum(self.distance(s.origin, s.destination) for s in r.segments[from_idx:])
        unflown = money(r.fare_paid / r.group_size * Decimal(str(round(unflown_km / total_km, 6))))
        scope: str = "DOMESTIC" if domestic else "INTERNATIONAL"
        if not in_scope or imp.status == "UNAFFECTED":
            return DeniedBoarding(
                applicable=False, itinerary_scope="OUT_OF_SCOPE", arrival_delay_minutes=delay, tier="OUT_OF_SCOPE",
                basis="Part 250 covers flights departing a US airport; this itinerary has none, or is not disrupted.",
                percent_of_fare=0, cap=ZERO, unflown_fare=unflown, per_passenger=ZERO, total=ZERO, currency=cur)
        tier2_at = (settings.dbc_domestic_tier2_hours if domestic else settings.dbc_international_tier2_hours) * 60
        note = ("Exposure if the offload is an oversale: Part 250 compensation is owed on oversold flights, not on "
                "cancellations or delays.")
        if delay is None:
            return DeniedBoarding(
                applicable=True, itinerary_scope=scope, arrival_delay_minutes=None, tier="UNKNOWN",  # type: ignore[arg-type]
                basis=f"No alternate arrival time yet, so no 250.5 tier can be set. {note}", percent_of_fare=0,
                cap=ZERO, unflown_fare=unflown, per_passenger=ZERO, total=ZERO, currency=cur)
        if delay <= settings.dbc_exempt_hours * 60:
            return DeniedBoarding(
                applicable=True, itinerary_scope=scope, arrival_delay_minutes=delay, tier="EXEMPT",  # type: ignore[arg-type]
                basis=f"Alternate transportation arrives {delay} min late, within 250.5(a)(1)'s one hour: none owed.",
                percent_of_fare=0, cap=ZERO, unflown_fare=unflown, per_passenger=ZERO, total=ZERO, currency=cur)
        if delay <= tier2_at:
            tier, pct, cap = "TIER_1", settings.dbc_tier1_pct, money(settings.dbc_tier1_cap_usd * fx)
        else:
            tier, pct, cap = "TIER_2", settings.dbc_tier2_pct, money(settings.dbc_tier2_cap_usd * fx)
        per_pax = min(cap, money(unflown * pct / 100))
        return DeniedBoarding(
            applicable=True, itinerary_scope=scope, arrival_delay_minutes=delay, tier=tier,  # type: ignore[arg-type]
            basis=(f"{scope.title()} itinerary, alternate arrives {delay} min late (tier boundary "
                   f"{int(tier2_at)} min): {pct} % of the {unflown} {cur} unflown fare, capped at {cap} {cur}. "
                   f"{note}"),
            percent_of_fare=pct, cap=cap, unflown_fare=unflown, per_passenger=per_pax,
            total=money(per_pax * r.group_size), currency=cur)

    def quote(self, r: PassengerRecord, imp: Impact, outcome: str,
              legs: list[tuple[FlightState, str, bool]] | None, start: int | None, care_from: datetime,
              provisional: bool) -> tuple[Compensation, Care, DeniedBoarding, CostEstimate]:
        """Compensation, care and denied-boarding exposure for one handling option, plus its cost in EUR."""
        comp = self.compensation(r, imp, outcome, legs, start, provisional)
        at = r.segments[start].origin if start is not None and start < len(r.segments) else r.segments[0].origin
        long_layover = timedelta(hours=settings.max_connection_hours)
        if outcome == "PROTECTED" and legs and start is not None and len(legs) > start:
            delay: int | None = mins(legs[-1][0].arr - self.fs(r.segments[-1]).flight.scheduled_arrival_utc)
            windows = [(care_from, legs[start][0].dep)]
            for (before, _c1, _d1), (after, _c2, _d2) in zip(legs[start:], legs[start + 1:]):
                if after.dep - before.arr > long_layover:
                    windows.append((before.arr, after.dep))
        elif outcome == "UNPROTECTED" or imp.status in ("CANCELLED_SEGMENT", "MISCONNECT"):
            delay = None
            windows = [(care_from, care_from + timedelta(minutes=settings.stranded_care_minutes))]
        elif imp.status == "DELAYED" and imp.cause is not None:
            delay = imp.final_delay
            windows = [(imp.cause.flight.scheduled_departure_utc, imp.cause.dep)]
        else:
            delay, windows = 0, []
        care = self.care(r, imp, comp.eu261_applicable, self.journey_band(r), windows, at)
        dbc = self.denied_boarding(r, imp, delay, legs, start)
        care_eur = self.to_eur(care.total_cost, care.currency)
        down_eur = self.to_eur(comp.downgrade_reimbursement, r.fare_currency)
        refund_eur = self.to_eur(comp.refund_estimate, r.fare_currency)
        # A refund and a reroute are alternatives, not a sum: it only enters the total when nobody is reaccommodated.
        total = care_eur + comp.eu261_total_eur + down_eur + (ZERO if outcome == "PROTECTED" else refund_eur)
        cost = CostEstimate(care_eur=care_eur, eu261_compensation_eur=comp.eu261_total_eur,
                            downgrade_reimbursement_eur=down_eur, refund_eur=refund_eur, total_eur=money(total),
                            denied_boarding_if_oversale_eur=self.to_eur(dbc.total, dbc.currency))
        return comp, care, dbc, cost

    # ---- queue, parties and views ---------------------------------------- #
    def sort_key(self, pnr: str) -> tuple[int, Decimal, str]:
        """Re-accommodation queue order: priority score, then fare per passenger, then PNR for determinism."""
        r = self.records[pnr]
        return -self.priority(r)[0], -(r.fare_paid / r.group_size), pnr

    def rank_map(self) -> dict[str, int]:
        queue = sorted((pnr for pnr in self.records if self.needs_rebooking(pnr)), key=self.sort_key)
        return {pnr: i + 1 for i, pnr in enumerate(queue)}

    def party_group(self, r: PassengerRecord) -> list[PassengerRecord]:
        """A linked party moves together: every impacted PNR of the party on the same flights."""
        if not r.party_id:
            return [r]
        key = tuple(s.flight_id for s in r.segments)
        members = [self.records[p] for p in sorted(self.parties[r.party_id])
                   if p == r.pnr or (self.needs_rebooking(p)
                                     and tuple(s.flight_id for s in self.records[p].segments) == key)]
        members.sort(key=lambda m: self.sort_key(m.pnr))
        return members

    def segment_views(self, r: PassengerRecord) -> list[SegmentView]:
        out = []
        for s in r.segments:
            fs = self.fs(s)
            out.append(SegmentView(
                flight_id=fs.fid, flight_number=fs.flight.flight_number, origin=fs.flight.origin,
                destination=fs.flight.destination, cabin=s.cabin,
                scheduled_departure_utc=fs.flight.scheduled_departure_utc,
                scheduled_arrival_utc=fs.flight.scheduled_arrival_utc, current_departure_utc=fs.dep,
                current_arrival_utc=fs.arr, flight_status=fs.status, eta_estimated=fs.eta_estimated))  # type: ignore[arg-type]
        return out

    def view(self, pnr: str, ranks: dict[str, int], include_alternatives: bool, alt_limit: int,
             allow_downgrade: bool, max_stops: int | None) -> PassengerView:
        r = self.records[pnr]
        imp = self.impacts[pnr]
        handling = self.handled.get(pnr)
        score, why = self.priority(r)
        stops = settings.max_stops if max_stops is None else max_stops
        ctx = self.context(r, self.party_group(r), stops) if imp.status != "UNAFFECTED" else None
        care_from = ctx.care_from if ctx is not None else self.fs(r.segments[0]).flight.scheduled_departure_utc
        legs: list[tuple[FlightState, str, bool]] | None = None
        start: int | None = None
        outcome = "NONE"
        itinerary: list[AltSegment] | None = None
        final_delay: int | None = None
        if handling is not None and handling.status == "REBOOKED":
            legs = [(self.flights[fid], cabin, down) for fid, cabin, down in handling.legs]
            start, outcome = handling.start, "PROTECTED"
            itinerary = self.seg_views(legs, start)
            final_delay = mins(legs[-1][0].arr - self.fs(r.segments[-1]).flight.scheduled_arrival_utc)
        elif handling is not None and handling.status == "UNPROTECTED":
            outcome = "UNPROTECTED"
        elif imp.status in ("DELAYED", "UNAFFECTED"):
            final_delay = imp.final_delay
        comp, care, dbc, cost = self.quote(r, imp, outcome, legs, start, care_from, handling is None)
        alts: list[Alternative] | None = None
        if include_alternatives and ctx is not None and self.needs_rebooking(pnr):
            members = self.party_group(r)
            inv = {fid: dict(cabins) for fid, cabins in self.avail.items()}
            for m in members:
                for s in m.segments[ctx.start:]:
                    if self.flights[s.flight_id].status != "CANCELLED":
                        inv[s.flight_id][s.cabin] = inv[s.flight_id].get(s.cabin, 0) + m.group_size
            index = members.index(r)
            lead = members[0]
            lead_ctx = self.context(lead, members, stops)
            alts = [self.alt_view(r, imp, lead_ctx, c, index)
                    for c in self.search(lead, members, lead_ctx, inv, allow_downgrade)[:alt_limit]]
        return PassengerView(
            pnr=pnr, lead_passenger=r.lead_passenger, party_id=r.party_id, group_size=r.group_size,
            group_type=r.group_type, cabin=r.cabin, loyalty_tier=r.loyalty_tier, ssr=list(r.ssr),
            origin=r.segments[0].origin, destination=r.segments[-1].destination, international=self.international(r),
            status=self.status_of(pnr), needs_rebooking=self.needs_rebooking(pnr),  # type: ignore[arg-type]
            impact_reason=imp.reason, cause_flight_id=imp.cause.fid if imp.cause else None,
            disruption_reason=imp.cause.disruption.reason_code if imp.cause and imp.cause.disruption else None,
            extraordinary_circumstances=(imp.cause.disruption.extraordinary_circumstances
                                         if imp.cause and imp.cause.disruption else None),
            final_arrival_delay_minutes=final_delay, priority_score=score, priority_reasons=why,
            priority_rank=ranks.get(pnr), segments=self.segment_views(r), connections=imp.connections,
            plan_id=handling.plan_id if handling else None, rebooked_itinerary=itinerary, alternatives=alts,
            compensation=comp, care=care, denied_boarding=dbc, estimated_cost=cost)

    # ---- planning -------------------------------------------------------- #
    def attempt(self, members: list[PassengerRecord], inv: dict[str, dict[str, int]], allow_downgrade: bool,
                max_stops: int | None) -> tuple[Context, Candidate | None, str | None]:
        """Release the abandoned seats, search, and consume the winning option's seats from ``inv``."""
        lead = members[0]
        ctx = self.context(lead, members, settings.max_stops if max_stops is None else max_stops)
        released: list[tuple[str, str, int]] = []
        for m in members:
            for s in m.segments[ctx.start:]:
                if self.flights[s.flight_id].status != "CANCELLED":
                    inv[s.flight_id][s.cabin] = inv[s.flight_id].get(s.cabin, 0) + m.group_size
                    released.append((s.flight_id, s.cabin, m.group_size))
        best = next(iter(self.search(lead, members, ctx, inv, allow_downgrade)), None)
        if best is None:
            for fid, cabin, n in released:
                inv[fid][cabin] -= n
            reason = ("NO_SEATS_IN_ALLOWED_CABINS" if self.paths(ctx, settings.relaxed_connection_hours)
                      else f"NO_OPERATING_PATH_WITHIN_{settings.search_window_hours}H")
            return ctx, None, reason
        for i, m in enumerate(members):
            for j, fs in enumerate(best.path):
                inv[fs.fid][best.cabins[i][j]] -= m.group_size
        return ctx, best, None

    def plan_items(self, members: list[PassengerRecord], ctx: Context, best: Candidate | None, rank: int,
                   reason: str | None, pass_number: int, inv: dict[str, dict[str, int]],
                   provisional: bool) -> list[tuple[PlanItem, list[tuple[str, str, bool]]]]:
        out: list[tuple[PlanItem, list[tuple[str, str, bool]]]] = []
        party = [m.pnr for m in members]
        for i, m in enumerate(members):
            imp = self.impacts[m.pnr]
            score, why = self.priority(m)
            if best is not None:
                legs = self.legs_of(m, ctx, best, i)
                freed = sum(m.group_size for s in m.segments[ctx.start:]
                            if self.flights[s.flight_id].status != "CANCELLED")
                avail = [inv[fs.fid].get(best.cabins[i][j], 0) for j, fs in enumerate(best.path)]
                segs = self.seg_views(legs, ctx.start, avail)
                comp, care, dbc, cost = self.quote(m, imp, "PROTECTED", legs, ctx.start, ctx.care_from, provisional)
                item = PlanItem(
                    rank=rank, pnr=m.pnr, party_id=m.party_id, party_pnrs=party, group_size=m.group_size,
                    priority_score=score, priority_reasons=why, impact=imp.status, outcome="PROTECTED",
                    replan_from=ctx.origin, itinerary=segs, arrival_delay_minutes=best.delay,
                    stops=len(best.path) - 1, same_day=best.path[0].dep.date() == ctx.orig_dep.date(),
                    max_layover_minutes=self.max_layover(best.path),
                    downgraded=any(s.downgraded for s in segs), seats_released=freed, pass_number=pass_number,
                    unprotected_reason=None, compensation=comp, care=care, denied_boarding=dbc, estimated_cost=cost)
                out.append((item, [(fs.fid, cabin, down) for fs, cabin, down in legs]))
            else:
                legs = [(self.fs(s), s.cabin, False) for s in m.segments]
                comp, care, dbc, cost = self.quote(m, imp, "UNPROTECTED", None, ctx.start, ctx.care_from, provisional)
                item = PlanItem(
                    rank=rank, pnr=m.pnr, party_id=m.party_id, party_pnrs=party, group_size=m.group_size,
                    priority_score=score, priority_reasons=why, impact=imp.status, outcome="UNPROTECTED",
                    replan_from=ctx.origin, itinerary=self.seg_views(legs, len(legs)), arrival_delay_minutes=None,
                    stops=None, same_day=False, max_layover_minutes=0, downgraded=False, seats_released=0,
                    pass_number=pass_number,
                    unprotected_reason=reason, compensation=comp, care=care, denied_boarding=dbc, estimated_cost=cost)
                out.append((item, []))
        return out

    def build_plan(self, selection: list[str], allow_downgrade: bool, max_stops: int | None, commit: bool,
                   actor: str) -> tuple[str, list[PlanItem], list[dict[str, str]], dict[str, Any]]:
        """Two-pass, priority-ordered seat allocation. Nothing is mutated unless ``commit`` is set."""
        with self.lock:
            skipped: list[dict[str, str]] = []
            queue: list[str] = []
            for pnr in selection:
                if self.needs_rebooking(pnr):
                    queue.append(pnr)
                else:
                    status = self.status_of(pnr)
                    skipped.append({"pnr": pnr, "reason": "ALREADY_REBOOKED" if status == "REBOOKED"
                                    else f"NOT_IMPACTED:{status}"})
            taken: set[str] = set()
            groups: list[list[PassengerRecord]] = []
            for pnr in sorted(queue, key=self.sort_key):
                if pnr in taken:
                    continue
                members = self.party_group(self.records[pnr])
                taken.update(m.pnr for m in members)
                groups.append(members)
            added = sum(len(g) for g in groups) - len(set(queue))
            self.plan_seq += 1
            plan_id = f"RAP-{self.plan_seq:05d}"
            inv = {fid: dict(cabins) for fid, cabins in self.avail.items()}
            results: list[tuple[PlanItem, list[tuple[str, str, bool]]]] = []
            pending: list[tuple[int, list[PassengerRecord]]] = []
            starts: dict[str, int] = {}
            for rank, members in enumerate(groups, start=1):
                ctx, best, reason = self.attempt(members, inv, allow_downgrade, max_stops)
                if best is None:
                    pending.append((rank, members))
                    continue
                for m in members:
                    starts[m.pnr] = ctx.start
                results.extend(self.plan_items(members, ctx, best, rank, None, 1, inv, not commit))
            second = 0
            for rank, members in pending:
                # Second pass: the seats released by the groups protected above may now close the gap.
                ctx, best, reason = self.attempt(members, inv, allow_downgrade, max_stops)
                if best is not None:
                    second += 1
                for m in members:
                    starts[m.pnr] = ctx.start
                results.extend(self.plan_items(members, ctx, best, rank, reason, 2, inv, not commit))
            negative = [(fid, cabin) for fid, cabins in inv.items() for cabin, left in cabins.items() if left < 0]
            if negative:
                raise api_error(409, "SEAT_INVENTORY_CONFLICT", "Seat allocation would oversell a cabin.",
                                {"flights": [f"{fid}/{cabin}" for fid, cabin in negative[:10]]})
            results.sort(key=lambda pair: (pair[0].rank, pair[0].pnr))
            items = [item for item, _legs in results]
            if commit:
                at = utcnow()
                for item, legs in results:
                    self.handled[item.pnr] = Handling("REBOOKED" if item.outcome == "PROTECTED" else "UNPROTECTED",
                                                      plan_id, starts.get(item.pnr, 0), legs, at, actor)
                self.avail = inv
                self.plans_committed += 1
            protected = [i for i in items if i.outcome == "PROTECTED"]
            unprotected = [i for i in items if i.outcome == "UNPROTECTED"]
            consumed: dict[str, int] = defaultdict(int)
            for item in protected:
                for seg in item.itinerary[starts.get(item.pnr, 0):]:
                    consumed[seg.cabin] += item.group_size
            delays = sorted(i.arrival_delay_minutes for i in protected if i.arrival_delay_minutes is not None)
            summary = {
                "selected_pnrs": len(set(selection)), "planned_pnrs": len(items), "groups": len(groups),
                "party_members_added": max(0, added), "protected": len(protected), "unprotected": len(unprotected),
                "passengers_protected": sum(i.group_size for i in protected),
                "passengers_unprotected": sum(i.group_size for i in unprotected),
                "protected_in_second_pass": second, "parties_moved_together": sum(1 for g in groups if len(g) > 1),
                "seats_consumed_by_cabin": dict(sorted(consumed.items())),
                "seats_released": sum(i.seats_released for i in protected),
                "downgraded_pnrs": sum(1 for i in protected if i.downgraded),
                "same_day_pnrs": sum(1 for i in protected if i.same_day),
                "median_arrival_delay_minutes": delays[len(delays) // 2] if delays else None,
                "max_arrival_delay_minutes": delays[-1] if delays else None,
                "eu261_exposure_eur": str(money(sum((i.compensation.eu261_total_eur for i in items), ZERO))),
                "downgrade_reimbursement_eur": str(money(sum((i.estimated_cost.downgrade_reimbursement_eur
                                                              for i in items), ZERO))),
                "care_cost_eur": str(money(sum((i.estimated_cost.care_eur for i in items), ZERO))),
                "refund_exposure_eur": str(money(sum((i.estimated_cost.refund_eur for i in items), ZERO))),
                "total_cost_eur": str(money(sum((i.estimated_cost.total_eur for i in items), ZERO))),
                "denied_boarding_if_oversale_eur": str(money(sum((i.estimated_cost.denied_boarding_if_oversale_eur
                                                                  for i in items), ZERO))),
            }
            return plan_id, items, skipped, summary


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Irrops
    idempotency: IdempotencyCache
    metadata: dict[str, Any]
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    rules = CompensationRules.model_validate(raw.get("compensation_rules", {}))
    state.engine = Irrops(parse_rows(Airport, raw, "airports"), parse_rows(Flight, raw, "flights"),
                          parse_rows(Disruption, raw, "disruptions"), rules,
                          parse_rows(PassengerRecord, raw, "passengers"))
    state.idempotency = IdempotencyCache()
    state.metadata = raw.get("metadata", {})
    state.started_at = utcnow()
    logger.info("Loaded %d PNRs, %d flights, %d disruptions; %d PNRs need rebooking",
                len(state.engine.records), len(state.engine.flights),
                sum(1 for fs in state.engine.flights.values() if fs.disruption is not None),
                sum(1 for p in state.engine.records if state.engine.needs_rebooking(p)))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


def data_age_hours() -> float | None:
    anchor = state.metadata.get("anchor_utc")
    if not isinstance(anchor, str):
        return None
    try:
        parsed = datetime.fromisoformat(anchor.replace("Z", "+00:00"))
    except ValueError:
        return None
    return round((utcnow() - parsed).total_seconds() / 3600, 2)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    cancelled = sum(1 for fs in engine.flights.values() if fs.status == "CANCELLED")
    delayed = sum(1 for fs in engine.flights.values() if fs.status == "DELAYED")
    return {"status": "ok", "version": settings.app_version, "pnrs": len(engine.records),
            "passengers": sum(r.group_size for r in engine.records.values()), "flights": len(engine.flights),
            "cancelled_flights": cancelled, "delayed_flights": delayed,
            "needs_rebooking": sum(1 for p in engine.records if engine.needs_rebooking(p)),
            "plans_committed": engine.plans_committed, "operating_day": state.metadata.get("operating_day"),
            "data_age_hours": data_age_hours(), "idempotency_entries": len(state.idempotency),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/disruptions/passengers", response_model=PassengerPage, tags=["disruptions"])
def disrupted_passengers(
    _: Annotated[str, Depends(require_api_key)],
    pnr: Annotated[str | None, Query(pattern=r"^[A-Za-z0-9]{6}$")] = None,
    flight_id: Annotated[str | None, Query(max_length=24)] = None,
    origin: Annotated[str | None, Query(pattern=r"^[A-Za-z]{3}$")] = None,
    destination: Annotated[str | None, Query(pattern=r"^[A-Za-z]{3}$")] = None,
    status: Annotated[list[Status] | None, Query()] = None,
    cabin: Annotated[list[Cabin] | None, Query()] = None,
    loyalty_tier: Annotated[list[Tier] | None, Query()] = None,
    ssr: Annotated[list[Ssr] | None, Query()] = None,
    group_type: Annotated[Literal["INDIVIDUAL", "FAMILY", "GROUP"] | None, Query()] = None,
    needs_rebooking: Annotated[bool | None, Query()] = None,
    eu261_eligible: Annotated[bool | None, Query()] = None,
    min_priority_score: Annotated[int | None, Query(ge=0, le=5000)] = None,
    min_arrival_delay_minutes: Annotated[int | None, Query(ge=0, le=2880)] = None,
    include_alternatives: Annotated[bool, Query()] = False,
    allow_downgrade: Annotated[bool, Query()] = True,
    max_stops: Annotated[int | None, Query(ge=0, le=2)] = None,
    sort_by: Annotated[Literal["priority", "arrival_delay", "exposure", "departure", "pnr"], Query()] = "priority",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PassengerPage:
    if include_alternatives and page_size > settings.alternatives_page_size_limit:
        raise api_error(422, "PAGE_SIZE_TOO_LARGE", "Alternatives are searched per PNR; use a smaller page.",
                        {"max_page_size": settings.alternatives_page_size_limit})
    engine = state.engine
    wanted_status = set(status) if status else None
    cabins = set(cabin) if cabin else None
    tiers = set(loyalty_tier) if loyalty_tier else None
    codes = set(ssr) if ssr else None
    with engine.lock:
        ranks = engine.rank_map()
        selected: list[str] = []
        for code, r in engine.records.items():
            if pnr and code != pnr.upper():
                continue
            if flight_id and all(s.flight_id != flight_id for s in r.segments):
                continue
            if origin and r.segments[0].origin != origin.upper():
                continue
            if destination and r.segments[-1].destination != destination.upper():
                continue
            if cabins and r.cabin not in cabins:
                continue
            if tiers and r.loyalty_tier not in tiers:
                continue
            if codes and not codes & set(r.ssr):
                continue
            if group_type and r.group_type != group_type:
                continue
            if wanted_status and engine.status_of(code) not in wanted_status:
                continue
            if needs_rebooking is not None and engine.needs_rebooking(code) != needs_rebooking:
                continue
            selected.append(code)
        rows = [engine.view(code, ranks, False, 0, allow_downgrade, max_stops) for code in selected]
        rows = [v for v in rows
                if (eu261_eligible is None or v.compensation.eu261_eligible == eu261_eligible)
                and (min_priority_score is None or v.priority_score >= min_priority_score)
                and (min_arrival_delay_minutes is None
                     or (v.final_arrival_delay_minutes or 0) >= min_arrival_delay_minutes)]
        keys = {
            "priority": lambda v: (v.priority_rank if v.priority_rank is not None else 10 ** 6, -v.priority_score,
                                   v.pnr),
            "arrival_delay": lambda v: (-(v.final_arrival_delay_minutes or 0), v.pnr),
            "exposure": lambda v: (-v.estimated_cost.total_eur, v.pnr),
            "departure": lambda v: (v.segments[0].current_departure_utc, v.pnr),
            "pnr": lambda v: (v.pnr, v.pnr),
        }
        rows.sort(key=keys[sort_by])
        window, meta = paginate(rows, page, page_size)
        if include_alternatives:
            window = [engine.view(v.pnr, ranks, True, settings.alternatives_per_pnr, allow_downgrade, max_stops)
                      for v in window]
        causes: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for v in rows:
            if v.cause_flight_id:
                causes[v.cause_flight_id][0] += 1
                causes[v.cause_flight_id][1] += v.group_size
        top = sorted(causes.items(), key=lambda kv: (-kv[1][0], kv[0]))[:5]
        summary = {
            "pnrs": len(rows), "passengers": sum(v.group_size for v in rows),
            "by_status": {s: sum(1 for v in rows if v.status == s) for s in STATUSES},
            "needs_rebooking_pnrs": sum(1 for v in rows if v.needs_rebooking),
            "needs_rebooking_passengers": sum(v.group_size for v in rows if v.needs_rebooking),
            "by_cabin": {c: sum(1 for v in rows if v.cabin == c) for c in CABINS},
            "unaccompanied_minors": sum(1 for v in rows if "UMNR" in v.ssr),
            "assistance_requests": sum(1 for v in rows if set(v.ssr) & PRM_SSR),
            "eu261_eligible_pnrs": sum(1 for v in rows if v.compensation.eu261_eligible),
            "eu261_exposure_eur": str(money(sum((v.compensation.eu261_total_eur for v in rows), ZERO))),
            "downgrade_reimbursement_eur": str(money(sum((v.estimated_cost.downgrade_reimbursement_eur
                                                          for v in rows), ZERO))),
            "care_cost_eur": str(money(sum((v.estimated_cost.care_eur for v in rows), ZERO))),
            "refund_exposure_eur": str(money(sum((v.estimated_cost.refund_eur for v in rows), ZERO))),
            "total_exposure_eur": str(money(sum((v.estimated_cost.total_eur for v in rows), ZERO))),
            "denied_boarding_if_oversale_eur": str(money(sum((v.estimated_cost.denied_boarding_if_oversale_eur
                                                              for v in rows), ZERO))),
            "top_cause_flights": [{"flight_id": fid, "pnrs": n, "passengers": pax} for fid, (n, pax) in top],
            "seats_available_by_cabin": {c: sum(cabins_left.get(c, 0) for cabins_left in engine.avail.values())
                                         for c in CABINS},
        }
    return PassengerPage(as_of=utcnow(), operating_day=state.metadata.get("operating_day"), data=window,
                         pagination=meta, summary=summary)


@app.post("/api/v1/reaccommodation/plan", response_model=PlanResponse, tags=["reaccommodation"])
def reaccommodation_plan(req: PlanRequest, actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
    key = str(req.idempotency_key)
    payload = req.model_dump(mode="json", exclude={"idempotency_key"})
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This idempotency key was used with a different payload.",
                            {"idempotency_key": key})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    engine = state.engine
    commit = req.mode == "COMMIT"
    with engine.lock:
        unknown_flights = [f for f in req.flight_ids if f not in engine.flights]
        if unknown_flights:
            raise api_error(404, "FLIGHT_NOT_FOUND", "Unknown flight ids.", {"unknown": unknown_flights[:20]})
        unknown_pnrs = [p for p in req.pnrs if p not in engine.records]
        if unknown_pnrs:
            raise api_error(404, "PNR_NOT_FOUND", "Unknown PNRs.", {"unknown": unknown_pnrs[:20]})
        selection = list(req.pnrs)
        if req.flight_ids:
            wanted = set(req.flight_ids)
            selection += [code for code, r in engine.records.items()
                          if any(s.flight_id in wanted for s in r.segments)]
        selection = list(dict.fromkeys(selection))
        if not any(engine.impacts[code].status != "UNAFFECTED" for code in selection):
            raise api_error(404, "NO_IMPACTED_PASSENGERS", "No selected passenger is affected by a disruption.",
                            {"selected_pnrs": len(selection)})
        open_queue = [code for code in selection if engine.needs_rebooking(code)]
        if commit and not open_queue:
            raise api_error(409, "ALREADY_REBOOKED", "Every selected passenger is already re-protected.",
                            {"pnrs": [code for code in selection if engine.status_of(code) == "REBOOKED"][:20]})
        if len(open_queue) > settings.max_plan_pnrs:
            raise api_error(413, "TOO_MANY_PNRS", f"At most {settings.max_plan_pnrs} PNRs per plan.",
                            {"selected": len(open_queue)})
        plan_id, items, skipped, summary = engine.build_plan(selection, req.allow_downgrade, req.max_stops, commit,
                                                             actor)
    response = PlanResponse(idempotency_key=req.idempotency_key, idempotent_replay=False, mode=req.mode,
                            committed=commit, plan_id=plan_id, summary=summary, results=items, skipped=skipped)
    state.idempotency.put(key, {"fingerprint": fingerprint, "response": response})
    logger.info("plan %s key=%s mode=%s pnrs=%d protected=%d unprotected=%d cost_eur=%s actor=%s", plan_id, key,
                req.mode, summary["planned_pnrs"], summary["protected"], summary["unprotected"],
                summary["total_cost_eur"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
