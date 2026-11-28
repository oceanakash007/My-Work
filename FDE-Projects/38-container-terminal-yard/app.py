"""
app.py -- Container Terminal Yard Planning & Crane Sequencing
=============================================================

FastAPI + Pydantic v2 service for the yard half of a container terminal: what
is stacked where, what it costs to dig a box out again, and in what order the
quay cranes and yard machines should work a vessel call or a shift.

* **Identification.** Every box is identified with ISO 6346. The check digit is
  recomputed on load (letter values A=10 upward skipping every multiple of 11,
  each character weighted by 2**position, sum modulo 11, remainder 10 mapped to
  0) and the service refuses to boot on a bad identifier.
* **Stacking.** A slot is legal only if the stack stays within the block's tier
  limit and its ground-bearing mass limit, and if no box sits on one lighter
  than itself by more than the terminal's weight tolerance (the rule that keeps
  a lift from crushing the box below and keeps the stack re-handleable).
* **Segregation.** Dangerous goods are segregated with the IMO IMDG Code 7.2.4
  segregation table. Codes 1 "away from", 2 "separated from", 3 "separated by a
  complete compartment or hold from" and 4 "separated longitudinally by an
  intervening complete compartment or hold from" are translated ashore into
  minimum slot distances, a ban on sharing a stack, and (code 4) a ban on
  sharing a yard block. Every slot has metric coordinates, so the distance is a
  real distance and not a slot-index difference.
* **Rehandles.** The work to free a box is the number of boxes above it. The
  planner moves each one to the nearest legal slot in the same block that holds
  no other box on the work list, so a box is never dug out twice in one plan
  and the reported rehandle count equals the number of containers that changed
  slot.
* **Sequencing.** For a vessel call the load list is built from the stowage
  plan: bays are worked in reverse port-of-discharge rotation order so nothing
  is buried, heaviest box first within a bay, and compatible 20 ft pairs are
  merged into twin-lift cycles. Bays are partitioned contiguously between the
  call's ship-to-shore cranes so cranes never cross. Yard moves are scheduled
  against yard cranes and straddle carriers with real travel times, with one
  machine at a time in a block aisle, and the quay crane cycle cannot start
  before the box is delivered under it.

Endpoints
---------
GET  /api/v1/yard/containers   The yard picture: slot, rehandles, dwell, holds, reefer and readiness.
POST /api/v1/yard/plan         Plan or commit a vessel-call / shift work plan and crane sequence.
GET  /health                   Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import statistics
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
DEV_API_KEY = "dev-terminal-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``TERMINAL_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="TERMINAL_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set TERMINAL_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Container Terminal Yard Planning & Crane Sequencing"
    dataset_path: Path = BASE_DIR / "yard_inventory.json"
    departure_risk_hours: float = Field(default=12.0, gt=0, le=168)
    max_plan_containers: int = Field(default=250, ge=1, le=500)
    default_shift_hours: float = Field(default=8.0, gt=0, le=24)
    rehandle_search_radius_m: float = Field(default=200.0, gt=0, le=2000)
    twin_cycle_factor: float = Field(default=1.15, ge=1.0, le=2.0)
    transfer_buffer_seconds: int = Field(default=30, ge=0, le=600)


settings = Settings()
logger = configure_logging("terminal")

FINDING_CODES = ("CUSTOMS_HOLD", "LONG_DWELL", "DEEP_REHANDLE", "REEFER_UNPLUGGED",
                 "HAZMAT_SEGREGATION_BREACH", "OVERWEIGHT_STACK", "GATE_APPOINTMENT_MISS",
                 "OUT_OF_GAUGE", "TWIN_LIFT_CANDIDATE")
DWELL_BANDS = (("0-3", 0.0, 3.0), ("4-7", 3.0, 7.0), ("8-14", 7.0, 14.0), ("15+", 14.0, 1e9))

ISO6346_LETTER_VALUES = {
    "A": 10, "B": 12, "C": 13, "D": 14, "E": 15, "F": 16, "G": 17, "H": 18, "I": 19,
    "J": 20, "K": 21, "L": 23, "M": 24, "N": 25, "O": 26, "P": 27, "Q": 28, "R": 29,
    "S": 30, "T": 31, "U": 32, "V": 34, "W": 35, "X": 36, "Y": 37, "Z": 38,
}


def iso6346_check_digit(body: str) -> int:
    """ISO 6346 clause 4.1: sum(value * 2**position) mod 11, remainder 10 mapped to 0."""
    total = 0
    for index, char in enumerate(body):
        total += (int(char) if char.isdigit() else ISO6346_LETTER_VALUES[char]) * (2 ** index)
    return (total % 11) % 10


def iso6346_valid(identifier: str) -> bool:
    if len(identifier) != 11 or not identifier[:4].isalpha() or not identifier[4:].isdigit():
        return False
    if identifier[3] not in ("U", "J", "Z") or not identifier[:3].isupper():
        return False
    return int(identifier[10]) == iso6346_check_digit(identifier[:10])


def dwell_band_of(days: float) -> str:
    for name, low, high in DWELL_BANDS:
        if low <= days < high:
            return name
    return "15+"


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Berth(StrictModel):
    berth_id: str
    chainage_start_m: float = Field(ge=0)
    chainage_end_m: float = Field(gt=0)
    depth_alongside_m: float = Field(gt=0)
    x_centre_m: float
    y_m: float


class Quay(StrictModel):
    quay_length_m: float = Field(gt=0)
    quay_y_m: float
    berths: list[Berth] = Field(min_length=1)


class Terminal(StrictModel):
    terminal_id: str
    name: str
    locode: str
    bay_pitch_m: float = Field(gt=0, le=20)
    row_pitch_m: float = Field(gt=0, le=10)
    tier_height_m: float = Field(gt=0, le=5)
    quay: Quay


class Block(StrictModel):
    block_id: str = Field(pattern=r"^[A-Z]\d$")
    block_type: Literal["DRY", "REEFER", "HAZARDOUS", "OUT_OF_GAUGE"]
    origin_x_m: float
    origin_y_m: float
    bays: int = Field(ge=1, le=80)
    rows: int = Field(ge=1, le=20)
    max_tiers: int = Field(ge=1, le=10)
    aisle_id: str
    max_stack_mass_kg: int = Field(gt=0)
    hazardous_allowed: bool
    out_of_gauge_allowed: bool
    reefer_plug_positions: list[list[int]]
    plugs_per_position: int = Field(ge=0, le=10)
    slot_count: int = Field(gt=0)


class QuayCrane(StrictModel):
    crane_id: str = Field(pattern=r"^QC-\d{2}$")
    berth_id: str
    outreach_rows: int = Field(ge=8, le=30)
    twin_lift: bool
    max_twin_weight_kg: int = Field(ge=0, le=80_000)
    rated_cycles_per_hour: int = Field(ge=5, le=60)
    hoist_speed_m_per_min: int = Field(gt=0, le=300)


class YardMachine(StrictModel):
    machine_id: str = Field(pattern=r"^(YC|SC)-\d{2}$")
    kind: Literal["RTG", "RMG", "STRADDLE"]
    home_block_id: str | None = None
    handling_seconds: int = Field(ge=20, le=600)
    travel_m_per_min: float = Field(gt=0, le=600)
    max_stack_tier: int = Field(ge=1, le=10)
    shift_start_offset_minutes: int = Field(ge=0, le=1440)


class StowageBay(StrictModel):
    bay: int = Field(ge=1, le=100)
    port_of_discharge: str = Field(pattern=r"^[A-Z]{5}$")
    slot_capacity: int = Field(ge=1, le=200)
    tiers_on_deck: int = Field(ge=1, le=12)
    tiers_below_deck: int = Field(ge=1, le=14)


class Vessel(StrictModel):
    vessel_id: str = Field(pattern=r"^VSL-\d{3}$")
    vessel_name: str
    voyage: str
    berth_id: str
    quay_crane_ids: list[str] = Field(min_length=1)
    port_rotation: list[str] = Field(min_length=1)
    berth_window_start_utc: datetime
    berth_window_end_utc: datetime
    load_cutoff_utc: datetime
    loa_m: int = Field(gt=0, le=500)
    stowage_plan: list[StowageBay] = Field(min_length=1)


class GateSlot(StrictModel):
    slot_id: str
    window_start_utc: datetime
    window_end_utc: datetime
    capacity_moves: int = Field(ge=1, le=200)


class Gate(StrictModel):
    gate_id: str
    lanes_in: int = Field(ge=1, le=40)
    lanes_out: int = Field(ge=1, le=40)
    target_turn_time_minutes: int = Field(ge=1, le=240)
    appointment_slots: list[GateSlot] = Field(min_length=1)


class Port(StrictModel):
    locode: str = Field(pattern=r"^[A-Z]{5}$")
    name: str


class SegregationTable(StrictModel):
    standard: str
    classes: list[str] = Field(min_length=2)
    matrix: dict[str, dict[str, str]]
    code_distances_m: dict[str, float]
    code_meanings: dict[str, str]
    same_stack_forbidden_codes: list[str]
    different_block_required_codes: list[str]
    note: str


class YardRules(StrictModel):
    stack_weight_tolerance_kg: int = Field(ge=0, le=20_000)
    long_dwell_days: float = Field(gt=0, le=365)
    deep_rehandle_tiers: int = Field(ge=1, le=9)
    departure_horizon_hours: float = Field(gt=0, le=720)
    reefer_default_max_unplugged_hours_frozen: float = Field(gt=0, le=72)
    reefer_default_max_unplugged_hours_chilled: float = Field(gt=0, le=72)
    segregation_same_stack_forbidden: bool
    quay_transfer_target_minutes: float = Field(gt=0, le=120)


class CostModel(StrictModel):
    currency: str
    yard_move_usd: Decimal = Field(ge=0)
    rehandle_move_usd: Decimal = Field(ge=0)
    transport_move_usd: Decimal = Field(ge=0)
    quay_lift_usd: Decimal = Field(ge=0)


class Slot(StrictModel):
    block_id: str
    bay: int = Field(ge=1, le=80)
    row: int = Field(ge=1, le=20)
    tier: int = Field(ge=1, le=10)

    def label(self) -> str:
        return f"{self.block_id}-{self.bay:02d}-{self.row}-{self.tier}"


class CustomsHold(StrictModel):
    on_hold: bool
    reason: str | None = None
    placed_utc: datetime | None = None
    expected_release_utc: datetime | None = None


class ReeferState(StrictModel):
    set_point_c: float = Field(ge=-40, le=30)
    last_reading_c: float = Field(ge=-60, le=60)
    plugged_in: bool
    unplugged_since_utc: datetime | None = None
    max_unplugged_hours: float = Field(gt=0, le=72)
    commodity: str


class DangerousGoods(StrictModel):
    imo_class: str
    un_number: str = Field(pattern=r"^UN\d{4}$")
    proper_shipping_name: str
    packing_group: Literal["I", "II", "III"] | None = None
    flashpoint_c: float | None = None
    marine_pollutant: bool
    net_explosive_quantity_kg: float | None = None


class OutOfGauge(StrictModel):
    over_height_cm: int = Field(ge=0, le=300)
    over_width_cm: int = Field(ge=0, le=300)
    over_length_cm: int = Field(ge=0, le=300)


class TruckAppointment(StrictModel):
    appointment_id: str
    slot_id: str
    window_start_utc: datetime
    window_end_utc: datetime


class Departure(StrictModel):
    mode: Literal["VESSEL", "RAIL", "TRUCK"]
    vessel_id: str | None = None
    voyage: str | None = None
    rail_service_id: str | None = None
    truck_appointment: TruckAppointment | None = None
    planned_departure_utc: datetime


class Container(StrictModel):
    container_id: str = Field(pattern=r"^[A-Z]{4}\d{7}$")
    owner_code: str = Field(pattern=r"^[A-Z]{3}$")
    iso_size_type: str = Field(pattern=r"^[0-9A-Z]{4}$")
    size_ft: Literal[20, 40, 45]
    height_class: Literal["STANDARD", "HIGH_CUBE"]
    type_code: Literal["DRY", "REEFER", "TANK", "FLAT_RACK", "OPEN_TOP"]
    gross_weight_kg: int = Field(gt=0, le=45_000)
    tare_weight_kg: int = Field(gt=0, le=12_000)
    max_gross_weight_kg: int = Field(gt=0, le=45_000)
    port_of_discharge: str = Field(pattern=r"^[A-Z]{5}$")
    port_of_discharge_name: str
    inbound_vessel_id: str | None = None
    inbound_voyage: str | None = None
    arrival_mode: Literal["VESSEL", "RAIL", "TRUCK"]
    arrival_utc: datetime
    dwell_days: float = Field(ge=0, le=400)
    current_slot: Slot | None = None
    customs_hold: CustomsHold
    reefer: ReeferState | None = None
    dangerous_goods: DangerousGoods | None = None
    out_of_gauge: OutOfGauge | None = None
    departure: Departure
    synthetic_scenario: str
    departed_utc: datetime | None = None


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class SegregationConflict(BaseModel):
    other_container_id: str
    other_imo_class: str
    code: str
    code_meaning: str
    required_distance_m: float
    actual_distance_m: float
    same_stack: bool


class ReeferMonitor(BaseModel):
    set_point_c: float
    last_reading_c: float
    plugged_in: bool
    hours_unplugged: float | None
    max_unplugged_hours: float
    plug_available_in_slot: bool
    alarm: bool


class ContainerView(BaseModel):
    container_id: str
    iso_size_type: str
    size_ft: int
    type_code: str
    gross_weight_kg: int
    port_of_discharge: str
    in_yard: bool
    slot: str | None
    block_id: str | None
    bay: int | None
    row: int | None
    tier: int | None
    rehandles_required: int
    boxes_above: list[str]
    blocked_by_held_container: bool
    dwell_days: float
    dwell_band: str
    customs_hold: bool
    customs_hold_reason: str | None
    reefer: ReeferMonitor | None
    hazardous: bool
    imo_class: str | None
    un_number: str | None
    segregation_compliant: bool
    segregation_conflicts: list[SegregationConflict]
    stack_weight_compliant: bool
    out_of_gauge: bool
    departure_mode: str
    departure_vessel_id: str | None
    departure_voyage: str | None
    planned_departure_utc: datetime
    hours_to_departure: float
    appointment_window_end_utc: datetime | None
    twin_lift_candidate: bool
    twin_lift_partner_id: str | None
    readiness: Literal["READY", "AT_RISK", "BLOCKED", "NOT_DUE", "DEPARTED"]
    readiness_reasons: list[str]
    findings: list[str]


class ContainerPage(BaseModel):
    as_of: datetime
    data: list[ContainerView]
    pagination: PageMeta
    summary: dict[str, Any]


class PlanRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    vessel_id: str | None = Field(default=None, pattern=r"^VSL-\d{3}$")
    block_ids: list[str] | None = Field(default=None, max_length=16)
    shift_start_utc: datetime | None = None
    shift_hours: float | None = Field(default=None, gt=0, le=24)
    max_containers: int | None = Field(default=None, ge=1, le=400)

    @field_validator("shift_start_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "shift_start_utc")

    @model_validator(mode="after")
    def _scope(self) -> "PlanRequest":
        if not self.vessel_id and not self.block_ids:
            raise ValueError("provide vessel_id (a vessel call) or block_ids (a yard shift)")
        return self


class MoveView(BaseModel):
    move_id: str
    sequence_no: int
    container_id: str
    kind: Literal["REHANDLE", "RETRIEVAL", "TRANSPORT"]
    machine_id: str
    machine_kind: str
    block_id: str
    aisle_id: str | None
    from_slot: str
    to_slot: str | None
    destination: str
    distance_m: float
    start_utc: datetime
    end_utc: datetime
    duration_seconds: float
    reason: str
    cost_usd: Decimal


class CycleView(BaseModel):
    cycle_id: str
    sequence_no: int
    kind: Literal["SINGLE", "TWIN"]
    container_ids: list[str]
    vessel_bay: int | None
    port_of_discharge: str
    total_weight_kg: int
    yard_ready_utc: datetime
    start_utc: datetime
    end_utc: datetime
    duration_seconds: float
    rehandle_moves: int
    move_ids: list[str]


class QueueView(BaseModel):
    crane_id: str | None
    channel: Literal["VESSEL", "RAIL", "TRUCK"]
    berth_id: str | None
    bays: list[int]
    cycles: list[CycleView]
    container_moves: int
    span_hours: float
    moves_per_hour: float


class UnplannedView(BaseModel):
    container_id: str
    binding_constraint: str
    detail: str


class PlanMetrics(BaseModel):
    containers_in_scope: int
    containers_planned: int
    containers_unplanned: int
    crane_cycles: int
    twin_cycles: int
    container_moves: int
    rehandle_moves: int
    retrieval_moves: int
    transport_moves: int
    rehandles_per_container: float
    plan_start_utc: datetime | None
    plan_end_utc: datetime | None
    span_hours: float
    gross_moves_per_hour: float
    moves_per_hour_by_crane: dict[str, float]
    rehandle_cost_usd: Decimal
    total_cost_usd: Decimal
    currency: str


class PlanResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["PLAN", "COMMIT"]
    committed: bool
    commit_id: str | None
    as_of: datetime
    scope: dict[str, Any]
    queues: list[QueueView]
    moves: list[MoveView]
    unplanned: list[UnplannedView]
    metrics: PlanMetrics
    warnings: list[str]


# =========================================================================== #
# Yard state                                                                  #
# =========================================================================== #
Cell = tuple[str, int, int]


class Yard:
    """The loaded terminal: static layout plus the live stacking state."""

    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.terminal = Terminal.model_validate(raw["terminal"])
        self.blocks: dict[str, Block] = {b.block_id: b for b in parse_rows(Block, raw, "blocks")}
        self.quay_cranes: dict[str, QuayCrane] = {c.crane_id: c
                                                  for c in parse_rows(QuayCrane, raw, "quay_cranes")}
        self.machines: dict[str, YardMachine] = {m.machine_id: m
                                                 for m in parse_rows(YardMachine, raw, "yard_machines")}
        self.vessels: dict[str, Vessel] = {v.vessel_id: v for v in parse_rows(Vessel, raw, "vessels")}
        self.gate = Gate.model_validate(raw["gate"])
        self.ports = {p.locode: p.name for p in parse_rows(Port, raw, "ports")}
        self.segregation = SegregationTable.model_validate(raw["segregation"])
        self.rules = YardRules.model_validate(raw["rules"])
        self.costs = CostModel.model_validate(raw["cost_model"])
        self.containers: dict[str, Container] = {}
        self.berths = {b.berth_id: b for b in self.terminal.quay.berths}
        self.lock = threading.RLock()
        self.occupancy: dict[Cell, dict[int, str]] = {}
        self.bookings: list[dict[str, Any]] = []
        self.committed_scopes: dict[str, str] = {}
        self.commits: dict[str, dict[str, Any]] = {}
        anchor = self.metadata.get("anchor_utc")
        self.as_of = (datetime.fromisoformat(str(anchor).replace("Z", "+00:00"))
                      if anchor else utcnow()).astimezone(timezone.utc)
        self.twin_capacity = max((c.max_twin_weight_kg for c in self.quay_cranes.values() if c.twin_lift),
                                 default=0)
        for container in parse_rows(Container, raw, "containers"):
            if container.container_id in self.containers:
                raise ValueError(f"duplicate container {container.container_id}")
            if not iso6346_valid(container.container_id):
                raise ValueError(f"{container.container_id}: invalid ISO 6346 check digit")
            self.containers[container.container_id] = container
            slot = container.current_slot
            if slot is None:
                continue
            block = self.blocks.get(slot.block_id)
            if block is None:
                raise ValueError(f"{container.container_id}: unknown block {slot.block_id}")
            if slot.bay > block.bays or slot.row > block.rows or slot.tier > block.max_tiers:
                raise ValueError(f"{container.container_id}: slot outside {block.block_id}")
            cell = (slot.block_id, slot.bay, slot.row)
            tiers = self.occupancy.setdefault(cell, {})
            if slot.tier in tiers:
                raise ValueError(f"slot {slot.label()} occupied twice")
            tiers[slot.tier] = container.container_id
        for vessel in self.vessels.values():
            unknown = [c for c in vessel.quay_crane_ids if c not in self.quay_cranes]
            if unknown:
                raise ValueError(f"{vessel.vessel_id}: unknown quay cranes {unknown}")
        self.plug_positions: dict[str, set[tuple[int, int]]] = {
            b.block_id: {(p[0], p[1]) for p in b.reefer_plug_positions} for b in self.blocks.values()}

    # -- geometry ---------------------------------------------------------- #
    def point(self, block_id: str, bay: int, row: int) -> tuple[float, float]:
        block = self.blocks[block_id]
        return (block.origin_x_m + (bay - 1) * self.terminal.bay_pitch_m,
                block.origin_y_m + (row - 1) * self.terminal.row_pitch_m)

    def slot_point(self, slot: Slot) -> tuple[float, float]:
        return self.point(slot.block_id, slot.bay, slot.row)

    def distance(self, a: Slot, b: Slot) -> float:
        ax, ay = self.slot_point(a)
        bx, by = self.slot_point(b)
        return math.hypot(ax - bx, ay - by)

    # -- dangerous goods --------------------------------------------------- #
    def seg_code(self, class_a: str | None, class_b: str | None) -> str:
        if not class_a or not class_b or class_a == class_b:
            return "X"
        return self.segregation.matrix.get(class_a, {}).get(class_b, "X")

    def seg_required_distance(self, code: str) -> float:
        return self.segregation.code_distances_m.get(code, 0.0)

    def seg_conflict(self, class_a: str, slot_a: Slot, class_b: str, slot_b: Slot
                     ) -> tuple[str, float, float, bool] | None:
        """Return (code, required_m, actual_m, same_stack) when the pair is segregated too closely."""
        code = self.seg_code(class_a, class_b)
        if code == "X":
            return None
        same_stack = (slot_a.block_id, slot_a.bay, slot_a.row) == (slot_b.block_id, slot_b.bay, slot_b.row)
        required = self.seg_required_distance(code)
        actual = self.distance(slot_a, slot_b)
        breach = actual + 1e-9 < required
        if same_stack and code in self.segregation.same_stack_forbidden_codes:
            breach = True
        if code in self.segregation.different_block_required_codes and slot_a.block_id == slot_b.block_id:
            breach = True
        if not breach:
            return None
        return (code, required, actual, same_stack)

    # -- stack helpers ------------------------------------------------------ #
    def stack_of(self, cell: Cell) -> dict[int, str]:
        return self.occupancy.get(cell, {})

    def boxes_above(self, container: Container) -> list[str]:
        slot = container.current_slot
        if slot is None:
            return []
        tiers = self.stack_of((slot.block_id, slot.bay, slot.row))
        return [tiers[t] for t in sorted(tiers) if t > slot.tier]

    def in_yard(self) -> list[Container]:
        return [c for c in self.containers.values() if c.current_slot is not None]


# =========================================================================== #
# Assessment of the yard picture                                              #
# =========================================================================== #
def segregation_map(yard: Yard) -> dict[str, list[SegregationConflict]]:
    """Every pair of dangerous-goods boxes that breaches the IMDG table ashore."""
    hazardous = [c for c in yard.in_yard() if c.dangerous_goods is not None]
    conflicts: dict[str, list[SegregationConflict]] = defaultdict(list)
    for index, first in enumerate(hazardous):
        for second in hazardous[index + 1:]:
            if first.dangerous_goods is None or second.dangerous_goods is None:
                continue
            if first.current_slot is None or second.current_slot is None:
                continue
            outcome = yard.seg_conflict(first.dangerous_goods.imo_class, first.current_slot,
                                        second.dangerous_goods.imo_class, second.current_slot)
            if outcome is None:
                continue
            code, required, actual, same_stack = outcome
            meaning = yard.segregation.code_meanings.get(code, code)
            conflicts[first.container_id].append(SegregationConflict(
                other_container_id=second.container_id, other_imo_class=second.dangerous_goods.imo_class,
                code=code, code_meaning=meaning, required_distance_m=round(required, 2),
                actual_distance_m=round(actual, 2), same_stack=same_stack))
            conflicts[second.container_id].append(SegregationConflict(
                other_container_id=first.container_id, other_imo_class=first.dangerous_goods.imo_class,
                code=code, code_meaning=meaning, required_distance_m=round(required, 2),
                actual_distance_m=round(actual, 2), same_stack=same_stack))
    return conflicts


def twin_map(yard: Yard) -> dict[str, str]:
    """Pairs of 20 ft boxes for the same vessel and port in adjacent cells of one tier."""
    cells: dict[tuple[str, int, int], list[Container]] = defaultdict(list)
    for container in yard.in_yard():
        slot = container.current_slot
        if slot is not None and container.size_ft == 20 and container.departure.mode == "VESSEL":
            cells[(slot.block_id, slot.bay, slot.tier)].append(container)
    partners: dict[str, str] = {}
    for group in cells.values():
        for index, first in enumerate(group):
            for second in group[index + 1:]:
                if first.departure.vessel_id != second.departure.vessel_id:
                    continue
                if first.port_of_discharge != second.port_of_discharge:
                    continue
                if first.current_slot is None or second.current_slot is None:
                    continue
                if abs(first.current_slot.row - second.current_slot.row) != 1:
                    continue
                if first.gross_weight_kg + second.gross_weight_kg > yard.twin_capacity:
                    continue
                partners.setdefault(first.container_id, second.container_id)
                partners.setdefault(second.container_id, first.container_id)
    return partners


def assess(yard: Yard, container: Container, conflicts: list[SegregationConflict],
           twin_partner: str | None) -> ContainerView:
    now = yard.as_of
    rules = yard.rules
    slot = container.current_slot
    findings: list[str] = []
    reasons: list[str] = []
    above = yard.boxes_above(container)
    blocked_by_hold = any(yard.containers[cid].customs_hold.on_hold for cid in above)
    departure = container.departure
    hours = (departure.planned_departure_utc - now).total_seconds() / 3600.0
    if container.customs_hold.on_hold:
        findings.append("CUSTOMS_HOLD")
        reasons.append(f"customs hold: {container.customs_hold.reason}")
    if container.dwell_days > rules.long_dwell_days:
        findings.append("LONG_DWELL")
    if container.out_of_gauge:
        findings.append("OUT_OF_GAUGE")
    if slot is not None and len(above) >= rules.deep_rehandle_tiers and hours <= rules.departure_horizon_hours:
        findings.append("DEEP_REHANDLE")
        reasons.append(f"{len(above)} boxes on top and {hours:.1f} h to departure")
    monitor: ReeferMonitor | None = None
    if container.reefer is not None:
        state = container.reefer
        unplugged: float | None = None
        if not state.plugged_in and state.unplugged_since_utc is not None:
            unplugged = (now - state.unplugged_since_utc).total_seconds() / 3600.0
        alarm = unplugged is not None and unplugged > state.max_unplugged_hours
        plug = slot is not None and (slot.bay, slot.row) in yard.plug_positions.get(slot.block_id, set()) \
            and slot.tier <= yard.blocks[slot.block_id].plugs_per_position
        monitor = ReeferMonitor(set_point_c=state.set_point_c, last_reading_c=state.last_reading_c,
                                plugged_in=state.plugged_in,
                                hours_unplugged=round(unplugged, 2) if unplugged is not None else None,
                                max_unplugged_hours=state.max_unplugged_hours,
                                plug_available_in_slot=plug, alarm=alarm)
        if alarm:
            findings.append("REEFER_UNPLUGGED")
            reasons.append(f"reefer off power {unplugged:.1f} h (limit {state.max_unplugged_hours} h)")
    appointment = departure.truck_appointment
    if departure.mode == "TRUCK" and appointment is not None and slot is not None \
            and appointment.window_end_utc < now:
        findings.append("GATE_APPOINTMENT_MISS")
        reasons.append("truck appointment window closed with the box still in the yard")
    stack_ok = True
    if slot is not None:
        tiers = yard.stack_of((slot.block_id, slot.bay, slot.row))
        below_id = tiers.get(slot.tier - 1)
        if below_id is not None:
            below = yard.containers[below_id]
            if container.gross_weight_kg > below.gross_weight_kg + rules.stack_weight_tolerance_kg:
                stack_ok = False
                reasons.append(f"{container.gross_weight_kg} kg on {below.gross_weight_kg} kg below")
        mass = sum(yard.containers[cid].gross_weight_kg for cid in tiers.values())
        if mass > yard.blocks[slot.block_id].max_stack_mass_kg:
            stack_ok = False
            reasons.append(f"stack mass {mass} kg over the block limit")
        if not stack_ok:
            findings.append("OVERWEIGHT_STACK")
    if conflicts:
        findings.append("HAZMAT_SEGREGATION_BREACH")
        reasons.append(f"{len(conflicts)} IMDG segregation breach(es)")
    if twin_partner:
        findings.append("TWIN_LIFT_CANDIDATE")
    if slot is None:
        readiness = "DEPARTED"
    elif container.customs_hold.on_hold or blocked_by_hold or conflicts or (monitor and monitor.alarm):
        readiness = "BLOCKED"
        if blocked_by_hold:
            reasons.append("a held container sits on top")
    elif "GATE_APPOINTMENT_MISS" in findings or hours < 0:
        readiness = "AT_RISK"
        if hours < 0:
            reasons.append("planned departure is in the past")
    elif hours <= settings.departure_risk_hours and len(above) >= 1:
        readiness = "AT_RISK"
        reasons.append(f"{len(above)} rehandle(s) needed within {hours:.1f} h")
    elif hours <= rules.departure_horizon_hours:
        readiness = "READY"
    else:
        readiness = "NOT_DUE"
    return ContainerView(
        container_id=container.container_id, iso_size_type=container.iso_size_type,
        size_ft=container.size_ft, type_code=container.type_code,
        gross_weight_kg=container.gross_weight_kg, port_of_discharge=container.port_of_discharge,
        in_yard=slot is not None, slot=slot.label() if slot else None,
        block_id=slot.block_id if slot else None, bay=slot.bay if slot else None,
        row=slot.row if slot else None, tier=slot.tier if slot else None,
        rehandles_required=len(above), boxes_above=above, blocked_by_held_container=blocked_by_hold,
        dwell_days=container.dwell_days, dwell_band=dwell_band_of(container.dwell_days),
        customs_hold=container.customs_hold.on_hold, customs_hold_reason=container.customs_hold.reason,
        reefer=monitor, hazardous=container.dangerous_goods is not None,
        imo_class=container.dangerous_goods.imo_class if container.dangerous_goods else None,
        un_number=container.dangerous_goods.un_number if container.dangerous_goods else None,
        segregation_compliant=not conflicts, segregation_conflicts=conflicts,
        stack_weight_compliant=stack_ok, out_of_gauge=container.out_of_gauge is not None,
        departure_mode=departure.mode, departure_vessel_id=departure.vessel_id,
        departure_voyage=departure.voyage, planned_departure_utc=departure.planned_departure_utc,
        hours_to_departure=round(hours, 2),
        appointment_window_end_utc=appointment.window_end_utc if appointment else None,
        twin_lift_candidate=twin_partner is not None, twin_lift_partner_id=twin_partner,
        readiness=readiness, readiness_reasons=reasons,  # type: ignore[arg-type]
        findings=findings)


# =========================================================================== #
# Planner                                                                     #
# =========================================================================== #
class PlanFailure(Exception):
    def __init__(self, constraint: str, detail: str) -> None:
        super().__init__(f"{constraint}: {detail}")
        self.constraint = constraint
        self.detail = detail


class Lift:
    """One quay-crane cycle (one box, or two in a twin lift) or one landside delivery."""

    def __init__(self, containers: list[Container], bay: int | None, pod: str, channel: str) -> None:
        self.containers = containers
        self.bay = bay
        self.pod = pod
        self.channel = channel

    @property
    def twin(self) -> bool:
        return len(self.containers) == 2


class Planner:
    """Greedy, resource-feasible sequencer over a working copy of the yard.

    A box on the work list that buries another box on the work list is taken
    out once and buffered on the apron (pre-staging, with an apron plug for a
    reefer) rather than shuffled sideways and dug out again, so every
    container in a plan moves exactly once.
    """

    def __init__(self, yard: Yard, start: datetime, vessel: Vessel | None) -> None:
        self.yard = yard
        self.vessel = vessel
        self.start_ts = start.timestamp()
        self.occupancy: dict[Cell, dict[int, str]] = {cell: dict(tiers)
                                                      for cell, tiers in yard.occupancy.items()}
        self.slots: dict[str, Slot] = {cid: slot for cid, slot in
                                       ((c.container_id, c.current_slot) for c in yard.in_yard())
                                       if slot is not None}
        self.machine_free: dict[str, float] = {}
        self.machine_pos: dict[str, tuple[float, float]] = {}
        self.aisle_free: dict[str, float] = {block.aisle_id: self.start_ts
                                             for block in yard.blocks.values()}
        self.qc_free: dict[str, float] = {cid: self.start_ts for cid in yard.quay_cranes}
        for machine in yard.machines.values():
            free = self.start_ts + machine.shift_start_offset_minutes * 60.0
            self.machine_free[machine.machine_id] = free
            if machine.home_block_id:
                self.machine_pos[machine.machine_id] = yard.point(machine.home_block_id, 1, 1)
            else:
                berth = next(iter(yard.berths.values()))
                self.machine_pos[machine.machine_id] = (berth.x_centre_m, berth.y_m)
        # Resources already booked by an earlier committed plan are never reused.
        for booking in yard.bookings:
            end = booking["end_ts"]
            kind, key = booking["resource_kind"], booking["resource_id"]
            table = {"MACHINE": self.machine_free, "AISLE": self.aisle_free, "CRANE": self.qc_free}[kind]
            table[key] = max(table.get(key, self.start_ts), end)
        self.moves: list[dict[str, Any]] = []
        self.bookings: list[dict[str, Any]] = []
        self.pending: set[str] = set()
        self.moved: dict[str, Slot] = {}
        self.removed: list[str] = []
        self.prestaged: dict[str, tuple[float, float]] = {}
        quay = yard.terminal.quay
        self.gate_point = (quay.berths[0].x_centre_m, quay.berths[0].y_m - 60.0)
        self.rail_point = (quay.berths[0].x_centre_m + 120.0, quay.berths[0].y_m - 60.0)

    def handover(self, container: Container) -> tuple[tuple[float, float], str]:
        """Where the box is handed over: under the crane, at the rail head or at the gate."""
        mode = container.departure.mode
        if mode == "VESSEL" and self.vessel is not None:
            berth = self.yard.berths[self.vessel.berth_id]
            return ((berth.x_centre_m, berth.y_m), f"QUAY {self.vessel.berth_id}")
        if mode == "RAIL":
            return (self.rail_point, "RAIL HEAD")
        return (self.gate_point, "TRUCK GATE")

    # -- working-state helpers --------------------------------------------- #
    def height(self, cell: Cell) -> int:
        tiers = self.occupancy.get(cell)
        return max(tiers) if tiers else 0

    def snapshot(self) -> dict[str, Any]:
        return {"occupancy": {cell: dict(tiers) for cell, tiers in self.occupancy.items()},
                "slots": dict(self.slots), "machine_free": dict(self.machine_free),
                "machine_pos": dict(self.machine_pos), "aisle_free": dict(self.aisle_free),
                "qc_free": dict(self.qc_free), "moves": len(self.moves),
                "bookings": len(self.bookings), "moved": dict(self.moved),
                "removed": list(self.removed), "prestaged": dict(self.prestaged)}

    def restore(self, snap: dict[str, Any]) -> None:
        self.occupancy = snap["occupancy"]
        self.slots = snap["slots"]
        self.machine_free = snap["machine_free"]
        self.machine_pos = snap["machine_pos"]
        self.aisle_free = snap["aisle_free"]
        self.qc_free = snap["qc_free"]
        del self.moves[snap["moves"]:]
        del self.bookings[snap["bookings"]:]
        self.moved = snap["moved"]
        self.removed = snap["removed"]
        self.prestaged = snap["prestaged"]

    def can_serve(self, machine: YardMachine, block: Block) -> bool:
        if machine.home_block_id is not None:
            return machine.home_block_id == block.block_id
        return block.max_tiers <= machine.max_stack_tier

    def block_accepts(self, block: Block, container: Container) -> bool:
        if (container.dangerous_goods is not None) != block.hazardous_allowed:
            return False
        if (container.out_of_gauge is not None) != block.out_of_gauge_allowed:
            return False
        return True

    def has_plug(self, block: Block, bay: int, row: int, tier: int) -> bool:
        return (bay, row) in self.yard.plug_positions.get(block.block_id, set()) \
            and tier <= block.plugs_per_position

    # -- slot choice -------------------------------------------------------- #
    def find_rehandle_slot(self, container: Container, source: Slot) -> Slot | None:
        """Nearest legal slot in the same block whose stack holds no box on the work list."""
        yard = self.yard
        block = yard.blocks[source.block_id]
        if not self.block_accepts(block, container):
            return None
        tolerance = yard.rules.stack_weight_tolerance_kg
        source_cell = (source.block_id, source.bay, source.row)
        best: tuple[float, Slot] | None = None
        for bay in range(1, block.bays + 1):
            for row in range(1, block.rows + 1):
                cell = (block.block_id, bay, row)
                if cell == source_cell:
                    continue
                tiers = self.occupancy.get(cell, {})
                height = max(tiers) if tiers else 0
                if height >= block.max_tiers:
                    continue
                if any(cid in self.pending for cid in tiers.values()):
                    continue
                top_id = tiers.get(height)
                if top_id is not None:
                    top = yard.containers[top_id]
                    if container.gross_weight_kg > top.gross_weight_kg + tolerance:
                        continue
                mass = sum(yard.containers[cid].gross_weight_kg for cid in tiers.values())
                if mass + container.gross_weight_kg > block.max_stack_mass_kg:
                    continue
                candidate = Slot(block_id=block.block_id, bay=bay, row=row, tier=height + 1)
                if container.reefer is not None and not self.has_plug(block, bay, row, height + 1):
                    continue
                if container.dangerous_goods is not None and not self.segregation_ok(container, candidate):
                    continue
                distance = yard.distance(source, candidate)
                if distance > settings.rehandle_search_radius_m:
                    continue
                if best is None or (distance, candidate.label()) < (best[0], best[1].label()):
                    best = (distance, candidate)
        return best[1] if best else None

    def segregation_ok(self, container: Container, candidate: Slot) -> bool:
        assert container.dangerous_goods is not None
        own = container.dangerous_goods.imo_class
        for cid, slot in self.slots.items():
            if cid == container.container_id:
                continue
            other = self.yard.containers[cid]
            if other.dangerous_goods is None:
                continue
            if self.yard.seg_conflict(own, candidate, other.dangerous_goods.imo_class, slot) is not None:
                return False
        return True

    # -- scheduling --------------------------------------------------------- #
    def book(self, kind: str, resource_id: str, start: float, end: float) -> None:
        self.bookings.append({"resource_kind": kind, "resource_id": resource_id,
                              "start_ts": start, "end_ts": end})

    def yard_move(self, container: Container, source: Slot, destination: Slot | None,
                  kind: str, ready_ts: float, reason: str) -> dict[str, Any]:
        yard = self.yard
        block = yard.blocks[source.block_id]
        source_point = yard.slot_point(source)
        target_point = yard.slot_point(destination) if destination else source_point
        best: tuple[float, YardMachine, float, float] | None = None
        for machine in yard.machines.values():
            if not self.can_serve(machine, block):
                continue
            position = self.machine_pos[machine.machine_id]
            travel = math.dist(position, source_point) + math.dist(source_point, target_point)
            duration = machine.handling_seconds + 60.0 * travel / machine.travel_m_per_min
            start = max(self.machine_free[machine.machine_id], self.aisle_free[block.aisle_id], ready_ts)
            end = start + duration
            if best is None or end < best[0]:
                best = (end, machine, start, travel)
        if best is None:
            raise PlanFailure("NO_CAPABLE_MACHINE",
                              f"no yard machine can work block {block.block_id}")
        end, machine, start, travel = best
        self.machine_free[machine.machine_id] = end
        self.aisle_free[block.aisle_id] = end
        self.machine_pos[machine.machine_id] = target_point
        self.book("MACHINE", machine.machine_id, start, end)
        self.book("AISLE", block.aisle_id, start, end)
        cost = yard.costs.rehandle_move_usd if kind == "REHANDLE" else yard.costs.yard_move_usd
        move = {"move_id": f"MV-{len(self.moves) + 1:04d}", "sequence_no": len(self.moves) + 1,
                "container_id": container.container_id, "kind": kind, "machine_id": machine.machine_id,
                "machine_kind": machine.kind, "block_id": block.block_id, "aisle_id": block.aisle_id,
                "from_slot": source.label(), "to_slot": destination.label() if destination else None,
                "destination": destination.label() if destination else "TRANSFER_LANE",
                "distance_m": round(travel, 1), "start_ts": start, "end_ts": end,
                "duration_seconds": round(end - start, 1), "reason": reason,
                "cost_usd": money(cost)}
        self.moves.append(move)
        if destination is not None:
            cell = (source.block_id, source.bay, source.row)
            del self.occupancy[cell][source.tier]
            if not self.occupancy[cell]:
                self.occupancy.pop(cell)
            target_cell = (destination.block_id, destination.bay, destination.row)
            self.occupancy.setdefault(target_cell, {})[destination.tier] = container.container_id
            self.slots[container.container_id] = destination
            self.moved[container.container_id] = destination
        return move

    def transport(self, container: Container, source: Slot, target: tuple[float, float],
                  label: str, ready_ts: float) -> dict[str, Any]:
        yard = self.yard
        source_point = yard.slot_point(source)
        best: tuple[float, YardMachine, float, float] | None = None
        for machine in yard.machines.values():
            if machine.kind != "STRADDLE":
                continue
            position = self.machine_pos[machine.machine_id]
            travel = math.dist(position, source_point) + math.dist(source_point, target)
            duration = (machine.handling_seconds + settings.transfer_buffer_seconds
                        + 60.0 * travel / machine.travel_m_per_min)
            start = max(self.machine_free[machine.machine_id], ready_ts)
            end = start + duration
            if best is None or end < best[0]:
                best = (end, machine, start, travel)
        if best is None:
            raise PlanFailure("NO_CAPABLE_MACHINE", "no straddle carrier available for the quay transfer")
        end, machine, start, travel = best
        self.machine_free[machine.machine_id] = end
        self.machine_pos[machine.machine_id] = target
        self.book("MACHINE", machine.machine_id, start, end)
        move = {"move_id": f"MV-{len(self.moves) + 1:04d}", "sequence_no": len(self.moves) + 1,
                "container_id": container.container_id, "kind": "TRANSPORT",
                "machine_id": machine.machine_id, "machine_kind": machine.kind,
                "block_id": source.block_id, "aisle_id": None, "from_slot": source.label(),
                "to_slot": None, "destination": label, "distance_m": round(travel, 1),
                "start_ts": start, "end_ts": end, "duration_seconds": round(end - start, 1),
                "reason": "horizontal transport to the handover point",
                "cost_usd": money(yard.costs.transport_move_usd)}
        self.moves.append(move)
        return move

    def retrieve(self, container: Container) -> tuple[float, float, list[dict[str, Any]]]:
        """Dig out one container and deliver it. Returns (unplug_ts, delivered_ts, moves)."""
        staged = self.prestaged.get(container.container_id)
        if staged is not None:
            return (staged[0], staged[1], [])
        slot = self.slots.get(container.container_id)
        if slot is None:
            raise PlanFailure("NOT_IN_YARD", "container is no longer in the yard")
        if container.customs_hold.on_hold:
            raise PlanFailure("CUSTOMS_HOLD", "container is under a customs hold")
        cell = (slot.block_id, slot.bay, slot.row)
        moves: list[dict[str, Any]] = []
        ready = self.start_ts
        while True:
            tiers = self.occupancy.get(cell, {})
            above = [t for t in tiers if t > slot.tier]
            if not above:
                break
            box = self.yard.containers[tiers[max(above)]]
            if box.customs_hold.on_hold:
                raise PlanFailure("BLOCKED_BY_HELD_CONTAINER",
                                  f"{box.container_id} on top is under a customs hold")
            if box.container_id in self.pending:
                # Also on the work list: take it out once and buffer it on the apron.
                unplug, delivered, staged_moves = self.retrieve(box)
                breach = self.reefer_breach(box, unplug, delivered)
                if breach is not None:
                    raise PlanFailure("REEFER_MAX_UNPLUGGED_EXCEEDED",
                                      f"pre-staging {box.container_id} would leave it "
                                      f"{breach:.1f} h off power")
                self.prestaged[box.container_id] = (unplug, delivered)
                moves.extend(staged_moves)
                if staged_moves:
                    ready = max(ready, staged_moves[-1]["end_ts"])
                continue
            box_slot = self.slots[box.container_id]
            destination = self.find_rehandle_slot(box, box_slot)
            if destination is None:
                raise PlanFailure("NO_LEGAL_REHANDLE_SLOT",
                                  f"no legal slot for {box.container_id} sitting above it")
            move = self.yard_move(box, box_slot, destination, "REHANDLE", ready,
                                  f"clear tier {box_slot.tier} above {container.container_id}")
            ready = move["end_ts"]
            moves.append(move)
        retrieval = self.yard_move(container, slot, None, "RETRIEVAL", ready, "pick for departure")
        moves.append(retrieval)
        if self.occupancy.get(cell, {}).get(slot.tier) == container.container_id:
            del self.occupancy[cell][slot.tier]
            if not self.occupancy[cell]:
                self.occupancy.pop(cell)
        self.slots.pop(container.container_id, None)
        self.removed.append(container.container_id)
        target, label = self.handover(container)
        delivery = self.transport(container, slot, target, label, retrieval["end_ts"])
        moves.append(delivery)
        return (retrieval["start_ts"], delivery["end_ts"], moves)

    def reefer_breach(self, container: Container, unplug_ts: float, replug_ts: float) -> float | None:
        """Hours off power at handover, or None when the box stays inside its limit."""
        state = container.reefer
        if state is None:
            return None
        hours = (replug_ts - unplug_ts) / 3600.0
        if not state.plugged_in and state.unplugged_since_utc is not None:
            hours += (self.yard.as_of - state.unplugged_since_utc).total_seconds() / 3600.0
        return hours if hours > state.max_unplugged_hours else None


def partition_bays(loads: list[int], cranes: int) -> list[list[int]]:
    """Split bay indices into ``cranes`` contiguous groups minimising the busiest crane."""
    count = len(loads)
    if cranes <= 1 or count == 0:
        return [list(range(count))] if count else [[] for _ in range(cranes)]
    cranes = min(cranes, count)
    prefix = [0]
    for value in loads:
        prefix.append(prefix[-1] + value)

    def feasible(limit: int) -> list[list[int]] | None:
        groups: list[list[int]] = []
        current: list[int] = []
        total = 0
        for index, value in enumerate(loads):
            if value > limit:
                return None
            if total + value > limit and current:
                groups.append(current)
                current, total = [], 0
                if len(groups) == cranes:
                    return None
            current.append(index)
            total += value
        groups.append(current)
        while len(groups) < cranes:
            groups.append([])
        return groups if len(groups) <= cranes else None

    low, high = max(loads), prefix[-1]
    answer = feasible(high) or [list(range(count))]
    while low <= high:
        middle = (low + high) // 2
        attempt = feasible(middle)
        if attempt is not None:
            answer = attempt
            high = middle - 1
        else:
            low = middle + 1
    return answer


def build_lifts(yard: Yard, vessel: Vessel, containers: list[Container]
                ) -> tuple[list[tuple[str, list[Lift]]], list[tuple[Container, str, str]]]:
    """Stowage-driven load list: bay order by reverse rotation, heaviest first, twins merged."""
    rotation = {pod: index for index, pod in enumerate(vessel.port_rotation)}
    bays_by_pod: dict[str, list[StowageBay]] = defaultdict(list)
    for bay in vessel.stowage_plan:
        bays_by_pod[bay.port_of_discharge].append(bay)
    for group in bays_by_pod.values():
        group.sort(key=lambda b: b.bay)
    rejected: list[tuple[Container, str, str]] = []
    assigned: dict[int, list[Container]] = defaultdict(list)
    capacity = {bay.bay: bay.slot_capacity for bay in vessel.stowage_plan}
    for container in sorted(containers, key=lambda c: (-c.gross_weight_kg, c.container_id)):
        options = bays_by_pod.get(container.port_of_discharge, [])
        placed = False
        for bay in options:
            if len(assigned[bay.bay]) < capacity[bay.bay]:
                assigned[bay.bay].append(container)
                placed = True
                break
        if not placed:
            reason = ("NO_STOWAGE_BAY" if not options else "STOWAGE_BAY_FULL")
            rejected.append((container, reason,
                             f"no space on {vessel.vessel_id} for port {container.port_of_discharge}"))
    pod_of = {bay.bay: bay.port_of_discharge for bay in vessel.stowage_plan}
    worked = sorted((bay for bay in assigned if assigned[bay]),
                    key=lambda bay: (-rotation.get(pod_of[bay], 0), bay))
    cranes = [cid for cid in vessel.quay_crane_ids if cid in yard.quay_cranes]
    # Cranes work contiguous blocks of bays in physical order so they never cross.
    physical = sorted(worked)
    physical_loads = [len(assigned[bay]) for bay in physical]
    groups = partition_bays(physical_loads, len(cranes))
    bay_to_crane: dict[int, str] = {}
    for index, group in enumerate(groups):
        crane = cranes[min(index, len(cranes) - 1)]
        for position in group:
            bay_to_crane[physical[position]] = crane
    queues: dict[str, list[Lift]] = {cid: [] for cid in cranes}
    for bay in worked:
        crane_id = bay_to_crane.get(bay, cranes[0])
        crane = yard.quay_cranes[crane_id]
        boxes = sorted(assigned[bay], key=lambda c: (-c.gross_weight_kg, c.container_id))
        index = 0
        while index < len(boxes):
            first = boxes[index]
            second = boxes[index + 1] if index + 1 < len(boxes) else None
            if (second is not None and crane.twin_lift and first.size_ft == 20 and second.size_ft == 20
                    and first.gross_weight_kg + second.gross_weight_kg <= crane.max_twin_weight_kg):
                queues[crane_id].append(Lift([first, second], bay, pod_of[bay], "VESSEL"))
                index += 2
                continue
            queues[crane_id].append(Lift([first], bay, pod_of[bay], "VESSEL"))
            index += 1
    return ([(cid, queues[cid]) for cid in cranes], rejected)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    yard: Yard
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.yard = Yard(raw)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d containers in %d blocks, %d machines, %d vessel calls",
                len(state.yard.containers), len(state.yard.blocks), len(state.yard.machines),
                len(state.yard.vessels))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    yard = state.yard
    return {"status": "ok", "version": settings.app_version, "containers": len(yard.containers),
            "in_yard": len(yard.in_yard()), "blocks": len(yard.blocks), "machines": len(yard.machines),
            "quay_cranes": len(yard.quay_cranes), "vessels": len(yard.vessels),
            "as_of": yard.as_of.isoformat().replace("+00:00", "Z"),
            "data_age_seconds": int((utcnow() - yard.as_of).total_seconds()),
            "committed_plans": len(yard.commits),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/yard/containers", response_model=ContainerPage, tags=["yard"])
def yard_containers(
    _: Annotated[str, Depends(require_api_key)],
    block_id: Annotated[list[str] | None, Query()] = None,
    vessel_id: Annotated[str | None, Query(max_length=12)] = None,
    voyage: Annotated[str | None, Query(max_length=12)] = None,
    port_of_discharge: Annotated[list[str] | None, Query()] = None,
    # A query string arrives as text, and Literal[int] will not coerce it, so take ints and
    # validate the values explicitly.
    size_ft: Annotated[list[int] | None, Query(description="Container length: 20, 40 or 45")] = None,
    type_code: Annotated[list[Literal["DRY", "REEFER", "TANK", "FLAT_RACK", "OPEN_TOP"]] | None,
                         Query()] = None,
    reefer: Annotated[bool | None, Query()] = None,
    hazardous: Annotated[bool | None, Query()] = None,
    on_hold: Annotated[bool | None, Query()] = None,
    dwell_band: Annotated[list[Literal["0-3", "4-7", "8-14", "15+"]] | None, Query()] = None,
    min_rehandles: Annotated[int | None, Query(ge=0, le=10)] = None,
    departure_mode: Annotated[list[Literal["VESSEL", "RAIL", "TRUCK"]] | None, Query()] = None,
    readiness: Annotated[list[Literal["READY", "AT_RISK", "BLOCKED", "NOT_DUE", "DEPARTED"]] | None,
                         Query()] = None,
    finding: Annotated[list[str] | None, Query()] = None,
    in_yard: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[Literal["readiness", "rehandles", "departure", "dwell", "weight", "slot",
                               "container_id"], Query()] = "readiness",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ContainerPage:
    yard = state.yard
    if block_id:
        unknown = [b for b in block_id if b not in yard.blocks]
        if unknown:
            raise api_error(404, "BLOCK_NOT_FOUND", "Unknown yard block.",
                            {"unknown": unknown, "known": sorted(yard.blocks)})
    if vessel_id and vessel_id not in yard.vessels:
        raise api_error(404, "VESSEL_NOT_FOUND", "Unknown vessel.", {"known": sorted(yard.vessels)})
    if finding:
        bad = [f for f in finding if f.upper() not in FINDING_CODES]
        if bad:
            raise api_error(422, "UNKNOWN_FINDING", "Unknown finding code.",
                            {"unknown": bad, "allowed": list(FINDING_CODES)})
    wanted_findings = {f.upper() for f in finding} if finding else None
    blocks = set(block_id) if block_id else None
    pods = {p.upper() for p in port_of_discharge} if port_of_discharge else None
    sizes = set(size_ft) if size_ft else None
    if sizes and not sizes <= {20, 40, 45}:
        raise api_error(422, "INVALID_SIZE_FT", "size_ft must be 20, 40 or 45.",
                        {"received": sorted(sizes), "allowed": [20, 40, 45]})
    types = set(type_code) if type_code else None
    bands = set(dwell_band) if dwell_band else None
    modes = set(departure_mode) if departure_mode else None
    states = set(readiness) if readiness else None
    rows: list[ContainerView] = []
    with yard.lock:
        conflicts = segregation_map(yard)
        twins = twin_map(yard)
        for container in yard.containers.values():
            slot = container.current_slot
            if blocks and (slot is None or slot.block_id not in blocks):
                continue
            if vessel_id and container.departure.vessel_id != vessel_id:
                continue
            if voyage and (container.departure.voyage or "").upper() != voyage.upper():
                continue
            if pods and container.port_of_discharge not in pods:
                continue
            if sizes and container.size_ft not in sizes:
                continue
            if types and container.type_code not in types:
                continue
            if reefer is not None and (container.reefer is not None) != reefer:
                continue
            if hazardous is not None and (container.dangerous_goods is not None) != hazardous:
                continue
            if on_hold is not None and container.customs_hold.on_hold != on_hold:
                continue
            if modes and container.departure.mode not in modes:
                continue
            if in_yard is not None and (slot is not None) != in_yard:
                continue
            view = assess(yard, container, conflicts.get(container.container_id, []),
                          twins.get(container.container_id))
            if bands and view.dwell_band not in bands:
                continue
            if min_rehandles is not None and view.rehandles_required < min_rehandles:
                continue
            if states and view.readiness not in states:
                continue
            if wanted_findings and not wanted_findings.intersection(view.findings):
                continue
            rows.append(view)
        summary = yard_summary(yard, rows)
    order = {"BLOCKED": 0, "AT_RISK": 1, "READY": 2, "NOT_DUE": 3, "DEPARTED": 4}
    keys = {
        "readiness": lambda v: (order[v.readiness], v.hours_to_departure, v.container_id),
        "rehandles": lambda v: (-v.rehandles_required, v.hours_to_departure, v.container_id),
        "departure": lambda v: (v.hours_to_departure, v.container_id),
        "dwell": lambda v: (-v.dwell_days, v.container_id),
        "weight": lambda v: (-v.gross_weight_kg, v.container_id),
        "slot": lambda v: (v.slot or "~", v.container_id),
        "container_id": lambda v: (v.container_id,),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    return ContainerPage(as_of=yard.as_of, data=window, pagination=meta, summary=summary)


def yard_summary(yard: Yard, rows: list[ContainerView]) -> dict[str, Any]:
    by_block: dict[str, dict[str, Any]] = {}
    for block in yard.blocks.values():
        occupied = sum(len(tiers) for cell, tiers in yard.occupancy.items() if cell[0] == block.block_id)
        by_block[block.block_id] = {
            "block_type": block.block_type, "slots": block.slot_count, "occupied": occupied,
            "utilisation_pct": round(100.0 * occupied / block.slot_count, 1),
            "max_tiers": block.max_tiers, "aisle_id": block.aisle_id,
            "stacks_in_use": sum(1 for cell in yard.occupancy if cell[0] == block.block_id)}
    by_tier: dict[str, int] = defaultdict(int)
    for tiers in yard.occupancy.values():
        for tier in tiers:
            by_tier[str(tier)] += 1
    dwell = [v.dwell_days for v in rows]
    dwell_distribution: dict[str, int] = {name: 0 for name, _, _ in DWELL_BANDS}
    for value in dwell:
        dwell_distribution[dwell_band_of(value)] += 1
    findings: dict[str, int] = {code: 0 for code in FINDING_CODES}
    for view in rows:
        for code in view.findings:
            findings[code] += 1
    total_slots = sum(b.slot_count for b in yard.blocks.values())
    occupied_total = sum(len(t) for t in yard.occupancy.values())
    at_risk_vessel = sum(1 for v in rows if v.readiness in ("AT_RISK", "BLOCKED")
                         and v.departure_mode == "VESSEL")
    at_risk_appointment = sum(1 for v in rows if v.departure_mode == "TRUCK"
                              and v.readiness in ("AT_RISK", "BLOCKED"))
    return {
        "containers_matched": len(rows),
        "containers_in_yard": occupied_total,
        "yard_utilisation_pct": round(100.0 * occupied_total / total_slots, 1) if total_slots else 0.0,
        "utilisation_by_block": by_block,
        "occupancy_by_tier": {key: by_tier[key] for key in sorted(by_tier)},
        "expected_rehandles_total": sum(v.rehandles_required for v in rows),
        "reefer_alarms": sum(1 for v in rows if v.reefer is not None and v.reefer.alarm),
        "reefers_unplugged": sum(1 for v in rows if v.reefer is not None and not v.reefer.plugged_in),
        "segregation_breaches": sum(1 for v in rows if not v.segregation_compliant),
        "stack_weight_violations": sum(1 for v in rows if not v.stack_weight_compliant),
        "containers_on_hold": sum(1 for v in rows if v.customs_hold),
        "at_risk": {"vessel": at_risk_vessel, "appointment": at_risk_appointment,
                    "total": sum(1 for v in rows if v.readiness in ("AT_RISK", "BLOCKED"))},
        "readiness": {key: sum(1 for v in rows if v.readiness == key)
                      for key in ("READY", "AT_RISK", "BLOCKED", "NOT_DUE", "DEPARTED")},
        "dwell_distribution": dwell_distribution,
        "dwell_mean_days": round(statistics.fmean(dwell), 2) if dwell else 0.0,
        "dwell_p90_days": round(sorted(dwell)[int(0.9 * (len(dwell) - 1))], 2) if dwell else 0.0,
        "findings": findings,
    }


def _fingerprint(req: PlanRequest) -> str:
    payload = req.model_dump(mode="json", exclude={"request_id"})
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _iso(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc)


@app.post("/api/v1/yard/plan", response_model=PlanResponse, tags=["yard"])
def yard_plan(req: PlanRequest, actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
    key = str(req.request_id)
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != _fingerprint(req):
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    yard = state.yard
    with yard.lock:
        response = _build_plan(yard, req, actor)
    state.idempotency.put(key, {"fingerprint": _fingerprint(req), "response": response})
    return response


def _build_plan(yard: Yard, req: PlanRequest, actor: str) -> PlanResponse:
    warnings: list[str] = []
    vessel: Vessel | None = None
    if req.vessel_id:
        vessel = yard.vessels.get(req.vessel_id)
        if vessel is None:
            raise api_error(404, "VESSEL_NOT_FOUND", "Unknown vessel call.",
                            {"known": sorted(yard.vessels)})
    if req.block_ids:
        unknown = [b for b in req.block_ids if b not in yard.blocks]
        if unknown:
            raise api_error(404, "BLOCK_NOT_FOUND", "Unknown yard block.",
                            {"unknown": unknown, "known": sorted(yard.blocks)})
    scope_key = (f"VESSEL:{vessel.vessel_id}" if vessel
                 else "SHIFT:" + ",".join(sorted(req.block_ids or [])))
    if req.mode == "COMMIT" and scope_key in yard.committed_scopes:
        raise api_error(409, "SCOPE_ALREADY_COMMITTED",
                        "A plan for this scope has already been committed.",
                        {"scope": scope_key, "commit_id": yard.committed_scopes[scope_key]})
    start = req.shift_start_utc or yard.as_of
    hours = req.shift_hours or settings.default_shift_hours
    window_end = start + timedelta(hours=hours)
    limit = req.max_containers or settings.max_plan_containers

    unplanned: list[tuple[Container, str, str]] = []
    if vessel is not None:
        if vessel.load_cutoff_utc < yard.as_of:
            warnings.append(f"load cutoff for {vessel.vessel_id} passed at "
                            f"{vessel.load_cutoff_utc.isoformat()}")
        scope_containers = [c for c in yard.in_yard()
                            if c.departure.mode == "VESSEL" and c.departure.vessel_id == vessel.vessel_id]
        if req.block_ids:
            scope_containers = [c for c in scope_containers
                                if c.current_slot is not None
                                and c.current_slot.block_id in set(req.block_ids)]
    else:
        wanted = set(req.block_ids or [])
        scope_containers = [c for c in yard.in_yard()
                            if c.current_slot is not None and c.current_slot.block_id in wanted
                            and start <= c.departure.planned_departure_utc <= window_end]
    if not scope_containers:
        raise api_error(404, "NO_WORK_IN_SCOPE", "No containers match this vessel call or shift window.",
                        {"scope": scope_key,
                         "window": [start.isoformat(), window_end.isoformat()]})
    if len(scope_containers) > limit:
        raise api_error(413, "SCOPE_TOO_LARGE",
                        f"{len(scope_containers)} containers in scope exceeds the {limit} limit.",
                        {"in_scope": len(scope_containers), "limit": limit})

    planner = Planner(yard, start, vessel)
    queues: list[tuple[str | None, str, list[Lift]]] = []
    if vessel is not None:
        held = [c for c in scope_containers if c.customs_hold.on_hold]
        for container in held:
            unplanned.append((container, "CUSTOMS_HOLD", "container is under a customs hold"))
        loadable = [c for c in scope_containers if not c.customs_hold.on_hold]
        crane_queues, rejected = build_lifts(yard, vessel, loadable)
        unplanned.extend(rejected)
        for crane_id, lifts in crane_queues:
            queues.append((crane_id, "VESSEL", lifts))
    else:
        by_mode: dict[str, list[Lift]] = defaultdict(list)
        for container in sorted(scope_containers, key=lambda c: (c.departure.planned_departure_utc,
                                                                 c.container_id)):
            if container.customs_hold.on_hold:
                unplanned.append((container, "CUSTOMS_HOLD", "container is under a customs hold"))
                continue
            by_mode[container.departure.mode].append(
                Lift([container], None, container.port_of_discharge, container.departure.mode))
        for mode in sorted(by_mode):
            queues.append((None, mode, by_mode[mode]))

    planner.pending = {c.container_id for _, _, lifts in queues for lift in lifts
                       for c in lift.containers}
    cycle_records: dict[int, list[CycleView]] = defaultdict(list)
    queue_bays: dict[int, list[int]] = defaultdict(list)
    cursor = [0] * len(queues)
    sequence = 0
    while any(cursor[index] < len(queues[index][2]) for index in range(len(queues))):
        for index, (crane_id, channel, lifts) in enumerate(queues):
            if cursor[index] >= len(lifts):
                continue
            lift = lifts[cursor[index]]
            cursor[index] += 1
            snapshot = planner.snapshot()
            try:
                deliveries: list[tuple[Container, float, float, list[dict[str, Any]]]] = []
                for container in lift.containers:
                    unplug, delivered, moves = planner.retrieve(container)
                    deliveries.append((container, unplug, delivered, moves))
                ready = max(item[2] for item in deliveries)
                opened = min(item[1] for item in deliveries)
                if channel == "VESSEL" and crane_id is not None:
                    crane = yard.quay_cranes[crane_id]
                    seconds = 3600.0 / crane.rated_cycles_per_hour
                    if lift.twin:
                        seconds *= settings.twin_cycle_factor
                    cycle_start = max(planner.qc_free[crane_id], ready)
                    cycle_end = cycle_start + seconds
                    planner.qc_free[crane_id] = cycle_end
                    planner.book("CRANE", crane_id, cycle_start, cycle_end)
                else:
                    cycle_start, cycle_end = opened, ready
                for container, unplug, _delivered, _moves in deliveries:
                    breach = planner.reefer_breach(container, unplug, cycle_end)
                    if breach is not None:
                        limit = container.reefer.max_unplugged_hours if container.reefer else 0.0
                        raise PlanFailure("REEFER_MAX_UNPLUGGED_EXCEEDED",
                                          f"{container.container_id} would be {breach:.1f} h off "
                                          f"power against a {limit} h limit")
            except PlanFailure as failure:
                planner.restore(snapshot)
                for container in lift.containers:
                    unplanned.append((container, failure.constraint, failure.detail))
                continue
            sequence += 1
            moves_here = [move for item in deliveries for move in item[3]]
            cycle_records[index].append(CycleView(
                cycle_id=f"CY-{sequence:04d}", sequence_no=sequence,
                kind="TWIN" if lift.twin else "SINGLE",
                container_ids=[c.container_id for c in lift.containers], vessel_bay=lift.bay,
                port_of_discharge=lift.pod,
                total_weight_kg=sum(c.gross_weight_kg for c in lift.containers),
                yard_ready_utc=_iso(ready), start_utc=_iso(cycle_start), end_utc=_iso(cycle_end),
                duration_seconds=round(cycle_end - cycle_start, 1),
                rehandle_moves=sum(1 for move in moves_here if move["kind"] == "REHANDLE"),
                move_ids=[move["move_id"] for move in moves_here]))
            if lift.bay is not None and lift.bay not in queue_bays[index]:
                queue_bays[index].append(lift.bay)

    queue_views: list[QueueView] = []
    for index, (crane_id, channel, _lifts) in enumerate(queues):
        cycles = cycle_records.get(index, [])
        if not cycles:
            continue
        moves = sum(len(c.container_ids) for c in cycles)
        span = (max(c.end_utc for c in cycles) - min(c.start_utc for c in cycles)).total_seconds() / 3600.0
        queue_views.append(QueueView(
            crane_id=crane_id, channel=channel,  # type: ignore[arg-type]
            berth_id=vessel.berth_id if (vessel is not None and channel == "VESSEL") else None,
            bays=sorted(queue_bays.get(index, [])), cycles=cycles, container_moves=moves,
            span_hours=round(span, 3), moves_per_hour=round(moves / span, 2) if span > 0 else 0.0))

    move_views = [MoveView(move_id=m["move_id"], sequence_no=m["sequence_no"],
                           container_id=m["container_id"], kind=m["kind"], machine_id=m["machine_id"],
                           machine_kind=m["machine_kind"], block_id=m["block_id"],
                           aisle_id=m["aisle_id"], from_slot=m["from_slot"], to_slot=m["to_slot"],
                           destination=m["destination"], distance_m=m["distance_m"],
                           start_utc=_iso(m["start_ts"]), end_utc=_iso(m["end_ts"]),
                           duration_seconds=m["duration_seconds"], reason=m["reason"],
                           cost_usd=m["cost_usd"]) for m in planner.moves]
    rehandles = sum(1 for m in planner.moves if m["kind"] == "REHANDLE")
    retrievals = sum(1 for m in planner.moves if m["kind"] == "RETRIEVAL")
    transports = sum(1 for m in planner.moves if m["kind"] == "TRANSPORT")
    planned = len(planner.removed)
    all_cycles = [cycle for cycles in cycle_records.values() for cycle in cycles]
    if planner.moves:
        plan_start = _iso(min(m["start_ts"] for m in planner.moves))
        plan_end = _iso(max([m["end_ts"] for m in planner.moves]
                            + [c.end_utc.timestamp() for c in all_cycles]))
        span_hours = (plan_end - plan_start).total_seconds() / 3600.0
    else:
        plan_start, plan_end, span_hours = None, None, 0.0
    cost = money(sum((m["cost_usd"] for m in planner.moves), Decimal("0"))
                 + yard.costs.quay_lift_usd * len(all_cycles))
    metrics = PlanMetrics(
        containers_in_scope=len(scope_containers), containers_planned=planned,
        containers_unplanned=len(unplanned), crane_cycles=len(all_cycles),
        twin_cycles=sum(1 for c in all_cycles if c.kind == "TWIN"), container_moves=planned,
        rehandle_moves=rehandles, retrieval_moves=retrievals, transport_moves=transports,
        rehandles_per_container=round(rehandles / planned, 3) if planned else 0.0,
        plan_start_utc=plan_start, plan_end_utc=plan_end, span_hours=round(span_hours, 3),
        gross_moves_per_hour=round(planned / span_hours, 2) if span_hours > 0 else 0.0,
        moves_per_hour_by_crane={q.crane_id: q.moves_per_hour for q in queue_views if q.crane_id},
        rehandle_cost_usd=money(yard.costs.rehandle_move_usd * rehandles), total_cost_usd=cost,
        currency=yard.costs.currency)

    commit_id: str | None = None
    if req.mode == "COMMIT":
        commit_id = f"CMT-{uuid.uuid4().hex[:12].upper()}"
        for container_id, slot in planner.moved.items():
            yard.containers[container_id].current_slot = slot
        for container_id in planner.removed:
            container = yard.containers[container_id]
            container.current_slot = None
            container.departed_utc = plan_end or yard.as_of
        yard.occupancy = {cell: dict(tiers) for cell, tiers in planner.occupancy.items() if tiers}
        yard.bookings.extend(planner.bookings)
        yard.committed_scopes[scope_key] = commit_id
        yard.commits[commit_id] = {"scope": scope_key, "moves": len(planner.moves),
                                   "containers": planned, "actor": actor,
                                   "committed_utc": utcnow().isoformat()}
    if unplanned:
        warnings.append(f"{len(unplanned)} container(s) left unplanned; see the unplanned list")
    response = PlanResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode,
        committed=req.mode == "COMMIT", commit_id=commit_id, as_of=yard.as_of,
        scope={"kind": "VESSEL_CALL" if vessel else "SHIFT", "scope_key": scope_key,
               "vessel_id": vessel.vessel_id if vessel else None,
               "vessel_name": vessel.vessel_name if vessel else None,
               "voyage": vessel.voyage if vessel else None,
               "berth_id": vessel.berth_id if vessel else None,
               "berth_window": [vessel.berth_window_start_utc.isoformat(),
                                vessel.berth_window_end_utc.isoformat()] if vessel else None,
               "block_ids": req.block_ids, "window_start_utc": start.isoformat(),
               "window_end_utc": window_end.isoformat()},
        queues=queue_views, moves=move_views,
        unplanned=[UnplannedView(container_id=c.container_id, binding_constraint=code, detail=detail)
                   for c, code, detail in unplanned],
        metrics=metrics, warnings=warnings)
    logger.info("plan %s scope=%s mode=%s planned=%d unplanned=%d rehandles=%d mph=%.1f cost=%s actor=%s",
                req.request_id, scope_key, req.mode, planned, len(unplanned), rehandles,
                metrics.gross_moves_per_hour, metrics.total_cost_usd, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
