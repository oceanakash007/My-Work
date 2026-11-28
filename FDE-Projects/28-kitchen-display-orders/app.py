"""
app.py -- Restaurant Kitchen Order Orchestration
================================================

FastAPI + Pydantic v2 kitchen display system (KDS) and expediting engine for a
single-kitchen, multi-channel restaurant: dine-in courses, pickup quotes and
third-party delivery hand-offs all fed from one make line.

* **Cook-time model.** Service times are log-normal. The engine fits
  ``ln t = a_item + sum_c b_c + e`` by ridge-regularised least squares over the
  kitchen's own prep history (one coefficient per menu item, one multiplicative
  factor per modifier), so "well done" or "extra crispy" carries a learned time
  penalty instead of a guess. ``exp(a_item)`` is the item's median, the residual
  log standard deviation is shrunk toward a pooled value, and each item's median
  is blended with the chef's written standard by the credibility weight
  ``n / (n + k)`` -- a brand-new dish with no observations quotes purely from the
  recipe card. ``p90 = p50 * exp(1.2816 * sigma)``.
* **Queueing and capacity.** Every station is a bank of parallel slots
  (grill positions, fryer baskets, saute burners, pastry and expo hands) staffed
  per service period, booked as explicit intervals: nothing is ever scheduled
  into a slot that is busy, and no slot index above the staffed count is used.
  Offered load is ``rho = lambda * E[S] / c``; the modelled queue wait uses the
  Allen-Cunneen G/G/c approximation with ``C_s^2 = exp(sigma^2) - 1``, reported
  beside the wait the kitchen is actually experiencing (the median of
  ``observed ticket time - synchronised cook estimate`` over a trailing window).
* **Course synchronisation.** Items of one course are started on a stagger so
  they land together: the course target is ``max_i(earliest_start_i + cook_i)``
  and each item starts at ``target - cook_i``. Anything that still lands early is
  held, and the hold is checked against a per-item quality limit (fries 5 min,
  fried items 7-8, grilled 10, sorbet 2) and against food safety: the FDA Food
  Code 2022 four-hour limit for time as a public health control (3-501.19), hot
  holding at 57 C / 135 F (3-501.16), reheating to 74 C / 165 F within two hours
  (3-403.11), minimum cook temperatures by protein (3-401.11) and the consumer
  advisory for undercooked ground meat, raw shellfish and raw egg (3-603.11).
* **Allergens.** A declared allergen that the recipe contains and no applied
  modifier removes is a conflict: the ticket is blocked, not cooked. An allergen
  the station can cross-contact (the shared fryer oil) forces the item onto the
  dedicated allergen-free basket with a changeover, and no item carrying that
  allergen may use that slot.
* **Firing.** Fireable courses are sequenced by minimum slack (the shop-floor
  critical-ratio rule) with courier arrivals pulled forward, batched where
  identical portions fall inside the batching window and the pan is big enough,
  checked against available-to-promise stock for 86'd items, then scheduled into
  slots. The plan returns per-station start times, the predicted ready time and
  expected lateness per ticket, and a rounded re-promise for pickup and delivery.

Endpoints
---------
GET  /api/v1/orders/board   Kitchen display board: tickets, stations, slack and load.
POST /api/v1/orders/fire    Sequence and fire work (dry run or committing).
GET  /health                Liveness and readiness.
"""

from zoneinfo import ZoneInfo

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
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-kds-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``KDS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="KDS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set KDS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Restaurant Kitchen Order Orchestration"
    dataset_path: Path = BASE_DIR / "kitchen_orders.json"
    congestion_window_minutes: int = Field(default=180, ge=15, le=600)
    credibility_observations: int = Field(default=40, ge=1, le=5000)
    ridge_lambda: float = Field(default=1e-3, gt=0, le=1)
    sigma_shrink_observations: int = Field(default=25, ge=1, le=5000)
    batch_window_seconds: int = Field(default=120, ge=0, le=900)
    allergen_changeover_seconds: int = Field(default=90, ge=0, le=900)
    dedicated_allergen_slots: int = Field(default=1, ge=0, le=4)
    time_as_control_minutes: int = Field(default=240, ge=30, le=480)
    hot_hold_min_celsius: float = Field(default=57.0, ge=40, le=80)
    cold_hold_max_celsius: float = Field(default=5.0, ge=0, le=12)
    reheat_min_celsius: float = Field(default=74.0, ge=60, le=100)
    reheat_seconds: int = Field(default=120, ge=0, le=1800)
    max_hold_minutes: int = Field(default=30, ge=1, le=240)
    at_risk_slack_minutes: float = Field(default=5.0, ge=0, le=60)
    critical_late_minutes: float = Field(default=10.0, gt=0, le=120)
    repromise_threshold_minutes: float = Field(default=5.0, ge=0, le=120)
    rail_capacity_tickets: int = Field(default=20, ge=1, le=400)
    pre_fire_lead_minutes: float = Field(default=4.0, ge=0, le=60)
    default_horizon_minutes: int = Field(default=30, ge=1, le=240)
    schedule_iterations: int = Field(default=4, ge=1, le=12)
    max_fire_tickets: int = Field(default=200, ge=1, le=500)


settings = Settings()
logger = configure_logging("kds")

Z90 = 1.2815515655446004  # standard normal 90th percentile
COURSE_LABELS = {1: "APPETIZER", 2: "MAIN", 3: "DESSERT"}

# Quality hold limits in minutes: how long a plated item survives on the pass
# before it is remade. Fried starch degrades fastest; pastry and cold plates keep.
STATION_HOLD_LIMIT_MINUTES = {"FRY": 7, "GRILL": 10, "SAUTE": 8, "COLD": 20, "PASTRY": 15, "EXPO": 10}
ITEM_HOLD_LIMIT_MINUTES = {"MI-FRIES": 5, "MI-TRUFFLE-FRIES": 5, "MI-FISH-CHIPS": 7, "MI-WINGS": 8,
                           "MI-SORBET": 2, "MI-LAVA-CAKE": 6, "MI-OYSTERS": 10, "MI-TUNA-TARTARE": 10,
                           "MI-BURRATA": 15, "MI-CREME-BRULEE": 20}

# FDA Food Code 2022 3-401.11 minimum internal cook temperatures (degrees Celsius).
COOK_TEMP_POULTRY = 74.0      # 165 F, instantaneous
COOK_TEMP_GROUND = 68.0       # 155 F for 17 s
COOK_TEMP_WHOLE = 63.0        # 145 F for 15 s
ITEM_PROTEIN_CLASS = {
    "MI-CHICKEN": "POULTRY", "MI-CHICKEN-SANDWICH": "POULTRY", "MI-MARSALA": "POULTRY", "MI-WINGS": "POULTRY",
    "MI-BURGER": "GROUND_MEAT", "MI-LAMB-KOFTA": "GROUND_MEAT",
    "MI-RIBEYE": "WHOLE_MEAT", "MI-PORK": "WHOLE_MEAT",
    "MI-SALMON": "SEAFOOD", "MI-FISH-CHIPS": "SEAFOOD", "MI-SHRIMP-SKEWER": "SEAFOOD", "MI-SCALLOPS": "SEAFOOD",
    "MI-LINGUINE": "SEAFOOD", "MI-MUSSELS": "SEAFOOD",
}
COOK_TEMP_BY_CLASS = {"POULTRY": COOK_TEMP_POULTRY, "GROUND_MEAT": COOK_TEMP_GROUND,
                      "WHOLE_MEAT": COOK_TEMP_WHOLE, "SEAFOOD": COOK_TEMP_WHOLE}
# Raw or undercooked animal food served as such: FDA Food Code 2022 3-603.11.
ADVISORY_ITEMS = {"MI-TUNA-TARTARE", "MI-OYSTERS", "MI-LAVA-CAKE"}
UNDERCOOKED_MODIFIERS = {"RARE", "MEDIUM_RARE"}
COLD_STATIONS = {"COLD"}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class ServicePeriod(StrictModel):
    period: str
    start_local: str = Field(pattern=r"^\d{2}:\d{2}$")
    end_local: str = Field(pattern=r"^\d{2}:\d{2}$")


class Restaurant(StrictModel):
    restaurant_id: str
    name: str
    timezone: str
    service_date: date
    as_of: datetime
    service_periods: list[ServicePeriod] = Field(min_length=1)
    ticket_standards_minutes: dict[str, dict[str, float]]
    expo_base_seconds: int = Field(ge=0, le=3600)
    expo_per_portion_seconds: int = Field(ge=0, le=3600)
    pickup_buffer_minutes: int = Field(ge=0, le=120)
    courier_handoff_minutes: int = Field(ge=0, le=120)
    delivery_grace_minutes: int = Field(ge=0, le=120)
    promise_rounding_minutes: int = Field(ge=1, le=60)


class Station(StrictModel):
    station_id: str
    name: str
    unit: str
    capacity_by_period: dict[str, int]
    cross_contact_allergens: list[str]


class IngredientUse(StrictModel):
    ingredient_id: str
    qty: Decimal = Field(gt=0)


class Modifier(StrictModel):
    code: str
    label: str
    kind: Literal["TEMP", "PREP", "REMOVE", "ADD"]
    upcharge: Decimal = Field(ge=0)
    adds_allergens: list[str]
    ingredients: list[IngredientUse]


class MenuItem(StrictModel):
    item_id: str
    name: str
    station: str
    course_type: Literal["APPETIZER", "MAIN", "DESSERT"]
    price: Decimal = Field(gt=0)
    prep_minutes_median: float = Field(gt=0, le=240)
    prep_minutes_p90: float = Field(gt=0, le=480)
    batchable: bool
    max_batch: int = Field(ge=1, le=64)
    allergens: list[str]
    removable_allergens: dict[str, str]
    modifiers_allowed: list[str]
    ingredients: list[IngredientUse]


class Ingredient(StrictModel):
    ingredient_id: str
    name: str
    unit: str
    opening_on_hand: Decimal = Field(ge=0)


class PrepObservation(StrictModel):
    item_id: str
    modifiers: list[str]
    prep_seconds: int = Field(gt=0, le=36000)
    service_date: date


class TicketLine(StrictModel):
    line_id: str
    item_id: str
    qty: int = Field(ge=1, le=99)
    course: int = Field(ge=1, le=9)
    seat: int | None = Field(default=None, ge=1, le=64)
    modifiers: list[str]


class TicketCourse(StrictModel):
    course: int = Field(ge=1, le=9)
    fired_at: datetime | None = None
    bumped_at: datetime | None = None
    synthetic_completion_at: datetime | None = None
    synthetic_will_be_late: bool | None = None


class Ticket(StrictModel):
    ticket_id: str = Field(pattern=r"^KT-\d{4}$")
    channel: Literal["DINE_IN", "PICKUP", "DELIVERY"]
    table: str | None = None
    covers: int | None = Field(default=None, ge=1, le=64)
    server: str | None = None
    ordered_at: datetime
    allergies: list[str]
    promised_at: datetime | None = None
    courier_eta: datetime | None = None
    delivery_partner: str | None = None
    status: Literal["HOLD", "IN_PROGRESS", "COMPLETED"]
    lines: list[TicketLine] = Field(min_length=1)
    courses: list[TicketCourse] = Field(min_length=1)
    completed_at: datetime | None = None
    synthetic_scenario: str
    synthetic_allergy_conflict: bool


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class CourseStatus(str, Enum):
    QUEUED = "QUEUED"
    COOKING = "COOKING"
    BUMPED = "BUMPED"


class ExpediteState(str, Enum):
    ON_TIME = "ON_TIME"
    AT_RISK = "AT_RISK"
    LATE = "LATE"
    CRITICAL = "CRITICAL"
    DONE = "DONE"


EXPEDITE_RANK = {ExpediteState.DONE: 0, ExpediteState.ON_TIME: 1, ExpediteState.AT_RISK: 2,
                 ExpediteState.LATE: 3, ExpediteState.CRITICAL: 4}


class ItemView(BaseModel):
    line_id: str
    item_id: str
    name: str
    station: str
    qty: int
    seat: int | None
    modifiers: list[str]
    cook_minutes_p50: float
    cook_minutes_p90: float
    start_at: datetime | None
    ready_at: datetime | None
    hold_minutes: float
    hold_limit_minutes: float
    hold_breach: bool
    reheat_required: bool
    time_as_control_remaining_minutes: float | None
    allergens: list[str]
    segregated_allergens: list[str]
    allergen_conflict: list[str]
    min_internal_celsius: float | None
    hold_temperature_celsius: float | None
    flags: list[str]


class CourseView(BaseModel):
    course: int
    course_label: str
    status: CourseStatus
    portions: int
    stations: list[str]
    fired_at: datetime | None
    due_at: datetime | None
    plate_by: datetime | None
    predicted_ready_at: datetime | None
    cook_minutes_synchronised: float
    queue_minutes_expected: float
    elapsed_minutes: float | None
    predicted_ticket_minutes: float | None
    slack_minutes: float | None
    expected_lateness_minutes: float
    expedite_state: ExpediteState
    items: list[ItemView]


class TicketView(BaseModel):
    ticket_id: str
    channel: str
    status: str
    table: str | None
    covers: int | None
    server: str | None
    delivery_partner: str | None
    ordered_at: datetime
    promised_at: datetime | None
    courier_eta: datetime | None
    allergies: list[str]
    elapsed_minutes: float
    portions: int
    stations: list[str]
    due_at: datetime | None
    predicted_complete_at: datetime | None
    slack_minutes: float | None
    expected_lateness_minutes: float
    expedite_state: ExpediteState
    on_time: bool | None
    courier_wait_minutes: float | None
    repromise_recommended: bool
    repromise_at: datetime | None
    allergen_conflict: bool
    flags: list[str]
    courses: list[CourseView]


class BoardPage(BaseModel):
    restaurant_id: str
    service_date: date
    as_of: datetime
    service_period: str
    data: list[TicketView]
    pagination: PageMeta
    summary: dict[str, Any]


class FireRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    ticket_ids: list[str] | None = Field(default=None, max_length=500)
    stations: list[str] | None = Field(default=None, max_length=12)
    refire_lines: list[str] | None = Field(default=None, max_length=50)
    horizon_minutes: int | None = Field(default=None, ge=1, le=240)
    allow_batching: bool = True
    courier_priority: bool = True
    pre_fire: bool = True
    note: str | None = Field(default=None, max_length=400)

    @field_validator("ticket_ids")
    @classmethod
    def _tickets(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("ticket_ids must not be empty when supplied")
        for item in value:
            if not re.fullmatch(r"KT-\d{4}", item):
                raise ValueError(f"malformed ticket id {item!r}")
        return list(dict.fromkeys(value))

    @field_validator("stations")
    @classmethod
    def _stations(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("stations must not be empty when supplied")
        return [s.upper() for s in dict.fromkeys(value)]

    @field_validator("refire_lines")
    @classmethod
    def _refires(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("refire_lines must not be empty when supplied")
        for item in value:
            if not re.fullmatch(r"KT-\d{4}-L\d{1,3}", item):
                raise ValueError(f"malformed line id {item!r}")
        return list(dict.fromkeys(value))


class FireInstruction(BaseModel):
    sequence: int
    station: str
    slot: int
    ticket_id: str
    course: int
    line_id: str
    item_id: str
    name: str
    portions: int
    modifiers: list[str]
    batch_id: str | None
    batch_portions: int
    start_at: datetime
    ready_at: datetime
    cook_minutes: float
    hold_until: datetime
    hold_minutes: float
    segregated_allergens: list[str]
    dedicated_slot: bool
    min_internal_celsius: float | None
    instruction: str


class StationPlan(BaseModel):
    station: str
    name: str
    unit: str
    slots_staffed: int
    dedicated_allergen_slots: int
    staffing_period: str
    instructions: list[FireInstruction]
    portions: int
    batches: int
    busy_minutes: float
    peak_concurrent_slots: int
    first_start_at: datetime | None
    last_ready_at: datetime | None


class EightySixLine(BaseModel):
    ticket_id: str
    line_id: str
    item_id: str
    name: str
    shortfall: list[dict[str, Any]]


class FireTicketPlan(BaseModel):
    ticket_id: str
    channel: str
    course: int
    course_label: str
    decision: Literal["FIRE", "BLOCKED_ALLERGEN", "EIGHTY_SIX", "DEFERRED_CAPACITY", "NO_STOCK"]
    priority_rank: int
    slack_at_fire_minutes: float
    fire_at: datetime | None
    predicted_ready_at: datetime | None
    due_at: datetime | None
    plate_by: datetime | None
    expected_lateness_minutes: float
    expedite_state: ExpediteState
    courier_wait_minutes: float | None
    repromise_recommended: bool
    repromise_at: datetime | None
    portions: int
    max_hold_minutes: float
    sync_breach: bool
    allergen_conflict: list[str]
    eighty_six_lines: list[EightySixLine]
    reasons: list[str]


class FireResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    as_of: datetime
    service_period: str
    horizon_minutes: int
    tickets: list[FireTicketPlan]
    stations: list[StationPlan]
    eighty_six_board: list[str]
    summary: dict[str, Any]
    note: str | None


# =========================================================================== #
# Cook-time model                                                             #
# =========================================================================== #
def solve_ridge(xtx: list[list[float]], xty: list[float], lam: float) -> list[float]:
    """Solve ``(X'X + lam*I) b = X'y`` by Gaussian elimination with partial pivoting."""
    n = len(xty)
    aug = [row[:] + [xty[i]] for i, row in enumerate(xtx)]
    for i in range(n):
        aug[i][i] += lam
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        head = aug[col][col]
        for row in range(col + 1, n):
            factor = aug[row][col] / head
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                aug[row][k] -= factor * aug[col][k]
    out = [0.0] * n
    for col in range(n - 1, -1, -1):
        if abs(aug[col][col]) < 1e-12:
            out[col] = 0.0
            continue
        total = aug[col][n] - sum(aug[col][k] * out[k] for k in range(col + 1, n))
        out[col] = total / aug[col][col]
    return out


class CookModel:
    """Log-normal service times with learned per-item medians and modifier factors."""

    def __init__(self, menu: list[MenuItem], modifiers: list[Modifier], history: list[PrepObservation]) -> None:
        self.items = [m.item_id for m in menu]
        self.modifier_codes = [m.code for m in modifiers]
        item_index = {k: i for i, k in enumerate(self.items)}
        mod_index = {k: len(self.items) + i for i, k in enumerate(self.modifier_codes)}
        width = len(self.items) + len(self.modifier_codes)
        xtx = [[0.0] * width for _ in range(width)]
        xty = [0.0] * width
        usable: list[tuple[list[int], float]] = []
        for obs in history:
            if obs.item_id not in item_index:
                continue
            cols = [item_index[obs.item_id]]
            cols.extend(mod_index[c] for c in obs.modifiers if c in mod_index)
            target = math.log(obs.prep_seconds)
            usable.append((cols, target))
            for a in cols:
                xty[a] += target
                for b in cols:
                    xtx[a][b] += 1.0
        self.observations = len(usable)
        beta = solve_ridge(xtx, xty, settings.ridge_lambda)
        self.log_factor = {code: beta[mod_index[code]] for code in self.modifier_codes}
        counts: dict[str, int] = defaultdict(int)
        resid: dict[str, list[float]] = defaultdict(list)
        for cols, target in usable:
            fitted = sum(beta[c] for c in cols)
            counts[self.items[cols[0]]] += 1
            resid[self.items[cols[0]]].append(target - fitted)
        self.counts = dict(counts)
        pooled = [r for values in resid.values() for r in values]
        pooled_sigma = statistics.pstdev(pooled) if len(pooled) > 1 else 0.18
        self.pooled_sigma = max(pooled_sigma, 0.05)
        self.log_median: dict[str, float] = {}
        self.sigma: dict[str, float] = {}
        self.credibility: dict[str, float] = {}
        shrink = settings.sigma_shrink_observations
        for item in menu:
            n = counts.get(item.item_id, 0)
            # The recipe card's own median and p90 imply a prior sigma.
            spec_log_median = math.log(item.prep_minutes_median * 60.0)
            spec_sigma = max(math.log(item.prep_minutes_p90 / item.prep_minutes_median) / Z90, 0.05)
            weight = n / (n + settings.credibility_observations)
            fitted_log = beta[item_index[item.item_id]] if n else spec_log_median
            self.log_median[item.item_id] = weight * fitted_log + (1 - weight) * spec_log_median
            self.credibility[item.item_id] = round(weight, 4)
            sample = resid.get(item.item_id, [])
            sample_var = statistics.pvariance(sample) if len(sample) > 1 else self.pooled_sigma ** 2
            blended = (n * sample_var + shrink * spec_sigma ** 2) / (n + shrink)
            self.sigma[item.item_id] = max(math.sqrt(blended), 0.05)

    def seconds(self, item_id: str, modifiers: list[str]) -> float:
        total = self.log_median[item_id] + sum(self.log_factor.get(c, 0.0) for c in modifiers)
        return math.exp(total)

    def p90_seconds(self, item_id: str, modifiers: list[str]) -> float:
        return self.seconds(item_id, modifiers) * math.exp(Z90 * self.sigma[item_id])

    def scv(self, item_id: str) -> float:
        """Squared coefficient of variation of a log-normal service time."""
        return math.exp(self.sigma[item_id] ** 2) - 1.0

    def modifier_factors(self) -> dict[str, float]:
        return {code: round(math.exp(value), 4) for code, value in sorted(self.log_factor.items())}


# =========================================================================== #
# Slot simulation                                                             #
# =========================================================================== #
class SlotTask:
    """One interval booking on one physical slot of one station."""

    __slots__ = ("station", "slot", "start", "end", "item_id", "portions", "segregated", "allergens", "owner",
                 "mods", "batch_id")

    def __init__(self, station: str, slot: int, start: float, end: float, item_id: str, portions: int,
                 segregated: bool, allergens: frozenset, owner: str, mods: str = "",
                 batch_id: str | None = None) -> None:
        self.station = station
        self.slot = slot
        self.start = start
        self.end = end
        self.item_id = item_id
        self.portions = portions
        self.segregated = segregated
        self.allergens = allergens
        self.owner = owner
        self.mods = mods
        self.batch_id = batch_id


class StationSim:
    """Parallel-slot interval booking for one station, with a dedicated allergen slot."""

    def __init__(self, station: Station, period_of: Any) -> None:
        self.station = station
        self.period_of = period_of
        self.max_slots = max(station.capacity_by_period.values())
        self.slots: list[list[SlotTask]] = [[] for _ in range(self.max_slots)]
        self.cross_contact = frozenset(station.cross_contact_allergens)
        reserve = settings.dedicated_allergen_slots if self.cross_contact else 0
        self.dedicated = min(reserve, max(self.max_slots - 1, 0))

    def capacity_at(self, when: float) -> int:
        return max(1, self.station.capacity_by_period.get(self.period_of(when), self.max_slots))

    def slot_allowed(self, index: int, segregated: bool, item_allergens: frozenset) -> bool:
        if index < self.dedicated:
            # The dedicated allergen slot (fresh oil, its own basket) only ever sees
            # items free of every allergen this station can cross-contact.
            return segregated and not (item_allergens & self.cross_contact)
        return not segregated or not self.cross_contact

    @staticmethod
    def earliest_in_slot(tasks: list[SlotTask], after: float, duration: float) -> float:
        candidate = after
        for task in tasks:
            if task.end <= candidate:
                continue
            if task.start >= candidate + duration:
                break
            candidate = task.end
        return candidate

    def probe(self, after: float, duration: float, segregated: bool, allergens: frozenset) -> tuple[int, float]:
        cap = self.capacity_at(after)
        best: tuple[int, float] | None = None
        for index in range(min(cap, self.max_slots)):
            if not self.slot_allowed(index, segregated, allergens):
                continue
            start = self.earliest_in_slot(self.slots[index], after, duration)
            if best is None or start < best[1]:
                best = (index, start)
        if best is None:
            # No compatible slot in this period: fall back to the first slot that
            # exists so the plan is still reported rather than silently dropped.
            return (0, self.earliest_in_slot(self.slots[0], after, duration))
        return best

    def book(self, after: float, duration: float, item_id: str, portions: int, segregated: bool,
             allergens: frozenset, owner: str) -> SlotTask:
        index, start = self.probe(after, duration, segregated, allergens)
        task = SlotTask(self.station.station_id, index, start, start + duration, item_id, portions,
                        segregated, allergens, owner)
        self.slots[index].append(task)
        self.slots[index].sort(key=lambda t: t.start)
        return task

    def release(self, task: SlotTask) -> None:
        bucket = self.slots[task.slot]
        if task in bucket:
            bucket.remove(task)

    def busy_minutes(self, owner: str) -> float:
        return sum((t.end - t.start) for bucket in self.slots for t in bucket if t.owner == owner) / 60.0

    def peak_concurrent(self, owner: str) -> int:
        edges: list[tuple[float, int]] = []
        for bucket in self.slots:
            for task in bucket:
                if task.owner == owner:
                    edges.append((task.start, 1))
                    edges.append((task.end, -1))
        edges.sort()
        current = peak = 0
        for _, delta in edges:
            current += delta
            peak = max(peak, current)
        return peak


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class FiredRecord(BaseModel):
    instruction_id: str
    request_id: str
    ticket_id: str
    course: int
    line_ids: list[str]
    fired_at: datetime
    actor: str


class Engine:
    def __init__(self, restaurant: Restaurant, stations: list[Station], modifiers: list[Modifier],
                 menu: list[MenuItem], ingredients: list[Ingredient], history: list[PrepObservation],
                 tickets: list[Ticket], metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.restaurant = restaurant
        self.tz = ZoneInfo(restaurant.timezone)
        self.as_of = restaurant.as_of
        self.stations = {s.station_id: s for s in stations}
        self.modifiers = {m.code: m for m in modifiers}
        self.menu = {m.item_id: m for m in menu}
        self.ingredients = {i.ingredient_id: i for i in ingredients}
        self.tickets: dict[str, Ticket] = {}
        self.lock = threading.RLock()
        self.fired: list[FiredRecord] = []
        self.fired_courses: set[tuple[str, int]] = set()
        self.refired_lines: set[str] = set()
        for ticket in tickets:
            if ticket.ticket_id in self.tickets:
                raise ValueError(f"duplicate ticket {ticket.ticket_id}")
            for line in ticket.lines:
                if line.item_id not in self.menu:
                    raise ValueError(f"{line.line_id}: unknown item {line.item_id}")
                for code in line.modifiers:
                    if code not in self.modifiers:
                        raise ValueError(f"{line.line_id}: unknown modifier {code}")
            self.tickets[ticket.ticket_id] = ticket
        for item in self.menu.values():
            if item.station not in self.stations:
                raise ValueError(f"{item.item_id}: unknown station {item.station}")
        self.lines_by_id = {line.line_id: (ticket.ticket_id, line)
                            for ticket in self.tickets.values() for line in ticket.lines}
        self.cook = CookModel(menu, modifiers, history)
        self.periods = [(p.period, self._minute(p.start_local), self._minute(p.end_local))
                        for p in restaurant.service_periods]
        self.default_period = self.periods[-1][0]
        self.refresh()

    # ---- static helpers -------------------------------------------------- #
    @staticmethod
    def _minute(text: str) -> int:
        hour, minute = text.split(":")
        return int(hour) * 60 + int(minute)

    def period_at(self, when: datetime | float) -> str:
        moment = datetime.fromtimestamp(when, timezone.utc) if isinstance(when, float) else when
        local = moment.astimezone(self.tz)
        minute = local.hour * 60 + local.minute
        for name, start, end in self.periods:
            if start <= minute < end:
                return name
        return self.default_period

    def standard_minutes(self, period: str, course: int) -> float:
        table = self.restaurant.ticket_standards_minutes.get(period, {})
        label = COURSE_LABELS.get(course, "MAIN")
        if label in table:
            return float(table[label])
        return float(table.get("MAIN", 15))

    def expo_seconds(self, portions: int) -> float:
        return self.restaurant.expo_base_seconds + self.restaurant.expo_per_portion_seconds * portions

    def hold_limit_minutes(self, item_id: str) -> float:
        if item_id in ITEM_HOLD_LIMIT_MINUTES:
            return float(ITEM_HOLD_LIMIT_MINUTES[item_id])
        station = self.menu[item_id].station
        return float(STATION_HOLD_LIMIT_MINUTES.get(station, 10))

    def line_allergens(self, line: TicketLine) -> frozenset:
        """Allergens still on the plate: recipe, less what a modifier removes, plus what one adds."""
        item = self.menu[line.item_id]
        present = set(item.allergens)
        for allergen, fix in item.removable_allergens.items():
            if fix in line.modifiers:
                present.discard(allergen)
        for code in line.modifiers:
            present.update(self.modifiers[code].adds_allergens)
        return frozenset(present)

    def line_conflicts(self, ticket: Ticket, line: TicketLine) -> list[str]:
        """Declared allergens the plate still contains (the recipe-level safety test)."""
        if not ticket.allergies:
            return []
        present = self.line_allergens(line)
        return sorted(a for a in ticket.allergies if a in present)

    def line_segregated(self, ticket: Ticket, line: TicketLine) -> list[str]:
        """Declared allergens the item's station can cross-contact: needs dedicated equipment."""
        if not ticket.allergies:
            return []
        station = self.stations[self.menu[line.item_id].station]
        present = self.line_allergens(line)
        return sorted(a for a in ticket.allergies
                      if a in station.cross_contact_allergens and a not in present)

    def item_flags(self, line: TicketLine) -> tuple[float | None, list[str]]:
        item = self.menu[line.item_id]
        klass = ITEM_PROTEIN_CLASS.get(line.item_id)
        temp = COOK_TEMP_BY_CLASS.get(klass) if klass else None
        flags: list[str] = []
        if line.item_id in ADVISORY_ITEMS:
            flags.append("CONSUMER_ADVISORY_REQUIRED")
        if klass == "GROUND_MEAT" and any(c in UNDERCOOKED_MODIFIERS for c in line.modifiers):
            flags.append("CONSUMER_ADVISORY_REQUIRED")
            flags.append("UNDERCOOKED_GROUND_MEAT")
        if item.station in COLD_STATIONS:
            flags.append("COLD_HOLD")
        return temp, sorted(set(flags))

    def requirement(self, line: TicketLine, portions: int | None = None) -> dict[str, Decimal]:
        qty = line.qty if portions is None else portions
        need: dict[str, Decimal] = {}
        for use in self.menu[line.item_id].ingredients:
            need[use.ingredient_id] = need.get(use.ingredient_id, Decimal("0")) + use.qty * qty
        for code in line.modifiers:
            for use in self.modifiers[code].ingredients:
                need[use.ingredient_id] = need.get(use.ingredient_id, Decimal("0")) + use.qty * qty
        return need

    # ---- derived state --------------------------------------------------- #
    def refresh(self) -> None:
        """Recompute stock positions, measured congestion and throughput.

        Mise en place is pulled when a course is fired, so ``on_hand`` nets off
        every fired course and every refire. Unfired lines of live tickets are
        ``committed`` (the POS reserved them at order entry), and what is left
        over -- available to promise -- drives the 86 board.
        """
        on_hand = {k: v.opening_on_hand for k, v in self.ingredients.items()}
        committed: dict[str, Decimal] = {k: Decimal("0") for k in self.ingredients}
        for ticket in self.tickets.values():
            fired = {c.course for c in ticket.courses if c.fired_at is not None}
            for line in ticket.lines:
                for ingredient, qty in self.requirement(line).items():
                    if line.course in fired:
                        on_hand[ingredient] = on_hand.get(ingredient, Decimal("0")) - qty
                    else:
                        committed[ingredient] = committed.get(ingredient, Decimal("0")) + qty
        for line_id in sorted(self.refired_lines):
            _ticket_id, line = self.lines_by_id[line_id]
            for ingredient, qty in self.requirement(line, 1).items():
                on_hand[ingredient] = on_hand.get(ingredient, Decimal("0")) - qty
        self.on_hand = on_hand
        self.committed = committed
        self.available_to_promise = {k: on_hand[k] - committed.get(k, Decimal("0")) for k in on_hand}
        self.eighty_six: list[str] = []
        for item in self.menu.values():
            synthetic = TicketLine(line_id="KT-0000-L1", item_id=item.item_id, qty=1, course=1, modifiers=[])
            need = self.requirement(synthetic, 1)
            if any(self.available_to_promise.get(k, Decimal("0")) < q for k, q in need.items()):
                self.eighty_six.append(item.item_id)
        self.eighty_six.sort()
        self._measure()

    def _measure(self) -> None:
        window = settings.congestion_window_minutes * 60
        now = self.as_of.timestamp()
        delays: dict[str, list[float]] = defaultdict(list)
        overall: list[float] = []
        bumped_portions: dict[str, int] = defaultdict(int)
        ordered_portions: dict[str, int] = defaultdict(int)
        service_minutes: dict[str, list[float]] = defaultdict(list)
        ticket_minutes: list[float] = []
        on_time = late = 0
        for ticket in self.tickets.values():
            for course in ticket.courses:
                lines = [l for l in ticket.lines if l.course == course.course]
                if not lines:
                    continue
                portions = sum(l.qty for l in lines)
                for line in lines:
                    station = self.menu[line.item_id].station
                    service_minutes[station].extend([self.cook.seconds(line.item_id, line.modifiers) / 60.0] * line.qty)
                # Every course is assembled on the pass, so expo load is counted per course.
                service_minutes["EXPO"].append(self.expo_seconds(portions) / 60.0)
                if now - ticket.ordered_at.timestamp() <= window:
                    # Offered load is driven by what guests ordered, not by what the
                    # kitchen managed to fire (firing is already throttled by the queue).
                    for line in lines:
                        ordered_portions[self.menu[line.item_id].station] += line.qty
                    ordered_portions["EXPO"] += 1
                if course.bumped_at is None or course.fired_at is None:
                    continue
                elapsed = (course.bumped_at - course.fired_at).total_seconds() / 60.0
                ticket_minutes.append(elapsed)
                due = self.course_due(ticket, course.course, course.fired_at)
                if due is not None:
                    if course.bumped_at <= due:
                        on_time += 1
                    else:
                        late += 1
                if now - course.bumped_at.timestamp() > window:
                    continue
                for line in lines:
                    bumped_portions[self.menu[line.item_id].station] += line.qty
                bumped_portions["EXPO"] += 1
                delay = elapsed - self.sync_cook_minutes(lines)
                overall.append(delay)
                for station in {self.menu[l.item_id].station for l in lines}:
                    delays[station].append(delay)
        self.global_delay = statistics.median(overall) if overall else 0.0
        self.station_delay = {}
        for station_id in self.stations:
            sample = delays.get(station_id, [])
            self.station_delay[station_id] = statistics.median(sample) if len(sample) >= 5 else self.global_delay
        hours = settings.congestion_window_minutes / 60.0
        self.station_throughput = {s: bumped_portions.get(s, 0) / hours for s in self.stations}
        self.station_arrivals = {s: ordered_portions.get(s, 0) / hours for s in self.stations}
        self.station_service_minutes = {s: (statistics.fmean(v) if v else 1.0)
                                        for s, v in ((k, service_minutes.get(k, [])) for k in self.stations)}
        self.completed_on_time = on_time
        self.completed_late = late
        ticket_minutes.sort()
        self.observed_ticket_minutes = ticket_minutes

    # ---- promises -------------------------------------------------------- #
    def course_due(self, ticket: Ticket, course: int, fired_at: datetime | None) -> datetime | None:
        """The promise the guest, the counter or the courier is holding."""
        if ticket.channel == "PICKUP":
            return ticket.promised_at
        if ticket.channel == "DELIVERY":
            if ticket.courier_eta is None:
                return None
            return ticket.courier_eta + timedelta(minutes=self.restaurant.delivery_grace_minutes)
        if fired_at is None:
            return None
        return fired_at + timedelta(minutes=self.standard_minutes(self.period_at(fired_at), course))

    def plate_by(self, ticket: Ticket, due: datetime | None) -> datetime | None:
        if due is None:
            return None
        if ticket.channel == "PICKUP":
            return due - timedelta(minutes=self.restaurant.pickup_buffer_minutes)
        if ticket.channel == "DELIVERY" and ticket.courier_eta is not None:
            return ticket.courier_eta - timedelta(minutes=self.restaurant.courier_handoff_minutes)
        return due

    def repromise(self, ticket: Ticket, ready: datetime) -> datetime:
        pad = self.restaurant.pickup_buffer_minutes if ticket.channel == "PICKUP" \
            else self.restaurant.courier_handoff_minutes
        target = ready + timedelta(minutes=pad)
        step = self.restaurant.promise_rounding_minutes * 60
        return datetime.fromtimestamp(math.ceil(target.timestamp() / step) * step, timezone.utc)

    # ---- cook estimates -------------------------------------------------- #
    def sync_cook_minutes(self, lines: list[TicketLine]) -> float:
        """Synchronised cook time: the longest item plus expo assembly."""
        longest = max(self.cook.seconds(l.item_id, l.modifiers) for l in lines)
        portions = sum(l.qty for l in lines)
        return (longest + self.expo_seconds(portions)) / 60.0

    def queue_minutes(self, lines: list[TicketLine]) -> float:
        stations = {self.menu[l.item_id].station for l in lines}
        return max(self.station_delay.get(s, self.global_delay) for s in stations)

    def expedite(self, slack: float | None) -> ExpediteState:
        if slack is None:
            return ExpediteState.ON_TIME
        if slack >= settings.at_risk_slack_minutes:
            return ExpediteState.ON_TIME
        if slack >= 0:
            return ExpediteState.AT_RISK
        if slack > -settings.critical_late_minutes:
            return ExpediteState.LATE
        return ExpediteState.CRITICAL


# =========================================================================== #
# Board view                                                                  #
# =========================================================================== #
def build_item_view(engine: Engine, ticket: Ticket, line: TicketLine, start: datetime | None,
                    ready: datetime | None, course_ready: datetime | None) -> ItemView:
    item = engine.menu[line.item_id]
    p50 = engine.cook.seconds(line.item_id, line.modifiers) / 60.0
    p90 = engine.cook.p90_seconds(line.item_id, line.modifiers) / 60.0
    limit = engine.hold_limit_minutes(line.item_id)
    hold = 0.0
    if ready is not None and course_ready is not None:
        hold = max(0.0, (course_ready - ready).total_seconds() / 60.0)
    temp, flags = engine.item_flags(line)
    conflicts = engine.line_conflicts(ticket, line)
    segregated = engine.line_segregated(ticket, line)
    remaining: float | None = None
    if ready is not None:
        remaining = round(settings.time_as_control_minutes - hold, 1)
    breach = hold > limit
    if breach:
        flags = sorted(set(flags) | {"HOLD_TIME_EXCEEDED"})
    if remaining is not None and remaining <= 0:
        flags = sorted(set(flags) | {"TIME_AS_CONTROL_BREACH"})
    if conflicts:
        flags = sorted(set(flags) | {"ALLERGEN_CONFLICT"})
    if segregated:
        flags = sorted(set(flags) | {"ALLERGEN_SEGREGATION"})
    if line.item_id in engine.eighty_six:
        flags = sorted(set(flags) | {"LAST_PORTION"})
    hot = item.station not in COLD_STATIONS
    reheat = bool(breach and hot and remaining is not None and remaining > 0)
    if reheat:
        flags = sorted(set(flags) | {"REHEAT_REQUIRED"})
    return ItemView(
        line_id=line.line_id, item_id=line.item_id, name=item.name, station=item.station, qty=line.qty,
        seat=line.seat, modifiers=list(line.modifiers), cook_minutes_p50=round(p50, 2),
        cook_minutes_p90=round(p90, 2), start_at=start, ready_at=ready, hold_minutes=round(hold, 1),
        hold_limit_minutes=limit, hold_breach=breach, reheat_required=reheat,
        time_as_control_remaining_minutes=remaining, allergens=sorted(engine.line_allergens(line)),
        segregated_allergens=segregated, allergen_conflict=conflicts, min_internal_celsius=temp,
        hold_temperature_celsius=settings.cold_hold_max_celsius if not hot else settings.hot_hold_min_celsius,
        flags=flags)


def build_course_view(engine: Engine, ticket: Ticket, course: TicketCourse) -> CourseView:
    lines = [l for l in ticket.lines if l.course == course.course]
    portions = sum(l.qty for l in lines)
    stations = sorted({engine.menu[l.item_id].station for l in lines})
    cook = engine.sync_cook_minutes(lines)
    queue = engine.queue_minutes(lines)
    if course.bumped_at is not None:
        status = CourseStatus.BUMPED
    elif course.fired_at is not None:
        status = CourseStatus.COOKING
    else:
        status = CourseStatus.QUEUED
    anchor = course.fired_at if course.fired_at is not None else engine.as_of
    due = engine.course_due(ticket, course.course, anchor)
    elapsed = None if course.fired_at is None else max(0.0, (engine.as_of - course.fired_at).total_seconds() / 60.0)
    if status is CourseStatus.BUMPED:
        ready = course.bumped_at
        ticket_minutes = (course.bumped_at - course.fired_at).total_seconds() / 60.0 \
            if course.fired_at is not None else None
    else:
        total = cook + queue
        predicted = anchor + timedelta(minutes=total)
        floor = engine.as_of + timedelta(seconds=engine.expo_seconds(portions))
        ready = max(predicted, floor)
        ticket_minutes = (ready - anchor).total_seconds() / 60.0
    slack = None if due is None or ready is None else (due - ready).total_seconds() / 60.0
    if status is CourseStatus.BUMPED and (slack is None or slack >= 0):
        state = ExpediteState.DONE
    else:
        state = engine.expedite(slack)
    plate = None if ready is None else ready - timedelta(seconds=engine.expo_seconds(portions))
    items: list[ItemView] = []
    for line in lines:
        own = engine.cook.seconds(line.item_id, line.modifiers) / 60.0
        if status is CourseStatus.COOKING:
            # Each item queues behind its own station, so an item on a fast station
            # lands early and waits on the pass for the slowest one in the course.
            station = engine.menu[line.item_id].station
            item_ready = anchor + timedelta(minutes=engine.station_delay.get(station, engine.global_delay) + own)
            if plate is not None:
                item_ready = min(item_ready, plate)
        else:
            item_ready = plate
        start = None if item_ready is None else item_ready - timedelta(minutes=own)
        items.append(build_item_view(engine, ticket, line, start, item_ready, plate))
    return CourseView(
        course=course.course, course_label=COURSE_LABELS.get(course.course, "MAIN"), status=status,
        portions=portions, stations=stations, fired_at=course.fired_at, due_at=due,
        plate_by=engine.plate_by(ticket, due), predicted_ready_at=ready, cook_minutes_synchronised=round(cook, 2),
        queue_minutes_expected=round(queue, 2), elapsed_minutes=None if elapsed is None else round(elapsed, 1),
        predicted_ticket_minutes=None if ticket_minutes is None else round(ticket_minutes, 1),
        slack_minutes=None if slack is None else round(slack, 1),
        expected_lateness_minutes=0.0 if slack is None else round(max(0.0, -slack), 1),
        expedite_state=state, items=items)


def build_ticket_view(engine: Engine, ticket: Ticket) -> TicketView:
    courses = [build_course_view(engine, ticket, c) for c in ticket.courses]
    open_courses = [c for c in courses if c.status is not CourseStatus.BUMPED]
    scope = open_courses or courses
    ready_times = [c.predicted_ready_at for c in courses if c.predicted_ready_at is not None]
    predicted_complete = max(ready_times) if ready_times else None
    slacks = [c.slack_minutes for c in scope if c.slack_minutes is not None]
    slack = min(slacks) if slacks else None
    state = max((c.expedite_state for c in scope), key=lambda s: EXPEDITE_RANK[s])
    conflicts = any(i.allergen_conflict for c in courses for i in c.items)
    flags: set[str] = set()
    for course in courses:
        for item in course.items:
            flags.update(item.flags)
    courier_wait = None
    if ticket.channel == "DELIVERY" and ticket.courier_eta is not None and predicted_complete is not None:
        handoff = ticket.courier_eta - timedelta(minutes=engine.restaurant.courier_handoff_minutes)
        courier_wait = round((predicted_complete - handoff).total_seconds() / 60.0, 1)
    lateness = max((c.expected_lateness_minutes for c in scope), default=0.0)
    repromise_at = None
    repromise = (ticket.channel in ("PICKUP", "DELIVERY") and ticket.status != "COMPLETED"
                 and lateness > settings.repromise_threshold_minutes and predicted_complete is not None)
    if repromise and predicted_complete is not None:
        repromise_at = engine.repromise(ticket, predicted_complete)
        flags.add("REPROMISE_RECOMMENDED")
    if ticket.status != "COMPLETED" and any(c.status is CourseStatus.QUEUED for c in courses):
        flags.add("AWAITING_FIRE")
    on_time: bool | None = None
    if ticket.status == "COMPLETED":
        on_time = all(c.expedite_state is ExpediteState.DONE for c in courses)
    due_times = [c.due_at for c in scope if c.due_at is not None]
    return TicketView(
        ticket_id=ticket.ticket_id, channel=ticket.channel, status=ticket.status, table=ticket.table,
        covers=ticket.covers, server=ticket.server, delivery_partner=ticket.delivery_partner,
        ordered_at=ticket.ordered_at, promised_at=ticket.promised_at, courier_eta=ticket.courier_eta,
        allergies=list(ticket.allergies),
        elapsed_minutes=round((engine.as_of - ticket.ordered_at).total_seconds() / 60.0, 1),
        portions=sum(l.qty for l in ticket.lines),
        stations=sorted({engine.menu[l.item_id].station for l in ticket.lines}),
        due_at=min(due_times) if due_times else None, predicted_complete_at=predicted_complete,
        slack_minutes=None if slack is None else round(slack, 1),
        expected_lateness_minutes=round(lateness, 1), expedite_state=state, on_time=on_time,
        courier_wait_minutes=courier_wait, repromise_recommended=bool(repromise), repromise_at=repromise_at,
        allergen_conflict=conflicts, flags=sorted(flags), courses=courses)


def allen_cunneen(rho: float, servers: int, scv_service: float, service_minutes: float) -> float | None:
    """Allen-Cunneen G/G/c mean queue wait; None when the station is saturated."""
    if rho >= 1.0 or servers < 1 or service_minutes <= 0:
        return None
    exponent = math.sqrt(2 * (servers + 1)) - 1
    factor = (rho ** exponent) / (servers * (1 - rho))
    return round(((1.0 + scv_service) / 2.0) * factor * service_minutes, 2)


def station_load(engine: Engine, views: list[TicketView]) -> list[dict[str, Any]]:
    active: dict[str, int] = defaultdict(int)
    queued: dict[str, int] = defaultdict(int)
    courses_waiting: dict[str, int] = defaultdict(int)
    for view in views:
        for course in view.courses:
            if course.status is CourseStatus.BUMPED:
                continue
            for station in set(course.stations) | {"EXPO"}:
                courses_waiting[station] += 1
            for item in course.items:
                if item.start_at is not None and item.start_at <= engine.as_of < (item.ready_at or engine.as_of):
                    active[item.station] += item.qty
                else:
                    queued[item.station] += item.qty
            # One assembly per course waits on the pass.
            if course.predicted_ready_at is not None and course.predicted_ready_at <= engine.as_of:
                active["EXPO"] += 1
            else:
                queued["EXPO"] += 1
    out = []
    period = engine.period_at(engine.as_of)
    for station_id, station in engine.stations.items():
        slots = max(1, station.capacity_by_period.get(period, 1))
        mean_service = engine.station_service_minutes.get(station_id, 1.0)
        theoretical = slots * 60.0 / mean_service if mean_service > 0 else 0.0
        actual = engine.station_throughput.get(station_id, 0.0)
        arrivals = engine.station_arrivals.get(station_id, 0.0)
        rho = (arrivals / 60.0) * mean_service / slots if slots else 0.0
        scv = statistics.fmean([engine.cook.scv(i.item_id) for i in engine.menu.values()
                                if i.station == station_id] or [1.0])
        out.append({
            "station": station_id, "name": station.name, "unit": station.unit, "slots_staffed": slots,
            "dedicated_allergen_slots": min(settings.dedicated_allergen_slots, max(slots - 1, 0))
            if station.cross_contact_allergens else 0,
            "cross_contact_allergens": list(station.cross_contact_allergens),
            "active_portions": active.get(station_id, 0), "queued_portions": queued.get(station_id, 0),
            "queue_depth_courses": courses_waiting.get(station_id, 0),
            "mean_service_minutes": round(mean_service, 2),
            "theoretical_portions_per_hour": round(theoretical, 1),
            "actual_portions_per_hour": round(actual, 1),
            "line_efficiency": round(actual / theoretical, 3) if theoretical > 0 else None,
            "offered_load_rho": round(rho, 3), "saturated": rho >= 1.0,
            "modelled_wait_minutes": allen_cunneen(rho, slots, scv, mean_service),
            "measured_wait_minutes": round(engine.station_delay.get(station_id, engine.global_delay), 1),
        })
    out.sort(key=lambda row: -row["offered_load_rho"])
    return out


def board_summary(engine: Engine, views: list[TicketView], scope: list[TicketView],
                  loads: list[dict[str, Any]]) -> dict[str, Any]:
    by_state: dict[str, int] = defaultdict(int)
    by_status: dict[str, int] = defaultdict(int)
    by_channel: dict[str, int] = defaultdict(int)
    by_course_status: dict[str, int] = defaultdict(int)
    flags: dict[str, int] = defaultdict(int)
    predicted_on_time = predicted_total = 0
    for view in views:
        by_state[view.expedite_state.value] += 1
        by_status[view.status] += 1
        by_channel[view.channel] += 1
        for flag in view.flags:
            flags[flag] += 1
        for course in view.courses:
            by_course_status[course.status.value] += 1
            if course.status is not CourseStatus.BUMPED and course.slack_minutes is not None:
                predicted_total += 1
                predicted_on_time += 1 if course.slack_minutes >= 0 else 0
    observed = engine.observed_ticket_minutes
    done = engine.completed_on_time + engine.completed_late
    on_rail = len(scope)
    bottleneck = loads[0]["station"] if loads else None
    return {
        "tickets_total": len(views),
        "tickets_by_expedite_state": dict(sorted(by_state.items())),
        "tickets_by_status": dict(sorted(by_status.items())),
        "tickets_by_channel": dict(sorted(by_channel.items())),
        "courses_by_status": dict(sorted(by_course_status.items())),
        "flag_counts": dict(sorted(flags.items())),
        "late_tickets": by_state.get("LATE", 0) + by_state.get("CRITICAL", 0),
        "allergen_tickets": sum(1 for v in views if v.allergies),
        "allergen_conflicts": sum(1 for v in views if v.allergen_conflict),
        "repromise_recommended": sum(1 for v in views if v.repromise_recommended),
        "completed_courses": done,
        "on_time_pct_completed": round(100.0 * engine.completed_on_time / done, 1) if done else None,
        "predicted_on_time_pct_open": round(100.0 * predicted_on_time / predicted_total, 1)
        if predicted_total else None,
        "avg_ticket_minutes": round(statistics.fmean(observed), 1) if observed else None,
        "p90_ticket_minutes": round(observed[min(len(observed) - 1, int(len(observed) * 0.9))], 1)
        if observed else None,
        "median_queue_delay_minutes": round(engine.global_delay, 1),
        "bottleneck_station": bottleneck,
        "station_load": loads,
        "rail_capacity": {"capacity_tickets": settings.rail_capacity_tickets, "tickets_on_rail": on_rail,
                          "overflow_tickets": max(0, on_rail - settings.rail_capacity_tickets),
                          "utilisation": round(on_rail / settings.rail_capacity_tickets, 3)},
        "eighty_six_board": list(engine.eighty_six),
        "cook_model": {"observations": engine.cook.observations,
                       "pooled_log_sigma": round(engine.cook.pooled_sigma, 4),
                       "modifier_factors": engine.cook.modifier_factors()},
    }


# =========================================================================== #
# Fire planner                                                                #
# =========================================================================== #
class PlanTask:
    __slots__ = ("line", "ticket", "course", "station", "duration", "portions", "segregated", "allergens",
                 "task", "batch_id", "batched_into")

    def __init__(self, ticket: Ticket, course: int, line: TicketLine, station: str, duration: float,
                 portions: int, segregated: list[str], allergens: frozenset) -> None:
        self.ticket = ticket
        self.course = course
        self.line = line
        self.station = station
        self.duration = duration
        self.portions = portions
        self.segregated = segregated
        self.allergens = allergens
        self.task: SlotTask | None = None
        self.batch_id: str | None = None
        self.batched_into = False


class FirePlanner:
    """Sequences fireable courses and books them into station slots."""

    def __init__(self, engine: Engine, horizon_minutes: int, stations_filter: set[str] | None,
                 allow_batching: bool, courier_priority: bool) -> None:
        self.engine = engine
        self.now = engine.as_of.timestamp()
        self.horizon = horizon_minutes
        self.stations_filter = stations_filter
        self.allow_batching = allow_batching
        self.courier_priority = courier_priority
        self.sims = {sid: StationSim(st, engine.period_at) for sid, st in engine.stations.items()}
        self.batches: dict[tuple[str, int, str], list[tuple[SlotTask, str, int]]] = defaultdict(list)
        self.seed_in_flight()

    def seed_in_flight(self) -> None:
        """Book the work already on the line so new fires queue behind it."""
        engine = self.engine
        pending: list[tuple[float, str, Ticket, TicketLine, float]] = []
        for ticket in engine.tickets.values():
            for course in ticket.courses:
                if course.fired_at is None or course.bumped_at is not None:
                    continue
                fired = course.fired_at.timestamp()
                for line in ticket.lines:
                    if line.course != course.course:
                        continue
                    station = engine.menu[line.item_id].station
                    duration = engine.cook.seconds(line.item_id, line.modifiers)
                    delay = engine.station_delay.get(station, engine.global_delay) * 60.0
                    start = max(fired + delay, self.now - duration)
                    pending.append((start, station, ticket, line, duration))
        pending.sort(key=lambda row: (row[0], row[1]))
        for start, station, ticket, line, duration in pending:
            self.sims[station].book(start, duration, line.item_id, line.qty,
                                    bool(engine.line_segregated(ticket, line)),
                                    engine.line_allergens(line), "IN_FLIGHT")

    # ---- candidate selection --------------------------------------------- #
    def fireable(self, ticket: Ticket, pre_fire: bool, forced: bool) -> TicketCourse | None:
        pending = [c for c in ticket.courses if c.fired_at is None]
        if not pending:
            return None
        target = min(pending, key=lambda c: c.course)
        earlier = [c for c in ticket.courses if c.course < target.course]
        if forced:
            return target
        if all(c.bumped_at is not None for c in earlier):
            return target
        if not pre_fire:
            return None
        # Pre-fire: the previous course is predicted off the pass within the lead time.
        for course in earlier:
            if course.bumped_at is not None:
                continue
            lines = [l for l in ticket.lines if l.course == course.course]
            if not lines or course.fired_at is None:
                return None
            ready = course.fired_at + timedelta(minutes=self.engine.sync_cook_minutes(lines)
                                               + self.engine.queue_minutes(lines))
            if (ready - self.engine.as_of).total_seconds() / 60.0 > settings.pre_fire_lead_minutes:
                return None
        return target

    def priority(self, ticket: Ticket, course: TicketCourse) -> tuple[float, float]:
        lines = [l for l in ticket.lines if l.course == course.course]
        engine = self.engine
        work = engine.sync_cook_minutes(lines) + engine.queue_minutes(lines)
        due = engine.course_due(ticket, course.course, engine.as_of)
        if due is None:
            due = engine.as_of + timedelta(minutes=engine.standard_minutes(
                engine.period_at(engine.as_of), course.course))
        effective = due
        if self.courier_priority and ticket.channel == "DELIVERY" and ticket.courier_eta is not None:
            effective = min(effective,
                            ticket.courier_eta - timedelta(minutes=engine.restaurant.courier_handoff_minutes))
        slack = (effective - engine.as_of).total_seconds() / 60.0 - work
        return (slack, ticket.ordered_at.timestamp())

    # ---- scheduling ------------------------------------------------------ #
    def duration_for(self, line: TicketLine, segregated: list[str]) -> float:
        base = self.engine.cook.seconds(line.item_id, line.modifiers)
        if segregated:
            base += settings.allergen_changeover_seconds
        return base

    def plan_batches(self, jobs: list[tuple[Ticket, TicketCourse, list[TicketLine]]]) -> int:
        """Drop one pan per group of identical portions: the batch-cook opportunity.

        Groups are formed across tickets in priority order, bounded by the recipe's
        ``max_batch`` and by the batching window -- only courses fired inside the
        same window may share a pan, which for one fire call is every course in it.
        One basket of fries cooks three portions in the time of one, so the saving
        is ``(portions - 1) x cook_minutes`` of station time.
        """
        if not self.allow_batching:
            return 0
        engine = self.engine
        groups: dict[tuple[str, str, bool], list[tuple[str, int, TicketLine, int]]] = defaultdict(list)
        for ticket, course, lines in jobs:
            for line in lines:
                item = engine.menu[line.item_id]
                if not item.batchable:
                    continue
                segregated = bool(engine.line_segregated(ticket, line))
                key = (line.item_id, ",".join(sorted(line.modifiers)), segregated)
                remaining = line.qty
                while remaining > 0:
                    portions = min(item.max_batch, remaining)
                    remaining -= portions
                    groups[key].append((ticket.ticket_id, course.course, line, portions))
        formed = 0
        for key, members in groups.items():
            item = engine.menu[key[0]]
            index = 0
            while index < len(members):
                chunk: list[tuple[str, int, TicketLine, int]] = []
                portions = 0
                while index < len(members) and portions + members[index][3] <= item.max_batch:
                    chunk.append(members[index])
                    portions += members[index][3]
                    index += 1
                line = chunk[0][2]
                duration = engine.cook.seconds(line.item_id, line.modifiers)
                if key[2]:
                    duration += settings.allergen_changeover_seconds
                task = self.sims[item.station].book(self.now, duration, item.item_id, portions, key[2],
                                                    engine.line_allergens(line), "PLAN")
                formed += 1
                batch_id = f"B-{item.station}-{formed:03d}"
                for ticket_id, course_no, member_line, member_portions in chunk:
                    self.batches[(ticket_id, course_no, member_line.line_id)].append(
                        (task, batch_id, member_portions))
        return formed

    def schedule_course(self, ticket: Ticket, course: TicketCourse,
                        lines: list[TicketLine]) -> tuple[list[PlanTask], float]:
        engine = self.engine
        tasks: list[PlanTask] = []
        for line in lines:
            item = engine.menu[line.item_id]
            segregated = engine.line_segregated(ticket, line)
            allergens = engine.line_allergens(line)
            booked = self.batches.get((ticket.ticket_id, course.course, line.line_id))
            if booked:
                for pan, batch_id, portions in booked:
                    task = PlanTask(ticket, course.course, line, item.station, pan.end - pan.start,
                                    portions, segregated, allergens)
                    task.task = pan
                    task.batch_id = batch_id
                    task.batched_into = pan.portions > portions
                    tasks.append(task)
                continue
            remaining = line.qty
            while remaining > 0:
                portions = min(item.max_batch if item.batchable else 1, remaining)
                remaining -= portions
                tasks.append(PlanTask(ticket, course.course, line, item.station,
                                      self.duration_for(line, segregated), portions, segregated, allergens))
        free = [t for t in tasks if t.task is None]
        order = sorted(tasks, key=lambda t: -t.duration)
        fixed = max((t.task.end for t in tasks if t.task is not None), default=self.now)
        target = self.now
        for _attempt in range(settings.schedule_iterations):
            for task in free:
                if task.task is not None:
                    self.sims[task.station].release(task.task)
                    task.task = None
            probes = [self.sims[t.station].probe(self.now, t.duration, bool(t.segregated), t.allergens)[1]
                      + t.duration for t in free]
            target = max([self.now, fixed] + probes)
            achieved = fixed
            for task in order:
                if task.task is not None:
                    continue
                desired = max(self.now, target - task.duration)
                booked = self.sims[task.station].book(desired, task.duration, task.line.item_id, task.portions,
                                                      bool(task.segregated), task.allergens, "PLAN")
                task.task = booked
                achieved = max(achieved, booked.end)
            if achieved <= target + 1e-6:
                target = achieved
                break
            target = achieved
        portions = sum(l.qty for l in lines)
        expo = engine.expo_seconds(portions)
        cook_done = max((t.task.end for t in order if t.task is not None), default=target)
        expo_task = self.sims["EXPO"].book(cook_done, expo, "EXPO", portions, False, frozenset(), "PLAN") \
            if "EXPO" in self.sims else None
        ready = expo_task.end if expo_task is not None else cook_done + expo
        return order, ready


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    if "restaurant" not in raw:
        raise ValueError("dataset is missing the 'restaurant' object")
    state.engine = Engine(
        Restaurant.model_validate(raw["restaurant"]),
        parse_rows(Station, raw, "stations"),
        parse_rows(Modifier, raw, "modifiers"),
        parse_rows(MenuItem, raw, "menu_items"),
        parse_rows(Ingredient, raw, "ingredients"),
        parse_rows(PrepObservation, raw, "prep_history"),
        parse_rows(Ticket, raw, "tickets"),
        raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d tickets, %d menu items, %d prep observations; 86 board: %s",
                len(state.engine.tickets), len(state.engine.menu), state.engine.cook.observations,
                state.engine.eighty_six)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "tickets": len(engine.tickets),
            "open_tickets": sum(1 for t in engine.tickets.values() if t.status != "COMPLETED"),
            "menu_items": len(engine.menu), "stations": len(engine.stations),
            "prep_observations": engine.cook.observations, "service_date": engine.restaurant.service_date.isoformat(),
            "as_of": engine.restaurant.as_of.isoformat().replace("+00:00", "Z"),
            "service_period": engine.period_at(engine.as_of),
            "data_age_seconds": int((utcnow() - engine.as_of).total_seconds()),
            "fired_instructions": len(engine.fired),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/orders/board", response_model=BoardPage, tags=["board"])
def orders_board(
    _: Annotated[str, Depends(require_api_key)],
    station: Annotated[list[str] | None, Query(description="Station ids to include")] = None,
    channel: Annotated[list[Literal["DINE_IN", "PICKUP", "DELIVERY"]] | None, Query()] = None,
    course: Annotated[list[int] | None, Query(description="Course numbers (1 apps, 2 mains, 3 desserts)")] = None,
    status: Annotated[list[Literal["HOLD", "IN_PROGRESS", "COMPLETED"]] | None, Query()] = None,
    expedite_state: Annotated[list[ExpediteState] | None, Query()] = None,
    course_status: Annotated[list[CourseStatus] | None, Query()] = None,
    late_only: Annotated[bool, Query()] = False,
    allergen_flagged: Annotated[bool | None, Query()] = None,
    allergen_conflict: Annotated[bool | None, Query()] = None,
    awaiting_fire: Annotated[bool | None, Query()] = None,
    repromise_only: Annotated[bool, Query()] = False,
    max_slack_minutes: Annotated[float | None, Query(ge=-600, le=600)] = None,
    table: Annotated[str | None, Query(max_length=16)] = None,
    include_items: Annotated[bool, Query()] = True,
    sort_by: Annotated[Literal["promise", "oldest", "slack", "lateness", "ready"], Query()] = "slack",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> BoardPage:
    engine = state.engine
    wanted_status = set(status) if status else {"HOLD", "IN_PROGRESS"}
    stations = {s.upper() for s in station} if station else None
    if stations:
        unknown = sorted(stations - set(engine.stations))
        if unknown:
            raise api_error(404, "STATION_NOT_FOUND", "Unknown station ids.",
                            {"unknown": unknown, "allowed": sorted(engine.stations)})
    channels = set(channel) if channel else None
    courses_wanted = set(course) if course else None
    if courses_wanted and not all(1 <= c <= 9 for c in courses_wanted):
        raise api_error(422, "INVALID_COURSE", "Course numbers must be between 1 and 9.",
                        {"course": sorted(courses_wanted)})
    states = set(expedite_state) if expedite_state else None
    course_states = set(course_status) if course_status else None
    rows: list[TicketView] = []
    scope: list[TicketView] = []
    with engine.lock:
        for ticket in engine.tickets.values():
            live = ticket.status != "COMPLETED"
            if ticket.status not in wanted_status and not live:
                continue
            view = build_ticket_view(engine, ticket)
            if live:
                scope.append(view)
            if ticket.status not in wanted_status:
                continue
            if channels and ticket.channel not in channels:
                continue
            if table and ticket.table != table:
                continue
            if stations and not (set(view.stations) & stations):
                continue
            if courses_wanted and not ({c.course for c in view.courses} & courses_wanted):
                continue
            if course_states and not ({c.status for c in view.courses} & course_states):
                continue
            if states and view.expedite_state not in states:
                continue
            if late_only and view.expedite_state not in (ExpediteState.LATE, ExpediteState.CRITICAL):
                continue
            if allergen_flagged is not None and bool(view.allergies) != allergen_flagged:
                continue
            if allergen_conflict is not None and view.allergen_conflict != allergen_conflict:
                continue
            if awaiting_fire is not None and ("AWAITING_FIRE" in view.flags) != awaiting_fire:
                continue
            if repromise_only and not view.repromise_recommended:
                continue
            if max_slack_minutes is not None and (view.slack_minutes is None
                                                  or view.slack_minutes > max_slack_minutes):
                continue
            if stations:
                view = view.model_copy(update={"courses": [
                    c for c in view.courses if set(c.stations) & stations]})
            rows.append(view)
    far = engine.as_of + timedelta(days=1)
    keys = {
        "promise": lambda v: (v.due_at or far, v.ordered_at),
        "oldest": lambda v: (v.ordered_at, v.ticket_id),
        "slack": lambda v: (v.slack_minutes if v.slack_minutes is not None else 1e9, v.ordered_at),
        "lateness": lambda v: (-v.expected_lateness_minutes, v.ordered_at),
        "ready": lambda v: (v.predicted_complete_at or far, v.ordered_at),
    }
    rows.sort(key=keys[sort_by])
    loads = station_load(engine, scope)
    summary = board_summary(engine, rows, scope, loads)
    window, meta = paginate(rows, page, page_size)
    if not include_items:
        window = [v.model_copy(update={"courses": [c.model_copy(update={"items": []}) for c in v.courses]})
                  for v in window]
    return BoardPage(restaurant_id=engine.restaurant.restaurant_id, service_date=engine.restaurant.service_date,
                     as_of=engine.as_of, service_period=engine.period_at(engine.as_of), data=window,
                     pagination=meta, summary=summary)


def _payload_fingerprint(req: FireRequest) -> str:
    body = req.model_dump(mode="json", exclude={"request_id"})
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


@app.post("/api/v1/orders/fire", response_model=FireResponse, tags=["expediting"])
def orders_fire(req: FireRequest, actor: Annotated[str, Depends(require_api_key)]) -> FireResponse:
    key = str(req.request_id)
    fingerprint = _payload_fingerprint(req)
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    engine = state.engine
    horizon = req.horizon_minutes or settings.default_horizon_minutes
    with engine.lock:
        if req.stations:
            unknown = sorted(set(req.stations) - set(engine.stations))
            if unknown:
                raise api_error(404, "STATION_NOT_FOUND", "Unknown station ids.",
                                {"unknown": unknown, "allowed": sorted(engine.stations)})
        refires: dict[str, list[TicketLine]] = defaultdict(list)
        if req.refire_lines:
            missing_lines = [l for l in req.refire_lines if l not in engine.lines_by_id]
            if missing_lines:
                raise api_error(404, "LINE_NOT_FOUND", "Unknown line ids.", {"unknown": missing_lines[:20]})
            for line_id in req.refire_lines:
                ticket_id, line = engine.lines_by_id[line_id]
                refires[ticket_id].append(line)
        forced: set[str] = set()
        if req.ticket_ids:
            missing = [t for t in req.ticket_ids if t not in engine.tickets]
            if missing:
                raise api_error(404, "TICKET_NOT_FOUND", "Unknown ticket ids.", {"unknown": missing[:20]})
            if len(req.ticket_ids) > settings.max_fire_tickets:
                raise api_error(413, "TOO_MANY_TICKETS",
                                f"At most {settings.max_fire_tickets} tickets per request.",
                                {"requested": len(req.ticket_ids)})
            already = [t for t in req.ticket_ids if t not in refires
                       and all(c.fired_at is not None for c in engine.tickets[t].courses)]
            if already:
                raise api_error(409, "COURSE_ALREADY_FIRED", "Every course on these tickets is already fired.",
                                {"tickets": already[:20]})
            forced = set(req.ticket_ids)
            candidates = [engine.tickets[t] for t in req.ticket_ids]
        else:
            candidates = [t for t in engine.tickets.values() if t.status != "COMPLETED"]
        if refires:
            known = {t.ticket_id for t in candidates}
            candidates = candidates + [engine.tickets[t] for t in refires if t not in known]

        selected: list[tuple[Ticket, TicketCourse]] = []
        planner = FirePlanner(engine, horizon, set(req.stations) if req.stations else None,
                              req.allow_batching, req.courier_priority)
        for ticket in candidates:
            course = planner.fireable(ticket, req.pre_fire, ticket.ticket_id in forced)
            if course is None:
                remakes = refires.get(ticket.ticket_id)
                if remakes:
                    wanted = min(l.course for l in remakes)
                    match = next((c for c in ticket.courses if c.course == wanted), None)
                    if match is not None:
                        selected.append((ticket, match))
                continue
            lines = [l for l in ticket.lines if l.course == course.course]
            if req.stations and not ({engine.menu[l.item_id].station for l in lines} & set(req.stations)):
                continue
            if ticket.ticket_id not in forced and planner.priority(ticket, course)[0] > horizon:
                continue  # it does not need to start inside the horizon yet
            selected.append((ticket, course))
        if not selected:
            raise api_error(422, "NO_FIREABLE_COURSES",
                            "No course is ready to fire under this scope. Name ticket_ids to override.",
                            {"horizon_minutes": horizon, "pre_fire": req.pre_fire})
        if len(selected) > settings.max_fire_tickets:
            raise api_error(413, "TOO_MANY_TICKETS", f"At most {settings.max_fire_tickets} tickets per request.",
                            {"selected": len(selected)})
        selected.sort(key=lambda pair: planner.priority(pair[0], pair[1]))

        stock = {k: v for k, v in engine.on_hand.items()}
        plans: list[FireTicketPlan] = []
        instructions: dict[str, list[FireInstruction]] = defaultdict(list)
        sequence = 0
        commit_actions: list[tuple[Ticket, TicketCourse, list[str], float]] = []
        jobs: list[dict[str, Any]] = []
        # ---- pass 1: allergen and stock screening -- nothing unsafe reaches a pan -- #
        for rank, (ticket, course) in enumerate(selected, 1):
            lines = [l for l in ticket.lines if l.course == course.course]
            remakes = refires.get(ticket.ticket_id, [])
            is_refire = bool(remakes)
            fire_lines = lines if course.fired_at is None else []
            plan_lines = list(fire_lines)
            for line in remakes:
                if line not in plan_lines:
                    plan_lines.append(line)
            if not plan_lines:
                continue
            portion_count = sum(l.qty if l in fire_lines else 1 for l in plan_lines)
            slack, _ = planner.priority(ticket, course)
            due = engine.course_due(ticket, course.course, engine.as_of)
            conflicts = sorted({a for line in plan_lines for a in engine.line_conflicts(ticket, line)})
            if conflicts:
                plans.append(FireTicketPlan(
                    ticket_id=ticket.ticket_id, channel=ticket.channel, course=course.course,
                    course_label=COURSE_LABELS.get(course.course, "MAIN"), decision="BLOCKED_ALLERGEN",
                    priority_rank=rank, slack_at_fire_minutes=round(slack, 1), fire_at=None,
                    predicted_ready_at=None, due_at=due, plate_by=engine.plate_by(ticket, due),
                    expected_lateness_minutes=0.0, expedite_state=ExpediteState.CRITICAL,
                    courier_wait_minutes=None, repromise_recommended=False, repromise_at=None,
                    portions=portion_count, max_hold_minutes=0.0, sync_breach=False,
                    allergen_conflict=conflicts, eighty_six_lines=[],
                    reasons=["Declared allergen still present on the plate; correct the order before firing "
                             "(no modifier removes it)."]))
                continue
            shortfalls: list[EightySixLine] = []
            for line in plan_lines:
                portions = line.qty if line in fire_lines else 1
                need = engine.requirement(line, portions)
                short = [{"ingredient_id": k, "required": str(q),
                          "on_hand": str(stock.get(k, Decimal("0")))}
                         for k, q in need.items() if stock.get(k, Decimal("0")) < q]
                if short:
                    shortfalls.append(EightySixLine(ticket_id=ticket.ticket_id, line_id=line.line_id,
                                                    item_id=line.item_id,
                                                    name=engine.menu[line.item_id].name, shortfall=short))
            if shortfalls:
                plans.append(FireTicketPlan(
                    ticket_id=ticket.ticket_id, channel=ticket.channel, course=course.course,
                    course_label=COURSE_LABELS.get(course.course, "MAIN"), decision="EIGHTY_SIX",
                    priority_rank=rank, slack_at_fire_minutes=round(slack, 1), fire_at=None,
                    predicted_ready_at=None, due_at=due, plate_by=engine.plate_by(ticket, due),
                    expected_lateness_minutes=0.0, expedite_state=ExpediteState.CRITICAL,
                    courier_wait_minutes=None, repromise_recommended=False, repromise_at=None,
                    portions=portion_count, max_hold_minutes=0.0, sync_breach=False,
                    allergen_conflict=[], eighty_six_lines=shortfalls,
                    reasons=["Out of an ingredient: 86 the item and take a substitution from the guest."]))
                continue
            for line in plan_lines:
                for ingredient, qty in engine.requirement(line, line.qty if line in fire_lines else 1).items():
                    stock[ingredient] = stock.get(ingredient, Decimal("0")) - qty
            jobs.append({"ticket": ticket, "course": course, "lines": plan_lines, "rank": rank,
                         "slack": slack, "refire": is_refire, "portions": portion_count, "due": due})

        # ---- pass 2: form batches across the whole wave, then schedule the slots --- #
        batches_formed = planner.plan_batches([(j["ticket"], j["course"], j["lines"]) for j in jobs])
        for job in jobs:
            ticket = job["ticket"]
            course = job["course"]
            plan_lines = job["lines"]
            rank = job["rank"]
            slack = job["slack"]
            is_refire = job["refire"]
            portion_count = job["portions"]
            due = job["due"]
            tasks, ready_ts = planner.schedule_course(ticket, course, plan_lines)
            ready = datetime.fromtimestamp(ready_ts, timezone.utc)
            expo_seconds = engine.expo_seconds(portion_count)
            plate = ready - timedelta(seconds=expo_seconds)
            start_ts = min((t.task.start for t in tasks if t.task is not None), default=planner.now)
            fire_at = datetime.fromtimestamp(start_ts, timezone.utc)
            max_hold = 0.0
            sync_breach = False
            for task in tasks:
                if task.task is None:
                    continue
                sequence += 1
                hold = max(0.0, (plate.timestamp() - task.task.end) / 60.0)
                max_hold = max(max_hold, hold)
                limit = engine.hold_limit_minutes(task.line.item_id)
                if hold > limit:
                    sync_breach = True
                temp, _flags = engine.item_flags(task.line)
                note = f"{task.portions}x {engine.menu[task.line.item_id].name}"
                if task.line.modifiers:
                    note += " (" + ", ".join(engine.modifiers[c].label for c in task.line.modifiers) + ")"
                if task.segregated:
                    note += f" -- allergen segregation: {', '.join(task.segregated)}; dedicated equipment"
                if task.batched_into:
                    note += " -- added to a batch already in the pan"
                instructions[task.station].append(FireInstruction(
                    sequence=sequence, station=task.station, slot=task.task.slot, ticket_id=ticket.ticket_id,
                    course=course.course, line_id=task.line.line_id, item_id=task.line.item_id,
                    name=engine.menu[task.line.item_id].name, portions=task.portions,
                    modifiers=list(task.line.modifiers), batch_id=task.batch_id,
                    batch_portions=task.task.portions,
                    start_at=datetime.fromtimestamp(task.task.start, timezone.utc),
                    ready_at=datetime.fromtimestamp(task.task.end, timezone.utc),
                    cook_minutes=round(task.duration / 60.0, 2),
                    hold_until=plate, hold_minutes=round(hold, 1),
                    segregated_allergens=task.segregated,
                    dedicated_slot=task.task.slot < planner.sims[task.station].dedicated,
                    min_internal_celsius=temp, instruction=note))
            lateness = 0.0 if due is None else max(0.0, (ready - due).total_seconds() / 60.0)
            slack_after = None if due is None else (due - ready).total_seconds() / 60.0
            courier_wait = None
            if ticket.channel == "DELIVERY" and ticket.courier_eta is not None:
                handoff = ticket.courier_eta - timedelta(minutes=engine.restaurant.courier_handoff_minutes)
                courier_wait = round((ready - handoff).total_seconds() / 60.0, 1)
            repromise_at = None
            do_repromise = (ticket.channel in ("PICKUP", "DELIVERY")
                            and lateness > settings.repromise_threshold_minutes)
            if do_repromise:
                repromise_at = engine.repromise(ticket, ready)
            reasons = []
            if is_refire:
                reasons.append("Refire: the remade portion is re-sequenced ahead of the queue.")
            if sync_breach:
                reasons.append("Course cannot be landed together inside the hold-time limits; "
                               "the early item needs a reheat or a remake.")
            if do_repromise:
                reasons.append("Predicted ready time misses the promise: re-quote the guest or courier.")
            if any(l.item_id in engine.eighty_six for l in plan_lines):
                reasons.append("Last portion of an item already off the available-to-promise board.")
            plans.append(FireTicketPlan(
                ticket_id=ticket.ticket_id, channel=ticket.channel, course=course.course,
                course_label=COURSE_LABELS.get(course.course, "MAIN"), decision="FIRE", priority_rank=rank,
                slack_at_fire_minutes=round(slack, 1), fire_at=fire_at, predicted_ready_at=ready, due_at=due,
                plate_by=engine.plate_by(ticket, due), expected_lateness_minutes=round(lateness, 1),
                expedite_state=engine.expedite(slack_after), courier_wait_minutes=courier_wait,
                repromise_recommended=do_repromise, repromise_at=repromise_at,
                portions=portion_count, max_hold_minutes=round(max_hold, 1),
                sync_breach=sync_breach, allergen_conflict=[], eighty_six_lines=[], reasons=reasons))
            commit_actions.append((ticket, course, [l.line_id for l in plan_lines], start_ts))

        period = engine.period_at(engine.as_of)
        station_plans: list[StationPlan] = []
        for station_id, station in engine.stations.items():
            rows = sorted(instructions.get(station_id, []), key=lambda i: (i.start_at, i.slot))
            sim = planner.sims[station_id]
            slots = max(1, station.capacity_by_period.get(period, 1))
            station_plans.append(StationPlan(
                station=station_id, name=station.name, unit=station.unit, slots_staffed=slots,
                dedicated_allergen_slots=sim.dedicated, staffing_period=period, instructions=rows,
                portions=sum(r.portions for r in rows),
                batches=len({r.batch_id for r in rows if r.batch_id}),
                busy_minutes=round(sim.busy_minutes("PLAN"), 1),
                peak_concurrent_slots=sim.peak_concurrent("PLAN"),
                first_start_at=min((r.start_at for r in rows), default=None),
                last_ready_at=max((r.ready_at for r in rows), default=None)))
        station_plans.sort(key=lambda s: (-s.portions, s.station))

        committed = req.mode == "COMMIT"
        if committed:
            for ticket, course, line_ids, start_ts in commit_actions:
                if course.fired_at is None:
                    if (ticket.ticket_id, course.course) in engine.fired_courses:
                        raise api_error(409, "COURSE_ALREADY_FIRED", "This course was already fired.",
                                        {"ticket_id": ticket.ticket_id, "course": course.course})
                    course.fired_at = engine.as_of
                    engine.fired_courses.add((ticket.ticket_id, course.course))
                    ticket.status = "IN_PROGRESS"
                for line_id in line_ids:
                    if req.refire_lines and line_id in req.refire_lines:
                        engine.refired_lines.add(line_id)
                engine.fired.append(FiredRecord(
                    instruction_id=f"FIRE-{uuid.uuid4().hex[:10].upper()}", request_id=key,
                    ticket_id=ticket.ticket_id, course=course.course, line_ids=line_ids,
                    fired_at=engine.as_of, actor=actor))
            engine.refresh()

        fired_plans = [p for p in plans if p.decision == "FIRE"]
        summary = {
            "courses_considered": len(selected),
            "courses_fired": len(fired_plans),
            "courses_blocked_allergen": sum(1 for p in plans if p.decision == "BLOCKED_ALLERGEN"),
            "courses_eighty_sixed": sum(1 for p in plans if p.decision == "EIGHTY_SIX"),
            "portions": sum(p.portions for p in fired_plans),
            "instructions": sequence,
            "batches_formed": batches_formed,
            "batched_instructions": sum(1 for plan in station_plans for i in plan.instructions if i.batch_id),
            "batch_minutes_saved": round(sum(
                (p - 1) * m for p, m in {i.batch_id: (i.batch_portions, i.cook_minutes)
                                         for plan in station_plans for i in plan.instructions
                                         if i.batch_id}.values()), 1),
            "segregated_instructions": sum(1 for plan in station_plans for i in plan.instructions
                                           if i.segregated_allergens),
            "tickets_predicted_late": sum(1 for p in fired_plans if p.expected_lateness_minutes > 0),
            "expected_lateness_minutes_total": round(
                sum(p.expected_lateness_minutes for p in fired_plans), 1),
            "max_expected_lateness_minutes": round(
                max((p.expected_lateness_minutes for p in fired_plans), default=0.0), 1),
            "repromises": sum(1 for p in plans if p.repromise_recommended),
            "sync_breaches": sum(1 for p in fired_plans if p.sync_breach),
            "courier_waits": sum(1 for p in fired_plans
                                 if p.courier_wait_minutes is not None and p.courier_wait_minutes > 0),
            "last_ready_at": max((p.predicted_ready_at for p in fired_plans if p.predicted_ready_at),
                                 default=None),
            "by_station": {p.station: p.portions for p in station_plans if p.portions},
            "staffing_period": period,
        }
        if summary["last_ready_at"] is not None:
            summary["last_ready_at"] = summary["last_ready_at"].isoformat().replace("+00:00", "Z")
        response = FireResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
            as_of=engine.as_of, service_period=period, horizon_minutes=horizon,
            tickets=sorted(plans, key=lambda p: p.priority_rank), stations=station_plans,
            eighty_six_board=list(engine.eighty_six), summary=summary, note=req.note)
    state.idempotency.put(key, {"fingerprint": fingerprint, "response": response})
    logger.info("fire %s mode=%s considered=%d fired=%d portions=%d blocked=%d 86=%d late=%d actor=%s",
                req.request_id, req.mode, len(selected), summary["courses_fired"], summary["portions"],
                summary["courses_blocked_allergen"], summary["courses_eighty_sixed"],
                summary["tickets_predicted_late"], actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
