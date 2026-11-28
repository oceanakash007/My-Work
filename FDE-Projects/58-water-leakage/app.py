"""
app.py -- Water Network Leakage: the IWA Water Balance, District Night Flow &
    an Economic Reduction Programme
=============================================================================

A service over twenty-six days of night-flow logging across 250 district metered
areas: 6,500 zone-days, each carrying the inlet meter's night window, the day's
pressure, the day's billed and unbilled consumption and the errors in between,
together with the zones themselves and the leakage-reduction schemes available in
each.

Leakage is never measured. It is inferred twice, by two methods that have to
agree.

From the bottom up: the minimum flow through the night window, less what is
legitimately being used at that hour, scaled from an hourly rate to a daily volume
by the night-day factor -- which is not twenty-four, because leakage follows
pressure and pressure is highest exactly when the night flow is read.

From the top down: the water put into the zone, less everything that can be
accounted for -- what was billed, what was authorised but not billed, what was
taken without authority, what the customer meters failed to register at low flows,
and what the billing system lost track of.

Where the two disagree by more than the tolerance, one of them is wrong. Finding
that out is the point of the exercise, and it is why this service computes both and
reports the divergence rather than picking one and calling it leakage.

Endpoints
---------
GET  /api/v1/zone-days          Per zone-day: the night flow analysis, the burst
                                test against the zone's own history, the day's
                                water balance and the two methods side by side.
POST /api/v1/leakage/programme  Choose the schemes that save the most water for a
                                budget -- one per zone, solved exactly;
                                SIMULATE or COMMIT.
GET  /api/v1/dmas/balance       Per zone: the standard water balance over the
                                period, the unavoidable losses, the infrastructure
                                leakage index and its band, and what each scheme
                                would be worth.
GET  /health                    Liveness and readiness.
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
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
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
DEV_API_KEY = "dev-leak-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``LEAK_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="LEAK_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set LEAK_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Water Network Leakage: the IWA Water Balance, District "
                     "Night Flow & an Economic Reduction Programme")
    dataset_path: Path = BASE_DIR / "water_leakage.json"
    max_programme_zones: int = Field(default=400, ge=1, le=5_000)
    max_programme_budget_gbp: float = Field(default=120_000_000.0, gt=0)


settings = Settings()
logger = configure_logging("leak")

FLAGS = {
    "TELEMETRY_GAP": "Readings are missing from the night window, so the minimum "
                     "is taken from fewer samples than it should be.",
    "METER_FLATLINE": "Every reading in the window is identical, which a flow "
                      "meter does not do unless it has stopped reporting.",
    "NEGATIVE_NET_NIGHT_FLOW": "Legitimate night use is larger than the night "
                               "flow, so either the night use is overstated or "
                               "the meter is under-reading.",
    "BURST_SUSPECTED": "The net night flow has stepped above the zone's own "
                       "baseline by more than the detection threshold.",
    "BURST_SUSTAINED": "The step has persisted past the awareness period, so it "
                       "is a leak and not a one-night anomaly.",
    "REPAIR_OVERDUE": "The step has been there longer than the repair target "
                      "allows.",
    "LARGE_USER_EVENT_EXPLAINS_STEP": "The step is the size of a burst, but a "
                                      "large user declared an event that night, "
                                      "so it is consumption rather than leakage.",
    "LEAKAGE_ABOVE_TARGET": "Leakage per property per day is above the reporting "
                            "target.",
    "HIGH_LEAKAGE_PER_KM": "Leakage per kilometre of main is above the reporting "
                           "threshold.",
    "EXCESS_PRESSURE": "The zone is running with more head than its critical "
                       "point needs, which costs leakage and bursts.",
    "PRESSURE_BELOW_MINIMUM": "The critical point falls below the regulatory "
                              "minimum head at peak demand.",
    "NON_HOUSEHOLD_NIGHT_USE_IMPLAUSIBLE": "The non-household night use declared "
                                           "is too large a share of the zone's "
                                           "whole daily non-household use.",
    "MNF_EXCEEDS_DAILY_MEAN": "The minimum night flow is above the day's mean "
                              "flow, which no real demand profile does.",
    "BOUNDARY_VALVE_SUSPECTED_OPEN": "The day's input has jumped without the night "
                                     "flow following it, which is what an open "
                                     "boundary valve looks like.",
    "METER_BELOW_MINIMUM_FLOW": "The night flow is below the inlet meter's lowest "
                                "accurate flow, so the reading cannot be relied "
                                "on.",
    "METER_ABOVE_MAXIMUM_FLOW": "The day's peak flow is above the inlet meter's "
                                "maximum, so the volume is understated.",
    "BELOW_UNAVOIDABLE_LEAKAGE": "The zone appears to be leaking less than is "
                                 "physically unavoidable, which means the "
                                 "measurement is wrong and not the network.",
    "RECONCILIATION_GAP": "The top-down and bottom-up estimates of real losses "
                          "disagree by more than the tolerance.",
    "DATA_HANDLING_ERROR_MATERIAL": "The billing data-handling error is a material "
                                    "share of the water put into the zone.",
    "UNAUTHORISED_CONSUMPTION_MATERIAL": "Unauthorised consumption is a material "
                                         "share of the water put into the zone.",
    "LEAKAGE_ROSE_AFTER_REPAIR": "A repair was completed and the night flow went "
                                 "up, so either the wrong leak was fixed or "
                                 "another was disturbed.",
    "PRESSURE_MANAGEMENT_ACTIVE": "The zone was under active pressure control that "
                                  "day, so its leakage is already suppressed.",
}

SEVERITY_OF_FLAG = {
    "PRESSURE_BELOW_MINIMUM": "CRITICAL",
    "REPAIR_OVERDUE": "CRITICAL",
    "BURST_SUSTAINED": "HIGH",
    "BOUNDARY_VALVE_SUSPECTED_OPEN": "HIGH",
    "RECONCILIATION_GAP": "HIGH",
    "LEAKAGE_ABOVE_TARGET": "HIGH",
    "LEAKAGE_ROSE_AFTER_REPAIR": "HIGH",
    "METER_FLATLINE": "HIGH",
    "BURST_SUSPECTED": "MEDIUM",
    "HIGH_LEAKAGE_PER_KM": "MEDIUM",
    "EXCESS_PRESSURE": "MEDIUM",
    "NEGATIVE_NET_NIGHT_FLOW": "MEDIUM",
    "BELOW_UNAVOIDABLE_LEAKAGE": "MEDIUM",
    "MNF_EXCEEDS_DAILY_MEAN": "MEDIUM",
    "NON_HOUSEHOLD_NIGHT_USE_IMPLAUSIBLE": "MEDIUM",
    "METER_BELOW_MINIMUM_FLOW": "MEDIUM",
    "METER_ABOVE_MAXIMUM_FLOW": "MEDIUM",
    "DATA_HANDLING_ERROR_MATERIAL": "MEDIUM",
    "UNAUTHORISED_CONSUMPTION_MATERIAL": "MEDIUM",
    "TELEMETRY_GAP": "LOW",
    "LARGE_USER_EVENT_EXPLAINS_STEP": "LOW",
    "PRESSURE_MANAGEMENT_ACTIVE": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# A zone-day carrying one of these is a measurement problem, not a network one:
# the leakage figure derived from it should not be believed.
MEASUREMENT_FLAGS = ("TELEMETRY_GAP", "METER_FLATLINE",
                     "NEGATIVE_NET_NIGHT_FLOW", "MNF_EXCEEDS_DAILY_MEAN",
                     "METER_BELOW_MINIMUM_FLOW", "METER_ABOVE_MAXIMUM_FLOW",
                     "BELOW_UNAVOIDABLE_LEAKAGE",
                     "NON_HOUSEHOLD_NIGHT_USE_IMPLAUSIBLE")
LOW_FLOW_CONSUMPTION_SHARE = 0.25
SUPPLY_PIPE_LOSS_M3_PER_DAY = 0.21
MAINS_REPLACEMENT_RECOVERY = 0.85


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    first_reading_date: date
    last_reading_date: date
    night_window_start_hour: int = Field(ge=0, le=23)
    night_window_readings: int = Field(ge=1, le=96)
    reading_interval_minutes: int = Field(ge=1, le=60)
    household_night_use_litres_per_property_hour: float = Field(gt=0)
    exceptional_night_user_share: float = Field(ge=0, le=1)
    exceptional_night_use_litres_per_hour: float = Field(ge=0)
    uarl_mains_coefficient: float = Field(gt=0)
    uarl_connection_coefficient: float = Field(gt=0)
    uarl_private_pipe_coefficient: float = Field(gt=0)
    minimum_service_pressure_m: float = Field(gt=0)
    pressure_headroom_m: float = Field(gt=0)
    burst_absolute_threshold_m3_per_hour: float = Field(gt=0)
    burst_relative_threshold: float = Field(gt=0)
    baseline_days: int = Field(ge=1)
    awareness_days: int = Field(ge=1)
    repair_target_days: int = Field(ge=1)
    leakage_target_litres_per_property_day: float = Field(gt=0)
    leakage_target_m3_per_km_day: float = Field(gt=0)
    reconciliation_tolerance: float = Field(gt=0, lt=1)
    data_error_tolerance: float = Field(gt=0, lt=1)
    unauthorised_tolerance: float = Field(gt=0, lt=1)
    non_household_night_share_limit: float = Field(gt=0, lt=1)
    low_flow_consumption_share: float = Field(gt=0, lt=1)
    supply_pipe_loss_m3_per_day: float = Field(gt=0)
    mains_replacement_recovery: float = Field(gt=0, le=1)
    programme_cost_unit_gbp: float = Field(gt=0)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class BalanceComponent(StrictModel):
    component: str
    parent: str | None = None
    note: str


class IliBand(StrictModel):
    band: Literal["A", "B", "C", "D"]
    index_from: float = Field(ge=0)
    index_to: float | None = None
    note: str


class N1Exponent(StrictModel):
    regime: str
    exponent: float = Field(gt=0)
    note: str


class MeterClass(StrictModel):
    meter_class: str
    flow_ratio: float = Field(gt=1)
    under_registration_below_q2: float = Field(ge=0, le=1)
    permitted_error_pct_above_q2: float = Field(ge=0)
    note: str


class PipeMaterial(StrictModel):
    material: str
    bursts_per_km_year: float = Field(ge=0)
    leakage_regime: str
    typical_laid_year: int = Field(ge=1800, le=2100)
    note: str


class DiurnalShape(StrictModel):
    shape: str
    hourly_pressure_multiple: list[float] = Field(min_length=24, max_length=24)
    note: str


class Dma(StrictModel):
    dma_id: str
    name: str
    zone_type: str
    diurnal_shape: str
    properties: int = Field(gt=0)
    void_properties: int = Field(ge=0)
    occupied_properties: int = Field(gt=0)
    service_connections: int = Field(gt=0)
    mains_length_km: float = Field(gt=0)
    private_pipe_length_km: float = Field(gt=0)
    dominant_material: str
    leakage_regime: str
    n1_exponent: float = Field(gt=0)
    average_zone_pressure_m: float = Field(gt=0)
    critical_point_pressure_m: float = Field(gt=0)
    required_pressure_m: float = Field(gt=0)
    inlet_meter_class: str
    inlet_meter_permanent_flow_m3_per_hour: float = Field(gt=0)
    non_household_daily_use_m3: float = Field(ge=0)
    note: str


class Intervention(StrictModel):
    intervention_id: str
    dma_id: str
    intervention_type: Literal["PRESSURE_MANAGEMENT", "ACTIVE_LEAKAGE_CONTROL",
                               "MAINS_REPLACEMENT", "SUPPLY_PIPE_REPLACEMENT"]
    capital_cost_gbp: float = Field(gt=0)
    target_pressure_m: float | None = None
    detection_coverage: float | None = None
    replacement_km: float | None = None
    connections_treated: int | None = None
    lifetime_years: int = Field(gt=0)
    note: str


class ZoneDay(StrictModel):
    zone_day_id: str
    dma_id: str
    reading_date: date
    night_flow_readings_m3_per_hour: list[float | None] = Field(min_length=1)
    daily_input_m3: float = Field(gt=0)
    peak_flow_m3_per_hour: float = Field(gt=0)
    average_zone_pressure_m: float = Field(gt=0)
    night_pressure_m: float = Field(gt=0)
    non_household_night_use_m3_per_hour: float = Field(ge=0)
    billed_metered_m3: float = Field(ge=0)
    billed_unmetered_m3: float = Field(ge=0)
    unbilled_metered_m3: float = Field(ge=0)
    unbilled_unmetered_m3: float = Field(ge=0)
    unauthorised_consumption_m3: float = Field(ge=0)
    data_transfer_error_m3: float = Field(ge=0)
    large_user_event: bool
    pressure_managed: bool
    repair_completed: bool
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# The leakage methods                                                         #
# =========================================================================== #
def legitimate_night_use_m3_per_hour(policy: Policy, occupied_properties: int,
                                     non_household_m3_per_hour: float) -> float:
    """What is genuinely being used in the zone at two in the morning.

    Two components and not one. Nearly every property uses a trickle -- a cistern
    refilling, an ice maker -- and the industry figure for that is small and well
    established. A minority of properties have something that runs properly at
    night, and leaving them out is what makes a clean zone look like a leaking
    one.
    """
    ordinary = (occupied_properties
                * policy.household_night_use_litres_per_property_hour / 1000.0)
    exceptional = (occupied_properties * policy.exceptional_night_user_share
                   * policy.exceptional_night_use_litres_per_hour / 1000.0)
    return ordinary + exceptional + non_household_m3_per_hour


def night_day_factor(shape: list[float], night_hour: int, n1: float) -> float:
    """The hours-per-day the night leakage rate is worth.

    Leakage is not constant through the day: it follows pressure, and pressure is
    highest when demand is lowest, which is exactly when the night flow is
    measured. Multiplying a night rate by twenty-four would therefore overstate
    the day. The night-day factor is the sum over the day of the pressure ratio
    raised to the leakage exponent, which is dimensionally hours and is almost
    always less than twenty-four.
    """
    reference = shape[night_hour]
    if reference <= 0.0:
        return 24.0
    return sum((value / reference) ** n1 for value in shape)


def unavoidable_real_losses_litres_per_day(policy: Policy, mains_km: float,
                                           connections: int,
                                           private_pipe_km: float,
                                           pressure_m: float) -> float:
    """The International Water Association's unavoidable annual real losses.

    Three terms because leakage comes from three places -- the mains, the
    connections and the private pipe between the main and the meter -- and the
    whole thing scales with pressure, because every leak does.
    """
    return ((policy.uarl_mains_coefficient * mains_km
             + policy.uarl_connection_coefficient * connections
             + policy.uarl_private_pipe_coefficient * private_pipe_km)
            * pressure_m)


def pressure_corrected(leakage: float, from_pressure_m: float,
                       to_pressure_m: float, n1: float) -> float:
    """What the same leaks would lose at a different pressure.

    The FAVAD relationship, which is a power law and not a proportion. Treating it
    as a proportion -- ten per cent less pressure, ten per cent less leakage --
    understates what pressure management is worth on a flexible network and
    overstates it on a rigid one, and those are the two cases the exponent exists
    to separate.
    """
    if from_pressure_m <= 0.0:
        return leakage
    return leakage * (max(0.0, to_pressure_m) / from_pressure_m) ** n1


def meter_under_registration_m3(policy: Policy, billed_metered_m3: float,
                                meter_class: MeterClass) -> float:
    """What the customer meters failed to record.

    A meter is accurate between its lowest and highest rated flows and
    under-registers below the lower one. A quarter of household consumption
    arrives as a trickle, so a quarter of it is measured by a meter that is
    outside its own accuracy class -- which is apparent loss, not leakage, and
    belongs on the other side of the water balance.
    """
    return (billed_metered_m3 * policy.low_flow_consumption_share
            * meter_class.under_registration_below_q2)


def intervention_saving_m3_per_day(intervention: Intervention, zone: Dma,
                                   leakage_m3_per_day: float,
                                   unavoidable_litres_per_day: float,
                                   policy: Policy) -> float:
    """What a scheme would save, worked out against what the zone leaks now.

    Pressure management is a power law, not a proportion. Active leakage control
    can only recover what is recoverable, so it works on the excess over the
    unavoidable level and not on the whole of it. Replacing a share of the mains
    recovers a share of the leakage, less what the new pipe will still lose.
    """
    kind = intervention.intervention_type
    if kind == "PRESSURE_MANAGEMENT":
        target = intervention.target_pressure_m
        if target is None or target < zone.required_pressure_m:
            return 0.0
        after = pressure_corrected(leakage_m3_per_day,
                                   zone.average_zone_pressure_m, target,
                                   zone.n1_exponent)
        return max(0.0, leakage_m3_per_day - after)
    if kind == "ACTIVE_LEAKAGE_CONTROL":
        coverage = intervention.detection_coverage or 0.0
        recoverable = max(0.0, leakage_m3_per_day
                          - unavoidable_litres_per_day / 1000.0)
        return recoverable * coverage
    if kind == "MAINS_REPLACEMENT":
        replaced = intervention.replacement_km or 0.0
        if zone.mains_length_km <= 0.0:
            return 0.0
        share = min(1.0, replaced / zone.mains_length_km)
        return (leakage_m3_per_day * share
                * policy.mains_replacement_recovery)
    connections = intervention.connections_treated or 0
    return min(leakage_m3_per_day,
               connections * policy.supply_pipe_loss_m3_per_day)


def median(values: list[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def choose_programme(groups: list[list[tuple[int, float, str]]],
                     budget_units: int) -> list[str]:
    """Pick at most one scheme per zone, for the most water inside the budget.

    This is a multiple-choice knapsack and it is solved exactly rather than
    greedily. Greedy by cost per megalitre is the obvious thing and it is wrong in
    a way that matters: a cheap scheme that saves little can crowd out a dearer one
    that saves far more, and the shortfall is real water. The costs are rounded
    *up* to the budget's unit before the search, so the programme the service
    returns can never cost more than the budget it was given.
    """
    best = [0.0] * (budget_units + 1)
    picks: list[list[int | None]] = []
    for options in groups:
        following = best[:]
        chosen: list[int | None] = [None] * (budget_units + 1)
        for units in range(budget_units + 1):
            for index, (cost, saving, _) in enumerate(options):
                if cost <= units:
                    candidate = best[units - cost] + saving
                    if candidate > following[units] + 1e-12:
                        following[units] = candidate
                        chosen[units] = index
        best = following
        picks.append(chosen)

    taken: list[str] = []
    units = budget_units
    for position in range(len(groups) - 1, -1, -1):
        index = picks[position][units]
        if index is None:
            continue
        cost, _, identifier = groups[position][index]
        taken.append(identifier)
        units -= cost
    taken.reverse()
    return taken


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class NightFlowView(BaseModel):
    readings_logged: int
    readings_present: int
    telemetry_gaps: int
    flatline: bool
    minimum_night_flow_m3_per_hour: float | None
    household_night_use_m3_per_hour: float
    non_household_night_use_m3_per_hour: float
    legitimate_night_use_m3_per_hour: float
    net_night_flow_m3_per_hour: float | None
    night_day_factor_hours: float
    daily_leakage_m3: float
    leakage_litres_per_property_day: float
    leakage_m3_per_km_day: float
    unavoidable_litres_per_day: float
    daily_infrastructure_leakage_index: float | None


class BurstView(BaseModel):
    baseline_net_night_flow_m3_per_hour: float | None
    baseline_days_used: int
    step_m3_per_hour: float | None
    absolute_threshold_m3_per_hour: float
    relative_threshold: float
    suspected: bool
    run_days: int
    awareness_days: int
    repair_target_days: int
    large_user_event: bool
    repair_completed: bool
    previous_net_night_flow_m3_per_hour: float | None


class BalanceView(BaseModel):
    system_input_m3: float
    billed_metered_m3: float
    billed_unmetered_m3: float
    unbilled_metered_m3: float
    unbilled_unmetered_m3: float
    authorised_consumption_m3: float
    billed_authorised_m3: float
    unauthorised_consumption_m3: float
    meter_under_registration_m3: float
    data_transfer_error_m3: float
    apparent_losses_m3: float
    water_losses_m3: float
    top_down_real_losses_m3: float
    bottom_up_real_losses_m3: float
    reconciliation_divergence: float
    reconciliation_tolerance: float
    non_revenue_water_m3: float
    non_revenue_water_pct: float


class PressureView(BaseModel):
    average_zone_pressure_m: float
    night_pressure_m: float
    critical_point_pressure_m: float
    critical_point_minimum_m: float
    required_pressure_m: float
    minimum_service_pressure_m: float
    headroom_m: float
    pressure_managed: bool
    n1_exponent: float
    peak_flow_m3_per_hour: float
    inlet_meter_minimum_flow_m3_per_hour: float
    inlet_meter_maximum_flow_m3_per_hour: float


class ZoneDayRow(BaseModel):
    zone_day_id: str
    dma_id: str
    dma_name: str
    zone_type: str
    reading_date: date
    properties: int
    mains_length_km: float
    night_flow: NightFlowView
    burst: BurstView
    balance: BalanceView
    pressure: PressureView
    measurement_reliable: bool
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class ZoneDayPage(BaseModel):
    as_of_utc: datetime
    standard: str
    first_reading_date: date
    last_reading_date: date
    data: list[ZoneDayRow]
    pagination: PageMeta
    summary: dict[str, Any]


class SchemeView(BaseModel):
    intervention_id: str
    intervention_type: str
    capital_cost_gbp: float
    lifetime_years: int
    target_pressure_m: float | None
    detection_coverage: float | None
    replacement_km: float | None
    connections_treated: int | None
    feasible: bool
    saving_m3_per_day: float
    saving_ml_per_year: float
    cost_per_ml_saved_gbp: float | None
    whole_life_cost_per_ml_gbp: float | None
    note: str


class DmaBalanceRow(BaseModel):
    dma_id: str
    name: str
    zone_type: str
    properties: int
    service_connections: int
    mains_length_km: float
    dominant_material: str
    leakage_regime: str
    n1_exponent: float
    days_logged: int
    days_reliable: int
    mean_system_input_m3_per_day: float
    mean_authorised_consumption_m3_per_day: float
    mean_apparent_losses_m3_per_day: float
    mean_real_losses_bottom_up_m3_per_day: float
    mean_real_losses_top_down_m3_per_day: float
    mean_reconciliation_divergence: float
    non_revenue_water_pct: float
    mean_zone_pressure_m: float
    current_annual_real_losses_litres_per_day: float
    unavoidable_annual_real_losses_litres_per_day: float
    infrastructure_leakage_index: float | None
    ili_band: str | None
    ili_band_note: str | None
    leakage_litres_per_property_day: float
    leakage_m3_per_km_day: float
    burst_days: int
    days_with_findings: int
    worst_severity: str | None
    schemes: list[SchemeView]
    best_scheme_id: str | None
    note: str


class DmaBalancePage(BaseModel):
    as_of_utc: datetime
    standard: str
    first_reading_date: date
    last_reading_date: date
    data: list[DmaBalanceRow]
    pagination: PageMeta
    summary: dict[str, Any]


class ProgrammeRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    programme_id: str = Field(pattern=r"^PRG-[A-Z0-9-]{3,24}$")
    programme_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    budget_gbp: float = Field(gt=0)
    dma_id: list[str] | None = Field(default=None, max_length=500)
    zone_type: str | None = None
    intervention_type: list[str] | None = Field(default=None, max_length=8)
    min_infrastructure_leakage_index: float | None = Field(default=None, ge=0)
    exclude_unreliable_zones: bool = True
    note: str | None = Field(default=None, max_length=500)


class ProgrammeRow(BaseModel):
    intervention_id: str
    dma_id: str
    dma_name: str
    intervention_type: str
    capital_cost_gbp: float
    budget_units: int
    saving_m3_per_day: float
    saving_ml_per_year: float
    cost_per_ml_saved_gbp: float
    infrastructure_leakage_index: float | None
    ili_band: str | None
    leakage_before_m3_per_day: float
    leakage_after_m3_per_day: float


class ProgrammeResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    programme_id: str
    programme_name: str
    requested_by: str
    decided_at: datetime
    budget_gbp: float
    budget_unit_gbp: float
    budget_units: int
    zones_considered: int
    zones_excluded_as_unreliable: int
    schemes_considered: int
    schemes_selected: int
    capital_cost_gbp: float
    budget_unspent_gbp: float
    saving_m3_per_day: float
    saving_ml_per_year: float
    cost_per_ml_saved_gbp: float | None
    leakage_before_m3_per_day: float
    leakage_after_m3_per_day: float
    leakage_reduction_pct: float
    zones_moved_into_band_a: int
    greedy_saving_m3_per_day: float
    exact_search: bool
    rows: list[ProgrammeRow]
    warnings: list[str]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    """The zones, their readings in order, and the two estimates of their losses.

    A zone-day cannot be judged on its own. The burst test needs the zone's own
    baseline, which is the median of its recent nights with no step in them, so
    the days are walked in order and the baseline is built as it goes. Everything
    else -- the night flow analysis, the water balance, the pressure tests -- is a
    property of the day and its zone.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.components = parse_rows(BalanceComponent, raw, "balance_components")
        self.bands = parse_rows(IliBand, raw, "ili_bands")
        self.exponents = {e.regime: e
                          for e in parse_rows(N1Exponent, raw, "n1_exponents")}
        self.meter_classes = {c.meter_class: c
                              for c in parse_rows(MeterClass, raw,
                                                  "meter_classes")}
        self.materials = {p.material: p
                          for p in parse_rows(PipeMaterial, raw,
                                              "pipe_materials")}
        self.shapes = {s.shape: s
                       for s in parse_rows(DiurnalShape, raw, "diurnal_shapes")}
        self.zones = {z.dma_id: z for z in parse_rows(Dma, raw, "dmas")}
        self.interventions = {i.intervention_id: i
                              for i in parse_rows(Intervention, raw,
                                                  "interventions")}
        self.days = {d.zone_day_id: d
                     for d in parse_rows(ZoneDay, raw, "zone_days")}
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.committed: dict[str, dict[str, Any]] = {}
        self._index()
        self._evaluate()
        self.rows = {identifier: self._row(record)
                     for identifier, record in self.days.items()}
        self.zone_rows = [self._zone_row(dma_id) for dma_id in sorted(self.zones)]
        self.zone_row_by_id = {row.dma_id: row for row in self.zone_rows}

    def _index(self) -> None:
        self.by_zone: dict[str, list[str]] = defaultdict(list)
        for record in self.days.values():
            self.by_zone[record.dma_id].append(record.zone_day_id)
        for owned in self.by_zone.values():
            owned.sort(key=lambda identifier: (self.days[identifier].reading_date,
                                               identifier))
        self.schemes_by_zone: dict[str, list[str]] = defaultdict(list)
        for intervention in self.interventions.values():
            self.schemes_by_zone[intervention.dma_id].append(
                intervention.intervention_id)
        for owned in self.schemes_by_zone.values():
            owned.sort()

    def band_for(self, index: float | None) -> IliBand | None:
        if index is None:
            return None
        for band in self.bands:
            if index >= band.index_from and (band.index_to is None
                                             or index < band.index_to):
                return band
        return self.bands[-1]

    def evaluate(self, record: ZoneDay,
                 history: list[dict[str, Any]]) -> dict[str, Any]:
        policy = self.policy
        zone = self.zones[record.dma_id]
        shape = self.shapes[zone.diurnal_shape].hourly_pressure_multiple
        meter_class = self.meter_classes[zone.inlet_meter_class]
        raw = record.night_flow_readings_m3_per_hour
        present = [value for value in raw if value is not None]
        minimum_night_flow = min(present) if present else None
        household = (zone.occupied_properties
                     * policy.household_night_use_litres_per_property_hour
                     / 1000.0
                     + zone.occupied_properties * policy.exceptional_night_user_share
                     * policy.exceptional_night_use_litres_per_hour / 1000.0)
        legitimate = legitimate_night_use_m3_per_hour(
            policy, zone.occupied_properties,
            record.non_household_night_use_m3_per_hour)
        factor = night_day_factor(shape, policy.night_window_start_hour,
                                  zone.n1_exponent)
        net = None if minimum_night_flow is None else minimum_night_flow - legitimate
        leakage = 0.0 if net is None else max(0.0, net) * factor
        unavoidable = unavoidable_real_losses_litres_per_day(
            policy, zone.mains_length_km, zone.service_connections,
            zone.private_pipe_length_km, record.average_zone_pressure_m)

        authorised = (record.billed_metered_m3 + record.billed_unmetered_m3
                      + record.unbilled_metered_m3 + record.unbilled_unmetered_m3)
        under_registration = meter_under_registration_m3(
            policy, record.billed_metered_m3, meter_class)
        apparent = (record.unauthorised_consumption_m3 + under_registration
                    + record.data_transfer_error_m3)
        top_down = record.daily_input_m3 - authorised - apparent
        divergence = (abs(top_down - leakage) / record.daily_input_m3
                      if record.daily_input_m3 > 0 else 0.0)

        clean = [row for row in history
                 if not row["burst_suspected"] and row["net_night_flow"] is not None
                 ][-policy.baseline_days:]
        baseline = median([row["net_night_flow"] for row in clean]) \
            if len(clean) >= 5 else None
        inputs = [row["daily_input"] for row in history][-policy.baseline_days:]
        input_baseline = median(inputs) if len(inputs) >= 5 else None
        step = (None if baseline is None or net is None else net - baseline)
        threshold = (policy.burst_absolute_threshold_m3_per_hour
                     if baseline is None
                     else max(policy.burst_absolute_threshold_m3_per_hour,
                              policy.burst_relative_threshold
                              * max(0.0, baseline)))
        stepped = step is not None and step > threshold
        suspected = stepped and not record.large_user_event
        run = 1 if suspected else 0
        if suspected:
            for row in reversed(history):
                if row["burst_suspected"]:
                    run += 1
                else:
                    break
        previous = history[-1] if history else None
        return {
            "readings_present": len(present),
            "telemetry_gaps": len(raw) - len(present),
            "flatline": len(present) >= 2 and max(present) == min(present),
            "minimum_night_flow": minimum_night_flow,
            "household_night_use": household,
            "legitimate_night_use": legitimate,
            "net_night_flow": net,
            "night_day_factor": factor,
            "daily_leakage_m3": leakage,
            "leakage_litres_per_property_day": (leakage * 1000.0
                                                / max(1, zone.properties)),
            "leakage_m3_per_km_day": leakage / max(1e-9, zone.mains_length_km),
            "unavoidable_litres_per_day": unavoidable,
            "daily_ili": (leakage * 1000.0 / unavoidable
                          if unavoidable > 0 else None),
            "authorised_consumption": authorised,
            "meter_under_registration": under_registration,
            "apparent_losses": apparent,
            "top_down_real_losses": top_down,
            "reconciliation_divergence": divergence,
            "daily_input": record.daily_input_m3,
            "baseline_net_night_flow": baseline,
            "baseline_days_used": len(clean),
            "baseline_daily_input": input_baseline,
            "step_m3_per_hour": step,
            "step_threshold": threshold,
            "stepped": stepped,
            "burst_suspected": suspected,
            "burst_run_days": run,
            "critical_point_minimum_m": (record.average_zone_pressure_m
                                         * min(shape)
                                         * zone.critical_point_pressure_m
                                         / zone.average_zone_pressure_m),
            "meter_minimum_flow": (zone.inlet_meter_permanent_flow_m3_per_hour
                                   / meter_class.flow_ratio),
            "meter_maximum_flow": (zone.inlet_meter_permanent_flow_m3_per_hour
                                   * 1.25),
            "previous_net_night_flow": (previous["net_night_flow"] if previous
                                        else None),
        }

    def _flags(self, record: ZoneDay, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        zone = self.zones[record.dma_id]
        flags: list[str] = []
        if view["telemetry_gaps"] > 0:
            flags.append("TELEMETRY_GAP")
        if view["flatline"]:
            flags.append("METER_FLATLINE")
        if view["net_night_flow"] is not None and view["net_night_flow"] < 0.0:
            flags.append("NEGATIVE_NET_NIGHT_FLOW")
        if view["burst_suspected"]:
            flags.append("BURST_SUSPECTED")
            if view["burst_run_days"] >= policy.awareness_days:
                flags.append("BURST_SUSTAINED")
            if view["burst_run_days"] > policy.repair_target_days:
                flags.append("REPAIR_OVERDUE")
        if record.large_user_event and view["stepped"]:
            flags.append("LARGE_USER_EVENT_EXPLAINS_STEP")
        if view["leakage_litres_per_property_day"] \
                > policy.leakage_target_litres_per_property_day:
            flags.append("LEAKAGE_ABOVE_TARGET")
        if view["leakage_m3_per_km_day"] > policy.leakage_target_m3_per_km_day:
            flags.append("HIGH_LEAKAGE_PER_KM")
        if record.average_zone_pressure_m \
                > zone.required_pressure_m + policy.pressure_headroom_m:
            flags.append("EXCESS_PRESSURE")
        if view["critical_point_minimum_m"] < policy.minimum_service_pressure_m:
            flags.append("PRESSURE_BELOW_MINIMUM")
        if record.non_household_night_use_m3_per_hour \
                > zone.non_household_daily_use_m3 \
                * policy.non_household_night_share_limit:
            flags.append("NON_HOUSEHOLD_NIGHT_USE_IMPLAUSIBLE")
        if view["minimum_night_flow"] is not None \
                and view["minimum_night_flow"] > record.daily_input_m3 / 24.0:
            flags.append("MNF_EXCEEDS_DAILY_MEAN")
        if view["baseline_daily_input"] is not None \
                and view["baseline_net_night_flow"] is not None \
                and view["net_night_flow"] is not None \
                and record.daily_input_m3 > view["baseline_daily_input"] * 1.45 \
                and view["net_night_flow"] \
                <= view["baseline_net_night_flow"] * 1.15:
            flags.append("BOUNDARY_VALVE_SUSPECTED_OPEN")
        if view["minimum_night_flow"] is not None \
                and view["minimum_night_flow"] < view["meter_minimum_flow"]:
            flags.append("METER_BELOW_MINIMUM_FLOW")
        if record.peak_flow_m3_per_hour > view["meter_maximum_flow"]:
            flags.append("METER_ABOVE_MAXIMUM_FLOW")
        if view["daily_leakage_m3"] * 1000.0 < view["unavoidable_litres_per_day"]:
            flags.append("BELOW_UNAVOIDABLE_LEAKAGE")
        if view["reconciliation_divergence"] > policy.reconciliation_tolerance:
            flags.append("RECONCILIATION_GAP")
        if record.data_transfer_error_m3 / record.daily_input_m3 \
                > policy.data_error_tolerance:
            flags.append("DATA_HANDLING_ERROR_MATERIAL")
        if record.unauthorised_consumption_m3 / record.daily_input_m3 \
                > policy.unauthorised_tolerance:
            flags.append("UNAUTHORISED_CONSUMPTION_MATERIAL")
        if record.repair_completed \
                and view["previous_net_night_flow"] is not None \
                and view["net_night_flow"] is not None \
                and view["net_night_flow"] \
                > view["previous_net_night_flow"] * 1.15:
            flags.append("LEAKAGE_ROSE_AFTER_REPAIR")
        if record.pressure_managed:
            flags.append("PRESSURE_MANAGEMENT_ACTIVE")
        return sorted(set(flags))

    def _evaluate(self) -> None:
        self.views: dict[str, dict[str, Any]] = {}
        self.flags: dict[str, list[str]] = {}
        for dma_id, owned in self.by_zone.items():
            history: list[dict[str, Any]] = []
            for identifier in owned:
                record = self.days[identifier]
                view = self.evaluate(record, history)
                self.views[identifier] = view
                self.flags[identifier] = self._flags(record, view)
                history.append(view)

    # -- row building ------------------------------------------------------ #
    def _row(self, record: ZoneDay) -> ZoneDayRow:
        policy = self.policy
        view = self.views[record.zone_day_id]
        flags = self.flags[record.zone_day_id]
        zone = self.zones[record.dma_id]
        severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                       key=lambda name: SEVERITY_RANK[name], default=None)
        billed = record.billed_metered_m3 + record.billed_unmetered_m3
        losses = record.daily_input_m3 - view["authorised_consumption"]
        return ZoneDayRow(
            zone_day_id=record.zone_day_id, dma_id=record.dma_id,
            dma_name=zone.name, zone_type=zone.zone_type,
            reading_date=record.reading_date, properties=zone.properties,
            mains_length_km=zone.mains_length_km,
            night_flow=NightFlowView(
                readings_logged=len(record.night_flow_readings_m3_per_hour),
                readings_present=view["readings_present"],
                telemetry_gaps=view["telemetry_gaps"], flatline=view["flatline"],
                minimum_night_flow_m3_per_hour=(
                    round(view["minimum_night_flow"], 5)
                    if view["minimum_night_flow"] is not None else None),
                household_night_use_m3_per_hour=round(view["household_night_use"],
                                                      5),
                non_household_night_use_m3_per_hour=
                record.non_household_night_use_m3_per_hour,
                legitimate_night_use_m3_per_hour=round(view["legitimate_night_use"],
                                                       5),
                net_night_flow_m3_per_hour=(round(view["net_night_flow"], 5)
                                            if view["net_night_flow"] is not None
                                            else None),
                night_day_factor_hours=round(view["night_day_factor"], 5),
                daily_leakage_m3=round(view["daily_leakage_m3"], 4),
                leakage_litres_per_property_day=round(
                    view["leakage_litres_per_property_day"], 3),
                leakage_m3_per_km_day=round(view["leakage_m3_per_km_day"], 4),
                unavoidable_litres_per_day=round(view["unavoidable_litres_per_day"],
                                                 2),
                daily_infrastructure_leakage_index=(round(view["daily_ili"], 4)
                                                    if view["daily_ili"] is not None
                                                    else None)),
            burst=BurstView(
                baseline_net_night_flow_m3_per_hour=(
                    round(view["baseline_net_night_flow"], 5)
                    if view["baseline_net_night_flow"] is not None else None),
                baseline_days_used=view["baseline_days_used"],
                step_m3_per_hour=(round(view["step_m3_per_hour"], 5)
                                  if view["step_m3_per_hour"] is not None
                                  else None),
                absolute_threshold_m3_per_hour=
                policy.burst_absolute_threshold_m3_per_hour,
                relative_threshold=policy.burst_relative_threshold,
                suspected=view["burst_suspected"], run_days=view["burst_run_days"],
                awareness_days=policy.awareness_days,
                repair_target_days=policy.repair_target_days,
                large_user_event=record.large_user_event,
                repair_completed=record.repair_completed,
                previous_net_night_flow_m3_per_hour=(
                    round(view["previous_net_night_flow"], 5)
                    if view["previous_net_night_flow"] is not None else None)),
            balance=BalanceView(
                system_input_m3=record.daily_input_m3,
                billed_metered_m3=record.billed_metered_m3,
                billed_unmetered_m3=record.billed_unmetered_m3,
                unbilled_metered_m3=record.unbilled_metered_m3,
                unbilled_unmetered_m3=record.unbilled_unmetered_m3,
                authorised_consumption_m3=round(view["authorised_consumption"], 4),
                billed_authorised_m3=round(billed, 4),
                unauthorised_consumption_m3=record.unauthorised_consumption_m3,
                meter_under_registration_m3=round(view["meter_under_registration"],
                                                  4),
                data_transfer_error_m3=record.data_transfer_error_m3,
                apparent_losses_m3=round(view["apparent_losses"], 4),
                water_losses_m3=round(losses, 4),
                top_down_real_losses_m3=round(view["top_down_real_losses"], 4),
                bottom_up_real_losses_m3=round(view["daily_leakage_m3"], 4),
                reconciliation_divergence=round(view["reconciliation_divergence"],
                                                6),
                reconciliation_tolerance=policy.reconciliation_tolerance,
                non_revenue_water_m3=round(record.daily_input_m3 - billed, 4),
                non_revenue_water_pct=round(
                    (record.daily_input_m3 - billed) / record.daily_input_m3
                    * 100.0, 3)),
            pressure=PressureView(
                average_zone_pressure_m=record.average_zone_pressure_m,
                night_pressure_m=record.night_pressure_m,
                critical_point_pressure_m=zone.critical_point_pressure_m,
                critical_point_minimum_m=round(view["critical_point_minimum_m"], 3),
                required_pressure_m=zone.required_pressure_m,
                minimum_service_pressure_m=policy.minimum_service_pressure_m,
                headroom_m=policy.pressure_headroom_m,
                pressure_managed=record.pressure_managed,
                n1_exponent=zone.n1_exponent,
                peak_flow_m3_per_hour=record.peak_flow_m3_per_hour,
                inlet_meter_minimum_flow_m3_per_hour=round(
                    view["meter_minimum_flow"], 4),
                inlet_meter_maximum_flow_m3_per_hour=round(
                    view["meter_maximum_flow"], 4)),
            measurement_reliable=not (set(flags) & set(MEASUREMENT_FLAGS)),
            severity=severity, flags=flags,
            flag_notes=[FLAGS[f] for f in flags])

    def zone_leakage(self, dma_id: str) -> tuple[float, float, int, int]:
        """The zone's mean daily leakage, its mean pressure and how it was read.

        Days whose measurement cannot be believed are left out of the mean. A
        flatlined logger or a night flow below the meter's accurate range is not
        evidence that the zone stopped leaking, and averaging it in would move the
        index in exactly the wrong direction.
        """
        total = 0.0
        pressure = 0.0
        reliable = 0
        for identifier in self.by_zone.get(dma_id, []):
            if set(self.flags[identifier]) & set(MEASUREMENT_FLAGS):
                continue
            total += self.views[identifier]["daily_leakage_m3"]
            pressure += self.days[identifier].average_zone_pressure_m
            reliable += 1
        logged = len(self.by_zone.get(dma_id, []))
        if reliable == 0:
            zone = self.zones[dma_id]
            return 0.0, zone.average_zone_pressure_m, logged, 0
        return total / reliable, pressure / reliable, logged, reliable

    def schemes_for(self, dma_id: str, leakage: float,
                    unavoidable: float) -> list[SchemeView]:
        zone = self.zones[dma_id]
        out: list[SchemeView] = []
        for identifier in self.schemes_by_zone.get(dma_id, []):
            intervention = self.interventions[identifier]
            feasible = True
            if intervention.intervention_type == "PRESSURE_MANAGEMENT":
                feasible = (intervention.target_pressure_m is not None
                            and intervention.target_pressure_m
                            >= zone.required_pressure_m)
            saving = intervention_saving_m3_per_day(intervention, zone, leakage,
                                                    unavoidable, self.policy)
            yearly = saving * 365.0 / 1000.0
            out.append(SchemeView(
                intervention_id=identifier,
                intervention_type=intervention.intervention_type,
                capital_cost_gbp=intervention.capital_cost_gbp,
                lifetime_years=intervention.lifetime_years,
                target_pressure_m=intervention.target_pressure_m,
                detection_coverage=intervention.detection_coverage,
                replacement_km=intervention.replacement_km,
                connections_treated=intervention.connections_treated,
                feasible=feasible and saving > 0.0,
                saving_m3_per_day=round(saving, 4),
                saving_ml_per_year=round(yearly, 5),
                cost_per_ml_saved_gbp=(round(intervention.capital_cost_gbp / yearly,
                                             2) if yearly > 0 else None),
                whole_life_cost_per_ml_gbp=(
                    round(intervention.capital_cost_gbp
                          / (yearly * intervention.lifetime_years), 2)
                    if yearly > 0 else None),
                note=intervention.note))
        return out

    def _zone_row(self, dma_id: str) -> DmaBalanceRow:
        zone = self.zones[dma_id]
        identifiers = self.by_zone.get(dma_id, [])
        leakage, pressure, logged, reliable = self.zone_leakage(dma_id)
        unavoidable = unavoidable_real_losses_litres_per_day(
            self.policy, zone.mains_length_km, zone.service_connections,
            zone.private_pipe_length_km, pressure)
        carl = leakage * 1000.0
        index = carl / unavoidable if unavoidable > 0 else None
        band = self.band_for(index)
        used = [identifier for identifier in identifiers
                if not (set(self.flags[identifier]) & set(MEASUREMENT_FLAGS))]
        source = used or identifiers
        mean_input = statistics.fmean(self.days[i].daily_input_m3 for i in source)
        mean_authorised = statistics.fmean(
            self.views[i]["authorised_consumption"] for i in source)
        mean_apparent = statistics.fmean(self.views[i]["apparent_losses"]
                                         for i in source)
        mean_top_down = statistics.fmean(self.views[i]["top_down_real_losses"]
                                         for i in source)
        mean_divergence = statistics.fmean(
            self.views[i]["reconciliation_divergence"] for i in source)
        billed = statistics.fmean(self.days[i].billed_metered_m3
                                  + self.days[i].billed_unmetered_m3
                                  for i in source)
        schemes = self.schemes_for(dma_id, leakage, unavoidable)
        usable = [s for s in schemes if s.feasible and s.cost_per_ml_saved_gbp]
        best = min(usable, key=lambda s: s.cost_per_ml_saved_gbp).intervention_id \
            if usable else None
        severities = [SEVERITY_OF_FLAG[f] for i in identifiers
                      for f in self.flags[i]]
        return DmaBalanceRow(
            dma_id=dma_id, name=zone.name, zone_type=zone.zone_type,
            properties=zone.properties,
            service_connections=zone.service_connections,
            mains_length_km=zone.mains_length_km,
            dominant_material=zone.dominant_material,
            leakage_regime=zone.leakage_regime, n1_exponent=zone.n1_exponent,
            days_logged=logged, days_reliable=reliable,
            mean_system_input_m3_per_day=round(mean_input, 3),
            mean_authorised_consumption_m3_per_day=round(mean_authorised, 3),
            mean_apparent_losses_m3_per_day=round(mean_apparent, 3),
            mean_real_losses_bottom_up_m3_per_day=round(leakage, 3),
            mean_real_losses_top_down_m3_per_day=round(mean_top_down, 3),
            mean_reconciliation_divergence=round(mean_divergence, 5),
            non_revenue_water_pct=round((mean_input - billed) / mean_input * 100.0,
                                        3),
            mean_zone_pressure_m=round(pressure, 3),
            current_annual_real_losses_litres_per_day=round(carl, 2),
            unavoidable_annual_real_losses_litres_per_day=round(unavoidable, 2),
            infrastructure_leakage_index=round(index, 4) if index is not None
            else None,
            ili_band=band.band if band else None,
            ili_band_note=band.note if band else None,
            leakage_litres_per_property_day=round(carl / max(1, zone.properties),
                                                  3),
            leakage_m3_per_km_day=round(leakage / max(1e-9, zone.mains_length_km),
                                        4),
            burst_days=sum(1 for i in identifiers
                           if "BURST_SUSPECTED" in self.flags[i]),
            days_with_findings=sum(1 for i in identifiers if self.flags[i]),
            worst_severity=max(severities, key=lambda s: SEVERITY_RANK[s])
            if severities else None,
            schemes=schemes, best_scheme_id=best, note=zone.note)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    payloads: dict[str, str]
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    state.started_at = utcnow()
    logger.info("Loaded %d zone-days across %d zones with %d schemes",
                len(state.engine.days), len(state.engine.zones),
                len(state.engine.interventions))
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set "
                       "LEAK_API_KEYS.")
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version,
              lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope},
                         404: {"model": ErrorEnvelope},
                         409: {"model": ErrorEnvelope},
                         413: {"model": ErrorEnvelope},
                         422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "zone_days": len(engine.days), "dmas": len(engine.zones),
            "interventions": len(engine.interventions),
            "meter_classes": len(engine.meter_classes),
            "pipe_materials": len(engine.materials),
            "balance_components": len(engine.components),
            "first_reading_date": engine.policy.first_reading_date.isoformat(),
            "last_reading_date": engine.policy.last_reading_date.isoformat(),
            "as_of_utc": engine.as_of.isoformat(),
            "programmes_recorded": len(engine.committed),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


def _unknown(values: list[str], known: set[str], code: str, label: str) -> None:
    missing = sorted(set(values) - known)
    if missing:
        raise api_error(404, code, f"Unknown {label}.",
                        {"unknown": missing, "known": sorted(known)[:40]})


@app.get("/api/v1/zone-days", response_model=ZoneDayPage, tags=["night-flow"])
def zone_days(
        actor: Annotated[str, Depends(require_api_key)],
        dma_id: Annotated[list[str] | None, Query()] = None,
        zone_type: Annotated[list[str] | None, Query()] = None,
        flag: Annotated[list[str] | None, Query()] = None,
        severity: Annotated[list[str] | None, Query()] = None,
        reading_date: date | None = None,
        burst_suspected: bool | None = None,
        measurement_reliable: bool | None = None,
        reconciled: bool | None = None,
        min_leakage_m3_per_day: Annotated[float | None, Query(ge=0)] = None,
        min_daily_ili: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(date|leakage|ili|divergence|"
                                      "step|zone_day_id)$")] = "date",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> ZoneDayPage:
    """Every zone-day: the night flow, the burst test and the day's balance."""
    engine = state.engine
    if dma_id:
        _unknown(dma_id, set(engine.zones), "DMA_NOT_FOUND", "zone")
    if zone_type:
        _unknown(zone_type, {z.zone_type for z in engine.zones.values()},
                 "ZONE_TYPE_NOT_FOUND", "zone type")
    if flag:
        _unknown(flag, set(FLAGS), "FLAG_NOT_FOUND", "flag")
    if severity:
        _unknown(severity, set(SEVERITY_RANK), "SEVERITY_NOT_FOUND", "severity")

    rows = list(engine.rows.values())
    if dma_id:
        wanted = set(dma_id)
        rows = [r for r in rows if r.dma_id in wanted]
    if zone_type:
        wanted = set(zone_type)
        rows = [r for r in rows if r.zone_type in wanted]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        wanted = set(severity)
        rows = [r for r in rows if r.severity in wanted]
    if reading_date:
        rows = [r for r in rows if r.reading_date == reading_date]
    if burst_suspected is not None:
        rows = [r for r in rows if r.burst.suspected == burst_suspected]
    if measurement_reliable is not None:
        rows = [r for r in rows if r.measurement_reliable == measurement_reliable]
    if reconciled is not None:
        rows = [r for r in rows
                if (r.balance.reconciliation_divergence
                    <= r.balance.reconciliation_tolerance) == reconciled]
    if min_leakage_m3_per_day is not None:
        rows = [r for r in rows
                if r.night_flow.daily_leakage_m3 >= min_leakage_m3_per_day]
    if min_daily_ili is not None:
        rows = [r for r in rows
                if r.night_flow.daily_infrastructure_leakage_index is not None
                and r.night_flow.daily_infrastructure_leakage_index
                >= min_daily_ili]

    keys = {
        "date": lambda r: (r.reading_date, r.zone_day_id),
        "leakage": lambda r: (r.night_flow.daily_leakage_m3, r.zone_day_id),
        "ili": lambda r: (r.night_flow.daily_infrastructure_leakage_index or -1.0,
                          r.zone_day_id),
        "divergence": lambda r: (r.balance.reconciliation_divergence,
                                 r.zone_day_id),
        "step": lambda r: (r.burst.step_m3_per_hour
                           if r.burst.step_m3_per_hour is not None else -1e9,
                           r.zone_day_id),
        "zone_day_id": lambda r: r.zone_day_id,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for name in row.flags:
            flag_counts[name] += 1
        if row.severity:
            severity_counts[row.severity] += 1
    leakage = [r.night_flow.daily_leakage_m3 for r in rows]
    summary = {
        "zone_days": len(rows),
        "zones": len({r.dma_id for r in rows}),
        "with_findings": sum(1 for r in rows if r.flags),
        "measurement_unreliable": sum(1 for r in rows
                                      if not r.measurement_reliable),
        "bursts_suspected": sum(1 for r in rows if r.burst.suspected),
        "not_reconciled": sum(1 for r in rows
                              if r.balance.reconciliation_divergence
                              > r.balance.reconciliation_tolerance),
        "total_leakage_m3_per_day": round(sum(leakage), 2) if leakage else 0.0,
        "mean_leakage_m3_per_day": round(statistics.fmean(leakage), 3)
        if leakage else None,
        "mean_non_revenue_water_pct": round(
            statistics.fmean(r.balance.non_revenue_water_pct for r in rows), 3)
        if rows else None,
        "by_flag": dict(sorted(flag_counts.items())),
        "by_severity": dict(sorted(severity_counts.items())),
    }
    return ZoneDayPage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                       first_reading_date=engine.policy.first_reading_date,
                       last_reading_date=engine.policy.last_reading_date,
                       data=page_rows, pagination=meta, summary=summary)


@app.get("/api/v1/dmas/balance", response_model=DmaBalancePage, tags=["balance"])
def dmas_balance(
        actor: Annotated[str, Depends(require_api_key)],
        dma_id: Annotated[list[str] | None, Query()] = None,
        zone_type: Annotated[list[str] | None, Query()] = None,
        band: Annotated[list[str] | None, Query()] = None,
        material: Annotated[list[str] | None, Query()] = None,
        min_ili: Annotated[float | None, Query(ge=0)] = None,
        max_ili: Annotated[float | None, Query(ge=0)] = None,
        has_feasible_scheme: bool | None = None,
        sort_by: Annotated[str, Query(pattern="^(ili|leakage|properties|"
                                      "divergence|non_revenue|dma)$")] = "ili",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "desc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> DmaBalancePage:
    """Each zone's water balance, leakage index and the schemes open to it."""
    engine = state.engine
    if dma_id:
        _unknown(dma_id, set(engine.zones), "DMA_NOT_FOUND", "zone")
    if band:
        _unknown(band, {b.band for b in engine.bands}, "BAND_NOT_FOUND", "band")
    if material:
        _unknown(material, set(engine.materials), "MATERIAL_NOT_FOUND", "material")

    rows = list(engine.zone_rows)
    if dma_id:
        wanted = set(dma_id)
        rows = [r for r in rows if r.dma_id in wanted]
    if zone_type:
        wanted = set(zone_type)
        rows = [r for r in rows if r.zone_type in wanted]
    if band:
        wanted = set(band)
        rows = [r for r in rows if r.ili_band in wanted]
    if material:
        wanted = set(material)
        rows = [r for r in rows if r.dominant_material in wanted]
    if min_ili is not None:
        rows = [r for r in rows if r.infrastructure_leakage_index is not None
                and r.infrastructure_leakage_index >= min_ili]
    if max_ili is not None:
        rows = [r for r in rows if r.infrastructure_leakage_index is not None
                and r.infrastructure_leakage_index <= max_ili]
    if has_feasible_scheme is not None:
        rows = [r for r in rows
                if any(s.feasible for s in r.schemes) == has_feasible_scheme]

    keys = {
        "ili": lambda r: (r.infrastructure_leakage_index or -1.0, r.dma_id),
        "leakage": lambda r: (r.mean_real_losses_bottom_up_m3_per_day, r.dma_id),
        "properties": lambda r: (r.properties, r.dma_id),
        "divergence": lambda r: (r.mean_reconciliation_divergence, r.dma_id),
        "non_revenue": lambda r: (r.non_revenue_water_pct, r.dma_id),
        "dma": lambda r: r.dma_id,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)
    bands: dict[str, int] = defaultdict(int)
    for row in rows:
        if row.ili_band:
            bands[row.ili_band] += 1
    indices = [r.infrastructure_leakage_index for r in rows
               if r.infrastructure_leakage_index is not None]
    summary = {
        "zones": len(rows),
        "properties": sum(r.properties for r in rows),
        "mains_length_km": round(sum(r.mains_length_km for r in rows), 2),
        "total_leakage_m3_per_day": round(
            sum(r.mean_real_losses_bottom_up_m3_per_day for r in rows), 2),
        "mean_infrastructure_leakage_index": round(statistics.fmean(indices), 4)
        if indices else None,
        "by_band": dict(sorted(bands.items())),
        "zones_with_a_feasible_scheme": sum(1 for r in rows
                                            if any(s.feasible
                                                   for s in r.schemes)),
        "best_available_saving_m3_per_day": round(sum(
            max((s.saving_m3_per_day for s in r.schemes if s.feasible),
                default=0.0) for r in rows), 2),
    }
    return DmaBalancePage(as_of_utc=engine.as_of,
                          standard=engine.policy.standard,
                          first_reading_date=engine.policy.first_reading_date,
                          last_reading_date=engine.policy.last_reading_date,
                          data=page_rows, pagination=meta, summary=summary)


@app.post("/api/v1/leakage/programme", response_model=ProgrammeResponse,
          tags=["programme"])
def leakage_programme(req: ProgrammeRequest,
                      actor: Annotated[str, Depends(require_api_key)]
                      ) -> ProgrammeResponse:
    """Choose the schemes that save the most water inside a budget."""
    engine = state.engine
    policy = engine.policy
    key = str(req.request_id)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})
    if req.budget_gbp > settings.max_programme_budget_gbp:
        raise api_error(413, "BUDGET_TOO_LARGE",
                        "The budget is larger than this service will search.",
                        {"budget_gbp": req.budget_gbp,
                         "limit": settings.max_programme_budget_gbp})
    kinds = {"PRESSURE_MANAGEMENT", "ACTIVE_LEAKAGE_CONTROL", "MAINS_REPLACEMENT",
             "SUPPLY_PIPE_REPLACEMENT"}
    if req.intervention_type:
        _unknown(req.intervention_type, kinds, "INTERVENTION_TYPE_NOT_FOUND",
                 "intervention type")

    with engine.lock:
        if req.mode == "COMMIT" and req.programme_id in engine.committed:
            previous = engine.committed[req.programme_id]
            raise api_error(409, "PROGRAMME_ALREADY_COMMITTED",
                            "This programme has already been committed.",
                            {"programme_id": req.programme_id,
                             "decided_at": previous["decided_at"]})

        if req.dma_id:
            _unknown(req.dma_id, set(engine.zones), "DMA_NOT_FOUND", "zone")
        candidates = list(engine.zone_rows)
        if req.dma_id:
            wanted = set(req.dma_id)
            candidates = [r for r in candidates if r.dma_id in wanted]
        if req.zone_type:
            candidates = [r for r in candidates if r.zone_type == req.zone_type]
        if req.min_infrastructure_leakage_index is not None:
            candidates = [r for r in candidates
                          if r.infrastructure_leakage_index is not None
                          and r.infrastructure_leakage_index
                          >= req.min_infrastructure_leakage_index]
        excluded = 0
        if req.exclude_unreliable_zones:
            kept = [r for r in candidates if r.days_reliable >= r.days_logged / 2]
            excluded = len(candidates) - len(kept)
            candidates = kept
        if not candidates:
            raise api_error(422, "NO_ZONES_IN_SCOPE",
                            "No zone matches the filters given.",
                            {"zone_type": req.zone_type,
                             "dma_id": req.dma_id,
                             "min_infrastructure_leakage_index":
                                 req.min_infrastructure_leakage_index})
        if len(candidates) > settings.max_programme_zones:
            raise api_error(413, "TOO_MANY_ZONES",
                            f"At most {settings.max_programme_zones} zones in one "
                            "programme; narrow the filters.",
                            {"in_scope": len(candidates)})

        unit = policy.programme_cost_unit_gbp
        budget_units = int(req.budget_gbp // unit)
        if budget_units < 1:
            raise api_error(422, "BUDGET_BELOW_UNIT",
                            "The budget is smaller than one costing unit, so "
                            "nothing can be chosen.",
                            {"budget_gbp": req.budget_gbp, "unit_gbp": unit})

        groups: list[list[tuple[int, float, str]]] = []
        order: list[DmaBalanceRow] = []
        considered = 0
        details: dict[str, tuple[DmaBalanceRow, SchemeView]] = {}
        for row in candidates:
            options: list[tuple[int, float, str]] = []
            for scheme in row.schemes:
                if not scheme.feasible:
                    continue
                if req.intervention_type \
                        and scheme.intervention_type not in req.intervention_type:
                    continue
                units = max(1, math.ceil(scheme.capital_cost_gbp / unit))
                if units > budget_units:
                    continue
                options.append((units, scheme.saving_m3_per_day,
                                scheme.intervention_id))
                details[scheme.intervention_id] = (row, scheme)
                considered += 1
            if options:
                groups.append(options)
                order.append(row)

        chosen = choose_programme(groups, budget_units) if groups else []
        rows: list[ProgrammeRow] = []
        cost = 0.0
        saving = 0.0
        moved = 0
        for identifier in chosen:
            row, scheme = details[identifier]
            cost += scheme.capital_cost_gbp
            saving += scheme.saving_m3_per_day
            before = row.mean_real_losses_bottom_up_m3_per_day
            after = max(0.0, before - scheme.saving_m3_per_day)
            unavoidable = row.unavoidable_annual_real_losses_litres_per_day
            if unavoidable > 0 and before * 1000.0 / unavoidable >= 2.0 \
                    and after * 1000.0 / unavoidable < 2.0:
                moved += 1
            rows.append(ProgrammeRow(
                intervention_id=identifier, dma_id=row.dma_id,
                dma_name=row.name, intervention_type=scheme.intervention_type,
                capital_cost_gbp=scheme.capital_cost_gbp,
                budget_units=max(1, math.ceil(scheme.capital_cost_gbp / unit)),
                saving_m3_per_day=scheme.saving_m3_per_day,
                saving_ml_per_year=scheme.saving_ml_per_year,
                cost_per_ml_saved_gbp=scheme.cost_per_ml_saved_gbp or 0.0,
                infrastructure_leakage_index=row.infrastructure_leakage_index,
                ili_band=row.ili_band,
                leakage_before_m3_per_day=round(before, 4),
                leakage_after_m3_per_day=round(after, 4)))

        # The obvious alternative, for comparison: take the cheapest water first
        # until the money runs out, one scheme to a zone.
        greedy_cost = 0.0
        greedy_saving = 0.0
        used_zones: set[str] = set()
        flat = sorted(((s.capital_cost_gbp / s.saving_m3_per_day, s, r)
                       for r in candidates for s in r.schemes
                       if s.feasible and s.saving_m3_per_day > 0
                       and not (req.intervention_type
                                and s.intervention_type
                                not in req.intervention_type)),
                      key=lambda entry: (entry[0], entry[1].intervention_id))
        for _, scheme, row in flat:
            if row.dma_id in used_zones:
                continue
            if greedy_cost + scheme.capital_cost_gbp > budget_units * unit:
                continue
            used_zones.add(row.dma_id)
            greedy_cost += scheme.capital_cost_gbp
            greedy_saving += scheme.saving_m3_per_day

        before_total = sum(r.mean_real_losses_bottom_up_m3_per_day
                           for r in candidates)
        warnings: list[str] = []
        if not chosen:
            warnings.append("No scheme fits the budget, so the programme is "
                            "empty.")
        if excluded:
            warnings.append(f"{excluded} zones were left out because more than "
                            "half their readings cannot be believed; measure them "
                            "properly before spending on them.")
        if saving < greedy_saving - 1e-9:
            warnings.append("The exact search returned less water than taking the "
                            "cheapest first, which cannot happen and means the "
                            "search is wrong.")
        if budget_units * unit < req.budget_gbp - 1e-9:
            warnings.append(f"Costs are rounded up to the nearest "
                            f"{unit:,.0f} pounds, so at most "
                            f"{budget_units * unit:,.0f} of the budget can be "
                            "committed.")

        response = ProgrammeResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", programme_id=req.programme_id,
            programme_name=req.programme_name, requested_by=req.requested_by,
            decided_at=utcnow(), budget_gbp=req.budget_gbp, budget_unit_gbp=unit,
            budget_units=budget_units, zones_considered=len(candidates),
            zones_excluded_as_unreliable=excluded, schemes_considered=considered,
            schemes_selected=len(chosen), capital_cost_gbp=round(cost, 2),
            budget_unspent_gbp=round(req.budget_gbp - cost, 2),
            saving_m3_per_day=round(saving, 3),
            saving_ml_per_year=round(saving * 365.0 / 1000.0, 4),
            cost_per_ml_saved_gbp=(round(cost / (saving * 365.0 / 1000.0), 2)
                                   if saving > 0 else None),
            leakage_before_m3_per_day=round(before_total, 2),
            leakage_after_m3_per_day=round(before_total - saving, 2),
            leakage_reduction_pct=round(saving / before_total * 100.0, 3)
            if before_total > 0 else 0.0,
            zones_moved_into_band_a=moved,
            greedy_saving_m3_per_day=round(greedy_saving, 3),
            exact_search=True, rows=rows, warnings=warnings)

        if req.mode == "COMMIT":
            engine.committed[req.programme_id] = {
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by,
                "budget_gbp": req.budget_gbp,
                "schemes": len(chosen),
                "saving_m3_per_day": response.saving_m3_per_day,
            }

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    return response
