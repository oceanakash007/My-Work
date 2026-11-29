"""
app.py -- P&C Insurance Claims Triage
=====================================

FastAPI + Pydantic v2 first-notice-of-loss (FNOL) triage engine for personal
auto and HO-3 homeowners claims.

* **Coverage verification.** The policy must exist, match the line of
  business and be in force on the loss date (inception <= loss < expiry, and
  not cancelled on or before the loss). The peril must not be excluded (flood
  and earth movement on HO-3) and each exposure must map to a purchased
  coverage (collision, comprehensive, UM/UMPD, MedPay, BI/PD; Coverage A to F).
  Result: COVERED, PARTIAL, NOT_COVERED or POLICY_NOT_FOUND.
* **Severity and reserves.** Each exposure's initial estimate is developed
  with a per-loss-type factor; a vehicle estimate at or above 75 % of actual
  cash value (ACV) is a total loss paid at ACV; injuries use a per-person
  severity table. Payable = min(limit, max(0, loss x coinsurance factor -
  deductible)), where the dwelling coinsurance factor is
  min(1, Coverage A / (80 % x replacement cost)). One deductible applies per
  occurrence (a percentage of Coverage A for wind/hail where the policy has
  one). Reserve = indemnity (net payable) + expense (ALAE).
* **Fraud red flags.** Explainable, weighted indicators: loss soon after
  inception, late reporting, frequent prior claims, loss near a policy limit,
  theft without a police report, inconsistent dates, the same phone or
  address on claims under other policies, a CAT code that does not match the
  event's states or dates, and no photos on a large estimate. A score at or
  above the threshold means SIU referral.
* **Subrogation.** First-party payments where an identified third party is at
  least 50 % at fault: recovery = (net paid + deductible) x fault share, with
  the insured's deductible share reimbursed first.
* **Routing.** DENY_NO_COVERAGE (always human-reviewed), SIU_REFERRAL,
  FAST_TRACK_PAY (straight-through: covered, no red flags, low severity, no
  injuries or liability) or ASSIGN_ADJUSTER, with adjuster selection by
  skill, licensed state, capacity and settlement authority.

Endpoints
---------
GET  /api/v1/claims/queue        Triage queue with filters, sorting, paging and route/reserve/SIU summary.
POST /api/v1/claims/adjudicate   Route a claim (PREVIEW, or COMMIT to update status and caseload).
GET  /health                     Liveness and readiness.
"""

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
DEV_API_KEY = "dev-claims-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``CLAIMS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="CLAIMS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set CLAIMS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "P&C Insurance Claims Triage"
    dataset_path: Path = BASE_DIR / "pc_claims.json"
    siu_referral_score: int = Field(default=40, ge=1, le=100)
    fast_track_max_severity: Decimal = Field(default=Decimal("5000.00"), gt=0)
    early_loss_days: int = Field(default=30, ge=1, le=180)
    late_report_days: int = Field(default=30, ge=1, le=365)
    very_late_report_days: int = Field(default=90, ge=2, le=730)
    prior_claims_threshold: int = Field(default=3, ge=1, le=20)
    near_limit_fraction: float = Field(default=0.90, gt=0.5, le=1.0)
    shared_contact_window_days: int = Field(default=365, ge=30, le=1825)
    no_photo_estimate: Decimal = Field(default=Decimal("5000.00"), gt=0)
    cat_window_slack_days: int = Field(default=3, ge=0, le=30)
    total_loss_threshold: float = Field(default=0.75, gt=0.3, le=1.0)
    alae_pct: float = Field(default=0.10, ge=0, le=1)
    min_expense_reserve: Decimal = Field(default=Decimal("250.00"), ge=0)
    siu_expense_reserve: Decimal = Field(default=Decimal("2500.00"), ge=0)
    subrogation_min_fault_pct: int = Field(default=50, ge=1, le=100)
    injury_minor: Decimal = Field(default=Decimal("6000.00"), gt=0)
    injury_moderate: Decimal = Field(default=Decimal("25000.00"), gt=0)
    injury_severe: Decimal = Field(default=Decimal("100000.00"), gt=0)
    default_acknowledge_days: int = Field(default=15, ge=1, le=90)
    default_decision_days: int = Field(default=40, ge=1, le=365)


settings = Settings()
logger = configure_logging("claims")

ZERO = Decimal("0")
Route = Literal["FAST_TRACK_PAY", "ASSIGN_ADJUSTER", "SIU_REFERRAL", "DENY_NO_COVERAGE"]
ROUTES = ("FAST_TRACK_PAY", "ASSIGN_ADJUSTER", "SIU_REFERRAL", "DENY_NO_COVERAGE")
Status = Literal["NEW", "FAST_TRACK_PAID", "ASSIGNED", "SIU_REFERRED", "DENIAL_PENDING_REVIEW"]
STATUS_FOR_ROUTE = {"FAST_TRACK_PAY": "FAST_TRACK_PAID", "ASSIGN_ADJUSTER": "ASSIGNED",
                    "SIU_REFERRAL": "SIU_REFERRED", "DENY_NO_COVERAGE": "DENIAL_PENDING_REVIEW"}
ROUTE_FOR_STATUS = {v: k for k, v in STATUS_FOR_ROUTE.items()}
Band = Literal["LOW", "MODERATE", "HIGH", "SEVERE"]
BAND_RANK = {"LOW": 0, "MODERATE": 1, "HIGH": 2, "SEVERE": 3}
AUTO_LOSS = {"COLLISION", "COMP_THEFT", "COMP_GLASS", "COMP_WEATHER", "COMP_ANIMAL", "LIABILITY", "UNINSURED_MOTORIST"}
HOME_LOSS = {"FIRE", "WIND_HAIL", "WATER_DAMAGE", "THEFT", "LIABILITY", "FLOOD"}
# Mean development of an initial estimate to ultimate (supplements, hidden damage). Illustrative, calibrate on
# closed-claim history.
DEV_FACTOR = {"COLLISION": Decimal("1.15"), "COMP_THEFT": Decimal("1.00"), "COMP_GLASS": Decimal("1.00"),
              "COMP_WEATHER": Decimal("1.10"), "COMP_ANIMAL": Decimal("1.12"), "LIABILITY": Decimal("1.20"),
              "UNINSURED_MOTORIST": Decimal("1.15"), "FIRE": Decimal("1.25"), "WIND_HAIL": Decimal("1.15"),
              "WATER_DAMAGE": Decimal("1.20"), "THEFT": Decimal("1.05"), "FLOOD": Decimal("1.20")}
HOME_COMPONENT_COVERAGE = {"DWELLING": "COV_A", "OTHER_STRUCTURES": "COV_B", "CONTENTS": "COV_C", "ALE": "COV_D",
                           "THIRD_PARTY_PROPERTY": "COV_E"}
PROPERTY_COMPONENTS = ("VEHICLE", "DWELLING", "OTHER_STRUCTURES", "CONTENTS")
PER_PERSON_COVERAGES = {"BI", "UM", "MEDPAY", "COV_F"}
CAT_PERILS = {"COMP_WEATHER": {"HAIL", "HURRICANE", "SEVERE_CONVECTIVE"},
              "WIND_HAIL": {"HAIL", "HURRICANE", "SEVERE_CONVECTIVE"}, "FIRE": {"WILDFIRE"},
              "WATER_DAMAGE": {"WINTER_FREEZE", "HURRICANE"}, "FLOOD": {"HURRICANE"}}
# Red-flag weights. Modelled on the NAIC / Coalition Against Insurance Fraud indicator lists; a carrier
# recalibrates these against its own SIU disposition history. Two flags are referral-grade on their own:
# a loss date later than the FNOL report date is physically impossible, and a contact detail shared across
# three or more policies is the signature of a staged-accident ring.
INDICATOR_POINTS = {"LOSS_SOON_AFTER_INCEPTION": 25, "LATE_REPORTING": 20, "VERY_LATE_REPORTING": 25,
                    "FREQUENT_PRIOR_CLAIMS": 20, "LOSS_NEAR_LIMIT": 20, "THEFT_NO_POLICE_REPORT": 30,
                    "LOSS_AFTER_REPORT_DATE": 40, "POLICE_REPORT_PREDATES_LOSS": 35, "SHARED_CONTACT": 25,
                    "SHARED_CONTACT_RING": 40, "CAT_EVENT_MISMATCH": 30, "NO_PHOTOS_HIGH_ESTIMATE": 10}


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class Coverage(StrictModel):
    code: Literal["BI", "PD", "COLL", "COMP", "UM", "UMPD", "MEDPAY", "COV_A", "COV_B", "COV_C", "COV_D", "COV_E",
                  "COV_F"]
    limit: Decimal | None = Field(default=None, gt=0, description="Per person / per occurrence; null means ACV")
    per_accident_limit: Decimal | None = Field(default=None, gt=0)
    deductible: Decimal = Field(default=ZERO, ge=0)


class PolicyVehicle(StrictModel):
    model_year: int = Field(ge=1950, le=2030)
    body_type: Literal["COMPACT", "SEDAN", "SUV", "PICKUP", "MINIVAN"]
    vin_last6: str = Field(pattern=r"^[0-9A-Z]{6}$")


class PolicyDwelling(StrictModel):
    year_built: int = Field(ge=1800, le=2030)
    construction: Literal["FRAME", "MASONRY"]
    roof_age_years: int = Field(ge=0, le=100)


class Policy(StrictModel):
    policy_number: str = Field(pattern=r"^(PA|HO)-[A-Z]{2}-\d{6}$")
    line: Literal["AUTO", "HOME"]
    form: Literal["PERSONAL_AUTO", "HO-3"]
    insured_name: str
    phone: str
    address: str
    state: str = Field(pattern=r"^[A-Z]{2}$")
    inception_date: date
    expiry_date: date
    cancellation_date: date | None = None
    cancellation_reason: str | None = None
    status: Literal["IN_FORCE", "EXPIRED", "CANCELLED"]
    annual_premium: Decimal = Field(gt=0)
    coverages: list[Coverage] = Field(min_length=1)
    wind_hail_deductible_pct: Decimal | None = Field(default=None, gt=0, le=10)
    dwelling_replacement_cost: Decimal | None = Field(default=None, gt=0)
    coinsurance_pct: int | None = Field(default=None, ge=50, le=100)
    exclusions: list[str] = Field(default_factory=list)
    prior_claims_36m: int = Field(ge=0, le=50)
    prior_paid_36m: Decimal = Field(ge=0)
    vehicle: PolicyVehicle | None = None
    dwelling: PolicyDwelling | None = None

    @model_validator(mode="after")
    def _consistency(self) -> "Policy":
        if self.expiry_date <= self.inception_date:
            raise ValueError("expiry_date must be after inception_date")
        if self.cancellation_date and not (self.inception_date <= self.cancellation_date <= self.expiry_date):
            raise ValueError("cancellation_date must fall within the policy period")
        codes = [c.code for c in self.coverages]
        if len(codes) != len(set(codes)):
            raise ValueError("duplicate coverage codes")
        home = {"COV_A", "COV_B", "COV_C", "COV_D", "COV_E", "COV_F"}
        if self.line == "HOME" and (not set(codes) <= home or "COV_A" not in codes):
            raise ValueError("HOME policies carry Coverage A to F only, including COV_A")
        if self.line == "AUTO" and set(codes) & home:
            raise ValueError("AUTO policies cannot carry homeowners coverages")
        return self

    def coverage(self, code: str) -> Coverage | None:
        return next((c for c in self.coverages if c.code == code), None)


class Adjuster(StrictModel):
    adjuster_id: str
    name: str
    skills: list[Literal["AUTO_PD", "AUTO_BI", "PROPERTY", "CAT", "SIU"]] = Field(min_length=1)
    licensed_states: list[str] = Field(min_length=1)
    max_caseload: int = Field(ge=1, le=1000)
    open_caseload: int = Field(ge=0)
    authority_limit: Decimal = Field(gt=0)

    @model_validator(mode="after")
    def _capacity(self) -> "Adjuster":
        if self.open_caseload > self.max_caseload:
            raise ValueError("open_caseload exceeds max_caseload")
        return self


class CatEvent(StrictModel):
    cat_code: str
    name: str
    peril: Literal["HAIL", "HURRICANE", "SEVERE_CONVECTIVE", "WILDFIRE", "WINTER_FREEZE"]
    states: list[str] = Field(min_length=1)
    start_date: date
    end_date: date


class FairClaimsRule(StrictModel):
    state: str = Field(pattern=r"^[A-Z]{2}$")
    acknowledge_days: int = Field(ge=1, le=90)
    decision_days: int = Field(ge=1, le=365)
    payment_days: int = Field(ge=1, le=365)
    reference: str


class PoliceReport(StrictModel):
    report_number: str = Field(min_length=3, max_length=40)
    report_date: date


class ClaimVehicle(StrictModel):
    model_year: int = Field(ge=1950, le=2030)
    body_type: str
    acv: Decimal = Field(gt=0)
    drivable: bool
    airbags_deployed: bool


class ClaimProperty(StrictModel):
    dwelling_type: Literal["SINGLE_FAMILY", "TOWNHOUSE"]
    roof_age_years: int = Field(ge=0, le=100)
    rooms_affected: int = Field(ge=0, le=50)
    habitable: bool


class Claim(StrictModel):
    claim_id: str = Field(pattern=r"^CLM-\d{2}-\d{6}$")
    policy_number: str
    line: Literal["AUTO", "HOME"]
    loss_date: date
    reported_at: datetime
    loss_type: Literal["COLLISION", "COMP_THEFT", "COMP_GLASS", "COMP_WEATHER", "COMP_ANIMAL", "LIABILITY",
                       "UNINSURED_MOTORIST", "FIRE", "WIND_HAIL", "WATER_DAMAGE", "THEFT", "FLOOD"]
    description_category: str = Field(min_length=2, max_length=40)
    loss_state: str = Field(pattern=r"^[A-Z]{2}$")
    loss_city: str
    police_report: PoliceReport | None = None
    injured_count: int = Field(ge=0, le=20)
    injury_severity: Literal["NONE", "MINOR", "MODERATE", "SEVERE"]
    estimate_amount: Decimal = Field(ge=0)
    estimate_breakdown: dict[Literal["VEHICLE", "THIRD_PARTY_PROPERTY", "DWELLING", "OTHER_STRUCTURES", "CONTENTS",
                                     "ALE"], Decimal]
    vehicle: ClaimVehicle | None = None
    property: ClaimProperty | None = None
    photos_count: int = Field(ge=0, le=500)
    third_party_involved: bool
    third_party_fault_pct: int | None = Field(default=None, ge=0, le=100)
    third_party_insurer: str | None = None
    cat_code: str | None = None
    contact_phone: str
    contact_address: str
    status: Status
    assigned_adjuster_id: str | None = None
    synthetic_fraud: bool | None = None
    synthetic_fraud_patterns: list[str] = Field(default_factory=list)
    synthetic_true_severity: Decimal | None = None
    synthetic_true_severity_band: str | None = None
    synthetic_coverage_issue: str | None = None

    @field_validator("reported_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "reported_at")  # type: ignore[return-value]

    @model_validator(mode="after")
    def _consistency(self) -> "Claim":
        if self.loss_type not in (AUTO_LOSS if self.line == "AUTO" else HOME_LOSS):
            raise ValueError(f"loss_type {self.loss_type} is not valid for line {self.line}")
        if (self.injured_count == 0) != (self.injury_severity == "NONE"):
            raise ValueError("injury_severity must be NONE exactly when injured_count is 0")
        if sum(self.estimate_breakdown.values(), ZERO) != self.estimate_amount:
            raise ValueError("estimate_breakdown must sum to estimate_amount")
        if any(v < 0 for v in self.estimate_breakdown.values()):
            raise ValueError("estimate components cannot be negative")
        if self.line == "AUTO" and self.vehicle is None:
            raise ValueError("AUTO claims require vehicle details")
        if self.line == "HOME" and self.property is None:
            raise ValueError("HOME claims require property details")
        if (self.status == "NEW") != (self.assigned_adjuster_id is None) and self.status != "FAST_TRACK_PAID":
            raise ValueError("NEW claims have no adjuster; routed claims (other than fast-track) have one")
        return self


class Exposure(BaseModel):
    """One exposure (coverage part) of the occurrence.

    ``developed_loss`` splits exactly, to the cent, into
    ``uncovered_loss + coinsurance_reduction + deductible_applied + limit_reduction + net_payable``.
    """

    component: str
    coverage: str | None
    covered: bool
    reason: str | None
    initial_estimate: Decimal
    developed_loss: Decimal
    uncovered_loss: Decimal
    coinsurance_factor: Decimal | None
    coinsurance_reduction: Decimal
    deductible_applied: Decimal
    limit: Decimal | None
    limit_reduction: Decimal
    net_payable: Decimal


class CoverageResult(BaseModel):
    status: Literal["COVERED", "PARTIAL", "NOT_COVERED", "POLICY_NOT_FOUND"]
    reasons: list[str]
    in_force_on_loss_date: bool | None
    days_since_inception: int | None
    occurrence_deductible: Decimal
    coinsurance_factor: Decimal | None


class Indicator(BaseModel):
    code: str
    points: int
    evidence: str


class FraudResult(BaseModel):
    score: int
    indicators: list[Indicator]
    siu_referral: bool


class Subrogation(BaseModel):
    potential: bool
    fault_pct: int | None
    target: str | None
    recovery_estimate: Decimal
    insured_deductible_share: Decimal
    reason: str


class FastTrack(BaseModel):
    eligible: bool
    blockers: list[str]


class Reserve(BaseModel):
    indemnity: Decimal
    expense: Decimal
    total: Decimal


class FairClaims(BaseModel):
    acknowledge_by: date
    decide_by: date
    acknowledgement_overdue: bool
    decision_overdue: bool
    reference: str


class AdjudicationRecord(BaseModel):
    route: Route
    adjuster_id: str | None
    payment_amount: Decimal
    reserve: Reserve
    overridden: bool
    note: str
    committed_at: datetime
    committed_by: str


class ClaimTriage(BaseModel):
    claim_id: str
    policy_number: str
    line: str
    loss_type: str
    description_category: str
    loss_state: str
    loss_date: date
    reported_at: datetime
    report_lag_days: int
    cat_code: str | None
    cat_event_matched: bool
    injured_count: int
    estimate_amount: Decimal
    coverage: CoverageResult
    exposures: list[Exposure]
    total_loss: bool
    severity_estimate: Decimal
    severity_band: Band
    gross_loss: Decimal
    uncovered_loss: Decimal
    coinsurance_reduction: Decimal
    deductible_applied: Decimal
    limit_reduction: Decimal
    net_payable: Decimal
    reserve: Reserve
    fraud: FraudResult
    subrogation: Subrogation
    fast_track: FastTrack
    recommended_route: Route | None
    route_rationale: list[str]
    required_skills: list[str]
    status: Status = "NEW"
    effective_route: Route | None = None
    assigned_adjuster_id: str | None = None
    recommended_adjuster_id: str | None = None
    assignment_blocker: str | None = None
    fair_claims: FairClaims | None = None
    adjudication: AdjudicationRecord | None = None


class QueuePage(BaseModel):
    data: list[ClaimTriage]
    pagination: PageMeta
    summary: dict[str, Any]


class AdjudicateRequest(StrictModel):
    idempotency_key: uuid.UUID
    claim_id: str = Field(pattern=r"^CLM-\d{2}-\d{6}$")
    mode: Literal["PREVIEW", "COMMIT"] = "PREVIEW"
    route: Route | None = Field(default=None, description="Override; omit to take the engine's recommendation")
    adjuster_id: str | None = Field(default=None, pattern=r"^ADJ-\d{3,6}$")
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def _route_fields(self) -> "AdjudicateRequest":
        if self.route == "FAST_TRACK_PAY" and self.adjuster_id:
            raise ValueError("FAST_TRACK_PAY is straight-through and takes no adjuster_id")
        if self.route is not None and self.route != "FAST_TRACK_PAY" and self.route != "ASSIGN_ADJUSTER" \
                and not self.note:
            raise ValueError("a note is required when the route is set explicitly to SIU_REFERRAL or DENY_NO_COVERAGE")
        return self


class AdjusterView(BaseModel):
    adjuster_id: str
    name: str
    skills: list[str]
    open_caseload: int
    max_caseload: int
    authority_limit: Decimal


class PaymentCalc(BaseModel):
    """gross_loss = uncovered_loss + coinsurance_reduction + deductible_applied + limit_reduction + net_payable."""

    gross_loss: Decimal
    uncovered_loss: Decimal
    coinsurance_reduction: Decimal
    deductible_applied: Decimal
    limit_reduction: Decimal
    net_payable: Decimal
    payment_now: Decimal
    exposures: list[Exposure]


class AdjudicationResult(BaseModel):
    claim_id: str
    policy_number: str
    route: Route
    recommended_route: Route | None
    overridden: bool
    status_after: Status
    adjuster: AdjusterView | None
    required_skills: list[str]
    authority_escalation_required: bool
    coverage_status: str
    fraud_score: int
    indicators: list[Indicator]
    payment: PaymentCalc
    reserve: Reserve
    subrogation: Subrogation
    fair_claims: FairClaims
    human_review_required: bool
    notes: list[str]


class AdjudicateResponse(BaseModel):
    idempotency_key: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    result: AdjudicationResult


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
def severity_band(amount: Decimal) -> Band:
    if amount < 5000:
        return "LOW"
    if amount < 25000:
        return "MODERATE"
    if amount < 100000:
        return "HIGH"
    return "SEVERE"


def norm_phone(value: str) -> str:
    return re.sub(r"\D", "", value)


def norm_address(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


class ClaimsEngine:
    def __init__(self, policies: list[Policy], adjusters: list[Adjuster], events: list[CatEvent],
                 rules: list[FairClaimsRule], claims: list[Claim]) -> None:
        self.policies = {p.policy_number: p for p in policies}
        self.adjusters = {a.adjuster_id: a for a in adjusters}
        self.events = {e.cat_code: e for e in events}
        self.rules = {r.state: r for r in rules}
        self.claims: dict[str, Claim] = {}
        self.lock = threading.RLock()
        self.by_phone: dict[str, list[Claim]] = defaultdict(list)
        self.by_address: dict[str, list[Claim]] = defaultdict(list)
        self.by_policy: dict[str, list[Claim]] = defaultdict(list)
        for c in claims:
            if c.claim_id in self.claims:
                raise ValueError(f"duplicate claim {c.claim_id}")
            if c.assigned_adjuster_id and c.assigned_adjuster_id not in self.adjusters:
                raise ValueError(f"{c.claim_id}: unknown adjuster {c.assigned_adjuster_id}")
            self.claims[c.claim_id] = c
            self.by_phone[norm_phone(c.contact_phone)].append(c)
            self.by_address[norm_address(c.contact_address)].append(c)
            self.by_policy[c.policy_number].append(c)
        self.triage: dict[str, ClaimTriage] = {cid: self.assess(c) for cid, c in self.claims.items()}
        self.records: dict[str, AdjudicationRecord] = {}
        for cid, c in self.claims.items():
            if c.status != "NEW":
                t = self.triage[cid]
                route = ROUTE_FOR_STATUS[c.status]
                reserve = self.reserve_for(t, route)
                self.records[cid] = AdjudicationRecord(
                    route=route, adjuster_id=c.assigned_adjuster_id,
                    payment_amount=t.net_payable if route == "FAST_TRACK_PAY" else ZERO, reserve=reserve,
                    overridden=route != t.recommended_route, note="Imported with the dataset.",
                    committed_at=min(c.reported_at + timedelta(days=1), utcnow()), committed_by="dataset-import")

    # ---- coverage and exposures ------------------------------------------ #
    def injury_amount(self, severity: str) -> Decimal:
        return {"MINOR": settings.injury_minor, "MODERATE": settings.injury_moderate,
                "SEVERE": settings.injury_severe}.get(severity, ZERO)

    def in_force(self, p: Policy, loss: date) -> tuple[bool, str | None]:
        if loss < p.inception_date:
            return False, f"NOT_YET_IN_FORCE: loss {loss} is before inception {p.inception_date}"
        if loss >= p.expiry_date:
            return False, f"NOT_IN_FORCE_EXPIRED: policy expired {p.expiry_date}, loss {loss}"
        if p.cancellation_date and loss >= p.cancellation_date:
            return False, (f"NOT_IN_FORCE_CANCELLED: cancelled {p.cancellation_date}"
                           f"{' (' + p.cancellation_reason + ')' if p.cancellation_reason else ''}, loss {loss}")
        return True, None

    def exposures(self, c: Claim, p: Policy | None) -> tuple[CoverageResult, list[Exposure], bool]:
        reasons: list[str] = []
        blocked = None
        in_force = None
        if p is None:
            blocked = "POLICY_NOT_FOUND"
            reasons.append(f"POLICY_NOT_FOUND: no policy {c.policy_number} on file")
        else:
            if p.line != c.line:
                blocked = "LINE_MISMATCH"
                reasons.append(f"LINE_MISMATCH: policy is {p.line}, claim is {c.line}")
            in_force, why = self.in_force(p, c.loss_date)
            if not in_force:
                blocked = blocked or "NOT_IN_FORCE"
                reasons.append(why)  # type: ignore[arg-type]
            if c.loss_type in p.exclusions:
                blocked = blocked or "PERIL_EXCLUDED"
                reasons.append(f"PERIL_EXCLUDED: {c.loss_type} is excluded on {p.form} (separate flood coverage "
                               "required)")
        dev = DEV_FACTOR[c.loss_type]
        parts: list[tuple[str, str | None, Decimal, Decimal]] = []  # component, coverage, initial, developed
        total_loss = False
        covs = {cv.code for cv in p.coverages} if p else set()
        for comp, amount in sorted(c.estimate_breakdown.items()):
            if amount <= 0:
                continue
            if c.line == "AUTO":
                if comp == "VEHICLE":
                    acv = c.vehicle.acv  # type: ignore[union-attr]
                    if amount >= acv * Decimal(str(settings.total_loss_threshold)):
                        total_loss, developed = True, acv
                    else:
                        developed = min(acv, amount * dev)
                    if c.loss_type == "COLLISION":
                        code = "COLL"
                    elif c.loss_type == "UNINSURED_MOTORIST":
                        code = "UMPD" if "UMPD" in covs else "COLL"
                    else:
                        code = "COMP"
                else:
                    code, developed = "PD", amount * dev
            else:
                code = HOME_COMPONENT_COVERAGE.get(comp)
                developed = amount if comp == "ALE" else amount * dev
            parts.append((comp, code, amount, developed))
        if c.injured_count:
            code = {"COLLISION": "MEDPAY", "LIABILITY": "BI" if c.line == "AUTO" else "COV_E",
                    "UNINSURED_MOTORIST": "UM"}.get(c.loss_type, "COV_E" if c.line == "HOME" else "MEDPAY")
            parts.append(("BODILY_INJURY", code, ZERO, self.injury_amount(c.injury_severity) * c.injured_count))
        # Occurrence deductible and coinsurance.
        coins: Decimal | None = None
        occ_ded = ZERO
        if p is not None and blocked is None:
            prop_covs = [p.coverage(code) for comp, code, _, _ in parts if comp in PROPERTY_COMPONENTS and code]
            prop_covs = [x for x in prop_covs if x is not None]
            if c.line == "HOME" and c.loss_type == "WIND_HAIL" and p.wind_hail_deductible_pct and p.coverage("COV_A"):
                occ_ded = money(p.coverage("COV_A").limit * p.wind_hail_deductible_pct / 100)  # type: ignore[union-attr,operator]
                reasons.append(f"WIND_HAIL_DEDUCTIBLE: {p.wind_hail_deductible_pct} % of Coverage A = {occ_ded}")
            elif prop_covs:
                occ_ded = max(x.deductible for x in prop_covs)
            cov_a = p.coverage("COV_A")
            if p.coinsurance_pct and p.dwelling_replacement_cost and cov_a and cov_a.limit:
                required = p.dwelling_replacement_cost * Decimal(p.coinsurance_pct) / 100
                coins = min(Decimal("1"), (cov_a.limit / required)).quantize(Decimal("0.0001"))
        # The occurrence deductible is a single pot, consumed once across the property exposures.
        remaining = money(occ_ded)
        out: list[Exposure] = []
        for comp, code, initial, developed in parts:
            cv = p.coverage(code) if (p is not None and code) else None
            reason = None
            if blocked:
                reason = blocked
            elif cv is None:
                reason = f"COVERAGE_NOT_PURCHASED: {code}"
            covered = reason is None
            factor = coins if (comp == "DWELLING" and covered and coins is not None and coins < 1) else None
            limit: Decimal | None = None
            gross = money(developed)
            uncovered = ZERO if covered else gross
            coins_cut = ZERO
            ded = ZERO
            limit_red = ZERO
            payable = ZERO
            if covered and cv is not None:
                # Every term below is already cent-quantised, so the split of gross is exact.
                base = money(gross * factor) if factor is not None else gross
                coins_cut = gross - base
                if comp in PROPERTY_COMPONENTS and remaining > 0:
                    ded = min(remaining, base)
                    remaining -= ded
                after = base - ded
                if comp == "BODILY_INJURY" and cv.code in PER_PERSON_COVERAGES and cv.limit is not None:
                    cap_each = min(self.injury_amount(c.injury_severity), cv.limit)
                    capped = cap_each * c.injured_count
                    if cv.per_accident_limit is not None:
                        capped = min(capped, cv.per_accident_limit)
                    limit = money(cv.per_accident_limit or cv.limit * c.injured_count)
                    payable = min(money(capped), after)
                elif cv.limit is not None:
                    limit = money(cv.limit)
                    payable = min(after, limit)
                else:
                    payable = after
                limit_red = after - payable
            out.append(Exposure(component=comp, coverage=code, covered=covered, reason=reason,
                                initial_estimate=money(initial), developed_loss=gross, uncovered_loss=uncovered,
                                coinsurance_factor=factor, coinsurance_reduction=coins_cut,
                                deductible_applied=ded, limit=limit, limit_reduction=limit_red,
                                net_payable=payable))
        if coins is not None and coins < 1 and any(e.component == "DWELLING" and e.covered for e in out):
            reasons.append(f"COINSURANCE_PENALTY: Coverage A is {coins:.2%} of the {p.coinsurance_pct} % "  # type: ignore[union-attr]
                           "insurance-to-value requirement")
        if blocked:
            status = "POLICY_NOT_FOUND" if blocked == "POLICY_NOT_FOUND" else "NOT_COVERED"
        elif not out:
            status = "COVERED"
        elif not any(e.covered for e in out):
            status = "NOT_COVERED"
            reasons.extend(e.reason for e in out if e.reason)  # type: ignore[misc]
        elif all(e.covered for e in out):
            status = "COVERED"
        else:
            status = "PARTIAL"
            reasons.extend(f"{e.component}: {e.reason}" for e in out if not e.covered)
        days = (c.loss_date - p.inception_date).days if p else None
        return (CoverageResult(status=status, reasons=reasons, in_force_on_loss_date=in_force,
                               days_since_inception=days, occurrence_deductible=occ_ded,
                               coinsurance_factor=coins), out, total_loss)

    # ---- fraud ------------------------------------------------------------ #
    def cat_check(self, c: Claim) -> tuple[bool, str | None]:
        if not c.cat_code:
            return False, None
        e = self.events.get(c.cat_code)
        if e is None:
            return False, f"CAT code {c.cat_code} is not a declared event"
        slack = timedelta(days=settings.cat_window_slack_days)
        problems = []
        if c.loss_state not in e.states:
            problems.append(f"{e.cat_code} ({e.name}) covers {', '.join(e.states)}, not {c.loss_state}")
        if not (e.start_date - slack <= c.loss_date <= e.end_date + slack):
            problems.append(f"loss {c.loss_date} is outside the event window {e.start_date} to {e.end_date}")
        if e.peril not in CAT_PERILS.get(c.loss_type, set()):
            problems.append(f"{c.loss_type} is not a {e.peril} loss")
        return (not problems), ("; ".join(problems) or None)

    def fraud(self, c: Claim, p: Policy | None, lag: int, exposures: list[Exposure]) -> FraudResult:
        ind: list[Indicator] = []

        def add(code: str, evidence: str) -> None:
            ind.append(Indicator(code=code, points=INDICATOR_POINTS[code], evidence=evidence))

        if p is not None:
            days = (c.loss_date - p.inception_date).days
            if 0 <= days <= settings.early_loss_days:
                add("LOSS_SOON_AFTER_INCEPTION", f"Loss {days} days after inception ({p.inception_date}).")
            window_start = c.loss_date - timedelta(days=365)
            earlier = [o for o in self.by_policy[c.policy_number]
                       if o.claim_id != c.claim_id and window_start <= o.loss_date < c.loss_date]
            prior = p.prior_claims_36m + len(earlier)
            if prior >= settings.prior_claims_threshold:
                add("FREQUENT_PRIOR_CLAIMS", f"{p.prior_claims_36m} prior claims in 36 months plus {len(earlier)} "
                    f"earlier claim(s) on this policy in the last year.")
            for e in exposures:
                if e.component != "BODILY_INJURY" and e.limit is not None and e.covered and \
                        e.initial_estimate >= e.limit * Decimal(str(settings.near_limit_fraction)):
                    add("LOSS_NEAR_LIMIT", f"{e.component} estimate {e.initial_estimate} is "
                        f"{e.initial_estimate / e.limit:.0%} of the {e.coverage} limit {e.limit}.")
                    break
        if lag > settings.very_late_report_days:
            add("VERY_LATE_REPORTING", f"Reported {lag} days after the loss.")
        elif lag > settings.late_report_days:
            add("LATE_REPORTING", f"Reported {lag} days after the loss.")
        if c.loss_type in ("COMP_THEFT", "THEFT") and c.police_report is None:
            add("THEFT_NO_POLICE_REPORT", "Theft claimed with no police report number.")
        reported_day = c.reported_at.date()
        if c.loss_date > reported_day:
            add("LOSS_AFTER_REPORT_DATE", f"Loss date {c.loss_date} is after the claim was reported "
                f"({reported_day}): the loss cannot have happened yet.")
        elif c.police_report and c.police_report.report_date < c.loss_date:
            add("POLICE_REPORT_PREDATES_LOSS", f"Police report {c.police_report.report_number} is dated "
                f"{c.police_report.report_date}, before the loss date {c.loss_date}.")
        window = timedelta(days=settings.shared_contact_window_days)
        others: dict[str, list[str]] = defaultdict(list)
        for kind, bucket in (("phone", self.by_phone[norm_phone(c.contact_phone)]),
                             ("address", self.by_address[norm_address(c.contact_address)])):
            for o in bucket:
                if o.policy_number != c.policy_number and abs(o.loss_date - c.loss_date) <= window:
                    others[o.policy_number].append(f"{o.claim_id} ({kind})")
        if others:
            sample = sorted(x for v in others.values() for x in v)[:6]
            code = "SHARED_CONTACT_RING" if len(others) >= 2 else "SHARED_CONTACT"
            add(code, f"Contact details shared with claims under {len(others)} other polic"
                f"{'ies' if len(others) > 1 else 'y'}: {', '.join(sample)}.")
        if c.cat_code:
            ok, why = self.cat_check(c)
            if not ok:
                add("CAT_EVENT_MISMATCH", why or "CAT code does not match the loss.")
        if c.photos_count == 0 and c.estimate_amount >= settings.no_photo_estimate:
            add("NO_PHOTOS_HIGH_ESTIMATE", f"No photos for an estimate of {c.estimate_amount}.")
        score = min(100, sum(i.points for i in ind))
        return FraudResult(score=score, indicators=ind, siu_referral=score >= settings.siu_referral_score)

    # ---- assessment -------------------------------------------------------- #
    def subrogation(self, c: Claim, exposures: list[Exposure]) -> Subrogation:
        first_party = [e for e in exposures if e.covered and e.coverage in ("COLL", "COMP", "UMPD", "MEDPAY", "UM",
                                                                             "COV_A", "COV_B", "COV_C", "COV_D")]
        none = Subrogation(potential=False, fault_pct=c.third_party_fault_pct, target=c.third_party_insurer,
                           recovery_estimate=ZERO, insured_deductible_share=ZERO, reason="")
        if not c.third_party_involved:
            return none.model_copy(update={"reason": "No third party involved."})
        if c.loss_type == "LIABILITY":
            return none.model_copy(update={"reason": "Insured is the party at fault (liability claim)."})
        fault = c.third_party_fault_pct or 0
        if fault < settings.subrogation_min_fault_pct:
            return none.model_copy(update={"reason": f"Third-party fault {fault} % is below "
                                                     f"{settings.subrogation_min_fault_pct} %."})
        if not c.third_party_insurer:
            return none.model_copy(update={"reason": "At-fault party not identified or uninsured; pursue only if "
                                                     "assets are located."})
        paid = sum((e.net_payable for e in first_party), ZERO)
        ded = sum((e.deductible_applied for e in first_party), ZERO)
        share = Decimal(fault) / 100
        return Subrogation(potential=paid + ded > 0, fault_pct=fault, target=c.third_party_insurer,
                           recovery_estimate=money((paid + ded) * share), insured_deductible_share=money(ded * share),
                           reason=f"Third party {fault} % at fault; demand against {c.third_party_insurer}. Any "
                                  "recovery reimburses the insured's deductible share first.")

    def reserve_for(self, t: ClaimTriage, route: Route | None) -> Reserve:
        if route is None:
            return Reserve(indemnity=ZERO, expense=ZERO, total=ZERO)
        if route == "DENY_NO_COVERAGE":
            indemnity, expense = ZERO, settings.min_expense_reserve
        elif route == "FAST_TRACK_PAY":
            indemnity, expense = t.net_payable, ZERO
        else:
            indemnity = t.net_payable
            expense = max(settings.min_expense_reserve, indemnity * Decimal(str(settings.alae_pct)))
            if route == "SIU_REFERRAL":
                expense += settings.siu_expense_reserve
        return Reserve(indemnity=money(indemnity), expense=money(expense), total=money(indemnity + expense))

    def skills_for(self, c: Claim, route: Route, cat_ok: bool) -> list[str]:
        if route == "FAST_TRACK_PAY":
            return []
        if route == "SIU_REFERRAL":
            return ["SIU"]
        line = "PROPERTY" if c.line == "HOME" else ("AUTO_BI" if c.injured_count else "AUTO_PD")
        if route == "ASSIGN_ADJUSTER" and cat_ok:
            return [line, "CAT"]
        return [line]

    def assess(self, c: Claim) -> ClaimTriage:
        p = self.policies.get(c.policy_number)
        cov_res, exps, total_loss = self.exposures(c, p)
        lag = (c.reported_at.date() - c.loss_date).days
        fraud = self.fraud(c, p, lag, exps)
        cat_ok = self.cat_check(c)[0]
        gross = sum((e.developed_loss for e in exps), ZERO)
        coins_red = sum((e.coinsurance_reduction for e in exps), ZERO)
        blockers = []
        if cov_res.status != "COVERED":
            blockers.append(f"COVERAGE_{cov_res.status}")
        if fraud.indicators:
            blockers.append("FRAUD_INDICATORS")
        if gross > settings.fast_track_max_severity:
            blockers.append("SEVERITY_ABOVE_FAST_TRACK_LIMIT")
        if c.injured_count:
            blockers.append("INJURIES")
        if c.loss_type in ("LIABILITY", "UNINSURED_MOTORIST"):
            blockers.append("THIRD_PARTY_LIABILITY")
        if c.photos_count == 0:
            blockers.append("NO_PHOTOS")
        if total_loss:
            blockers.append("TOTAL_LOSS_SALVAGE_AND_TITLE")
        rationale: list[str] = []
        route: Route | None
        if cov_res.status == "POLICY_NOT_FOUND":
            route = None
            rationale.append("Policy not found: match the FNOL to a policy (or confirm no coverage) before routing.")
        elif cov_res.status == "NOT_COVERED":
            route = "DENY_NO_COVERAGE"
            rationale.append("No coverage verified: " + "; ".join(cov_res.reasons[:3]) +
                             ". A licensed adjuster must review before any denial is issued.")
        elif fraud.siu_referral:
            route = "SIU_REFERRAL"
            rationale.append(f"Fraud score {fraud.score} is at or above the SIU threshold {settings.siu_referral_score}: "
                             + ", ".join(i.code for i in fraud.indicators) + ".")
        elif not blockers:
            route = "FAST_TRACK_PAY"
            rationale.append("Covered, low severity, no red flags, injuries or liability: straight-through payment.")
        else:
            route = "ASSIGN_ADJUSTER"
            rationale.append("Adjuster handling required: " + ", ".join(blockers) + ".")
        t = ClaimTriage(
            claim_id=c.claim_id, policy_number=c.policy_number, line=c.line, loss_type=c.loss_type,
            description_category=c.description_category, loss_state=c.loss_state, loss_date=c.loss_date,
            reported_at=c.reported_at, report_lag_days=lag, cat_code=c.cat_code, cat_event_matched=cat_ok,
            injured_count=c.injured_count, estimate_amount=c.estimate_amount, coverage=cov_res, exposures=exps,
            total_loss=total_loss, severity_estimate=money(gross), severity_band=severity_band(gross),
            gross_loss=money(gross), uncovered_loss=money(sum((e.uncovered_loss for e in exps), ZERO)),
            coinsurance_reduction=money(coins_red),
            deductible_applied=money(sum((e.deductible_applied for e in exps), ZERO)),
            limit_reduction=money(sum((e.limit_reduction for e in exps), ZERO)),
            net_payable=money(sum((e.net_payable for e in exps), ZERO)),
            reserve=Reserve(indemnity=ZERO, expense=ZERO, total=ZERO), fraud=fraud,
            subrogation=self.subrogation(c, exps), fast_track=FastTrack(eligible=not blockers, blockers=blockers),
            recommended_route=route, route_rationale=rationale,
            required_skills=self.skills_for(c, route, cat_ok) if route else [])
        t.reserve = self.reserve_for(t, route)
        return t

    # ---- adjusters, fair claims, views --------------------------------------- #
    def select_adjuster(self, skills: list[str], st: str, reserve: Decimal) -> tuple[Adjuster | None, bool, str | None]:
        cands = [a for a in self.adjusters.values() if set(skills) <= set(a.skills) and st in a.licensed_states]
        if not cands:
            return None, False, f"No adjuster with {'+'.join(skills)} is licensed in {st}."
        avail = [a for a in cands if a.open_caseload < a.max_caseload]
        if not avail:
            return None, False, f"All {len(cands)} adjusters with {'+'.join(skills)} licensed in {st} are at capacity."
        best = min(avail, key=lambda a: (a.authority_limit < reserve, a.open_caseload / a.max_caseload,
                                         a.open_caseload, a.adjuster_id))
        return best, best.authority_limit < reserve, None

    def fair_claims(self, t: ClaimTriage, status: str, today: date) -> FairClaims:
        rule = self.rules.get(t.loss_state)
        ack = rule.acknowledge_days if rule else settings.default_acknowledge_days
        decide = rule.decision_days if rule else settings.default_decision_days
        reported = t.reported_at.date()
        ack_by, decide_by = reported + timedelta(days=ack), reported + timedelta(days=decide)
        return FairClaims(acknowledge_by=ack_by, decide_by=decide_by,
                          acknowledgement_overdue=status == "NEW" and today > ack_by,
                          decision_overdue=status in ("NEW", "ASSIGNED", "SIU_REFERRED", "DENIAL_PENDING_REVIEW")
                          and today > decide_by,
                          reference=rule.reference if rule else "Service default (configure per state)")

    def view(self, cid: str, today: date, with_adjuster: bool) -> ClaimTriage:
        t = self.triage[cid]
        c = self.claims[cid]
        rec = self.records.get(cid)
        update: dict[str, Any] = {"status": c.status, "assigned_adjuster_id": c.assigned_adjuster_id,
                                  "adjudication": rec, "effective_route": rec.route if rec else t.recommended_route,
                                  "fair_claims": self.fair_claims(t, c.status, today)}
        if with_adjuster and c.status == "NEW" and t.recommended_route and t.required_skills:
            a, _, blocker = self.select_adjuster(t.required_skills, t.loss_state, t.reserve.total)
            update["recommended_adjuster_id"] = a.adjuster_id if a else None
            update["assignment_blocker"] = blocker
        return t.model_copy(update=update)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: ClaimsEngine
    idempotency: IdempotencyCache
    started_at: datetime
    metadata: dict[str, Any]


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    engine = ClaimsEngine(parse_rows(Policy, raw, "policies"), parse_rows(Adjuster, raw, "adjusters"),
                          parse_rows(CatEvent, raw, "cat_events"), parse_rows(FairClaimsRule, raw, "fair_claims_rules"),
                          parse_rows(Claim, raw, "claims"))
    state.engine = engine
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    state.metadata = raw.get("metadata", {})
    siu = sum(1 for t in engine.triage.values() if t.fraud.siu_referral)
    logger.info("Triaged %d claims at boot (%d SIU-level fraud scores, %d policies, %d adjusters)",
                len(engine.triage), siu, len(engine.policies), len(engine.adjusters))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    e = state.engine
    anchor = state.metadata.get("anchor_utc")
    age_hours: float | None = None
    if isinstance(anchor, str):
        try:
            age_hours = round((utcnow() - require_aware(datetime.fromisoformat(anchor.replace("Z", "+00:00")),
                                                        "anchor_utc")).total_seconds() / 3600, 2)  # type: ignore[operator]
        except ValueError:
            age_hours = None
    return {"status": "ok", "version": settings.app_version, "claims": len(e.claims), "policies": len(e.policies),
            "adjusters": len(e.adjusters), "open_claims": sum(1 for c in e.claims.values() if c.status == "NEW"),
            "dataset_anchor_utc": anchor, "data_age_hours": age_hours,
            "schema_version": state.metadata.get("schema_version"),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/claims/queue", response_model=QueuePage, tags=["claims"])
def claims_queue(
    _: Annotated[str, Depends(require_api_key)],
    status: Annotated[list[Status] | None, Query(description="Current status (repeatable)")] = None,
    line: Annotated[Literal["AUTO", "HOME"] | None, Query()] = None,
    state_code: Annotated[str | None, Query(alias="state", pattern=r"^[A-Za-z]{2}$")] = None,
    route: Annotated[list[Route] | None, Query(description="Committed route, else the recommendation")] = None,
    min_fraud_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    max_fraud_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    severity_band_in: Annotated[list[Band] | None, Query(alias="severity_band")] = None,
    cat_code: Annotated[str | None, Query(max_length=20)] = None,
    coverage_status: Annotated[Literal["COVERED", "PARTIAL", "NOT_COVERED", "POLICY_NOT_FOUND"] | None, Query()] = None,
    indicator: Annotated[str | None, Query(max_length=40, description="Fraud indicator code")] = None,
    subrogation_only: Annotated[bool, Query()] = False,
    fast_track_eligible: Annotated[bool | None, Query()] = None,
    adjuster_id: Annotated[str | None, Query(max_length=12)] = None,
    reported_from: Annotated[date | None, Query()] = None,
    reported_to: Annotated[date | None, Query()] = None,
    include_exposures: Annotated[bool, Query()] = True,
    sort_by: Annotated[Literal["fraud_score", "reserve", "severity", "reported_at", "decision_due"], Query()] = "fraud_score",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> QueuePage:
    if reported_from and reported_to and reported_to < reported_from:
        raise api_error(422, "INVALID_RANGE", "reported_to must be on or after reported_from.")
    if min_fraud_score is not None and max_fraud_score is not None and max_fraud_score < min_fraud_score:
        raise api_error(422, "INVALID_RANGE", "max_fraud_score must be at least min_fraud_score.")
    e = state.engine
    today = utcnow().date()
    statuses, routes = set(status or []), set(route or [])
    bands = set(severity_band_in or [])
    with e.lock:
        views = [e.view(cid, today, with_adjuster=False) for cid in e.claims]
    rows: list[ClaimTriage] = []
    for v in views:
        if statuses and v.status not in statuses:
            continue
        if line and v.line != line:
            continue
        if state_code and v.loss_state != state_code.upper():
            continue
        if routes and v.effective_route not in routes:
            continue
        if min_fraud_score is not None and v.fraud.score < min_fraud_score:
            continue
        if max_fraud_score is not None and v.fraud.score > max_fraud_score:
            continue
        if bands and v.severity_band not in bands:
            continue
        if cat_code and (v.cat_code or "").upper() != cat_code.upper():
            continue
        if coverage_status and v.coverage.status != coverage_status:
            continue
        if indicator and not any(i.code == indicator.upper() for i in v.fraud.indicators):
            continue
        if subrogation_only and not v.subrogation.potential:
            continue
        if fast_track_eligible is not None and v.fast_track.eligible != fast_track_eligible:
            continue
        if adjuster_id and v.assigned_adjuster_id != adjuster_id:
            continue
        d = v.reported_at.date()
        if (reported_from and d < reported_from) or (reported_to and d > reported_to):
            continue
        rows.append(v)

    def outstanding(v: ClaimTriage) -> Reserve:
        if v.adjudication is not None:
            return Reserve(indemnity=ZERO, expense=ZERO, total=ZERO) if v.status == "FAST_TRACK_PAID" \
                else v.adjudication.reserve
        return v.reserve

    keys = {"fraud_score": lambda v: (-v.fraud.score, -v.severity_estimate),
            "reserve": lambda v: (-outstanding(v).total, v.claim_id),
            "severity": lambda v: (-v.severity_estimate, v.claim_id),
            "reported_at": lambda v: (-v.reported_at.timestamp(), v.claim_id),
            "decision_due": lambda v: (v.fair_claims.decide_by, v.claim_id)}  # type: ignore[union-attr]
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    with e.lock:
        data = [e.view(v.claim_id, today, with_adjuster=True) for v in window]
    if not include_exposures:
        data = [v.model_copy(update={"exposures": []}) for v in data]
    by_route: dict[str, int] = {r: 0 for r in ROUTES}
    by_route["UNROUTABLE_POLICY_NOT_FOUND"] = 0
    by_cat: dict[str, int] = defaultdict(int)
    by_indicator: dict[str, int] = defaultdict(int)
    for v in rows:
        by_route[v.effective_route or "UNROUTABLE_POLICY_NOT_FOUND"] += 1
        if v.cat_code:
            by_cat[v.cat_code] += 1
        for i in v.fraud.indicators:
            by_indicator[i.code] += 1
    with e.lock:
        utilisation = sorted(({"adjuster_id": a.adjuster_id, "open": a.open_caseload, "max": a.max_caseload,
                               "utilisation": round(a.open_caseload / a.max_caseload, 3)} for a in e.adjusters.values()),
                             key=lambda x: -x["utilisation"])[:5]
    return QueuePage(data=data, pagination=meta, summary={
        "claims_total": len(views),
        "claims_matching": len(rows),
        "by_route": by_route,
        "by_status": {s: sum(1 for v in rows if v.status == s) for s in STATUS_FOR_ROUTE.values()} |
                     {"NEW": sum(1 for v in rows if v.status == "NEW")},
        "by_severity_band": {b: sum(1 for v in rows if v.severity_band == b) for b in BAND_RANK},
        "by_coverage_status": {s: sum(1 for v in rows if v.coverage.status == s)
                               for s in ("COVERED", "PARTIAL", "NOT_COVERED", "POLICY_NOT_FOUND")},
        "by_cat_code": dict(sorted(by_cat.items())),
        "fraud_indicator_counts": dict(sorted(by_indicator.items(), key=lambda kv: -kv[1])),
        "siu_referrals_recommended": sum(1 for v in rows if v.fraud.siu_referral),
        "siu_referrals_committed": sum(1 for v in rows if v.status == "SIU_REFERRED"),
        "outstanding_reserves_total": str(money(sum((outstanding(v).total for v in rows), ZERO))),
        "outstanding_indemnity_total": str(money(sum((outstanding(v).indemnity for v in rows), ZERO))),
        "fast_track_paid_total": str(money(sum((v.adjudication.payment_amount for v in rows
                                                if v.adjudication and v.status == "FAST_TRACK_PAID"), ZERO))),
        "subrogation_recovery_potential": str(money(sum((v.subrogation.recovery_estimate for v in rows), ZERO))),
        "acknowledgement_overdue": sum(1 for v in rows if v.fair_claims and v.fair_claims.acknowledgement_overdue),
        "decision_overdue": sum(1 for v in rows if v.fair_claims and v.fair_claims.decision_overdue),
        "average_fraud_score": round(statistics.fmean(v.fraud.score for v in rows), 2) if rows else None,
        "busiest_adjusters": utilisation,
    })


@app.post("/api/v1/claims/adjudicate", response_model=AdjudicateResponse, tags=["claims"])
def adjudicate(req: AdjudicateRequest, actor: Annotated[str, Depends(require_api_key)]) -> AdjudicateResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.idempotency_key))
    if cached is not None:
        prior_fp, prior = cached
        if prior_fp != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This idempotency_key was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    e = state.engine
    commit = req.mode == "COMMIT"
    today = utcnow().date()
    with e.lock:
        claim = e.claims.get(req.claim_id)
        if claim is None:
            raise api_error(404, "CLAIM_NOT_FOUND", f"Unknown claim {req.claim_id}.")
        if claim.status != "NEW":
            rec = e.records.get(claim.claim_id)
            raise api_error(409, "CLAIM_ALREADY_ADJUDICATED", f"{claim.claim_id} is already {claim.status}.",
                            {"status": claim.status, "route": rec.route if rec else None,
                             "adjuster_id": claim.assigned_adjuster_id})
        t = e.triage[claim.claim_id]
        if claim.policy_number not in e.policies:
            raise api_error(404, "POLICY_NOT_FOUND", f"Policy {claim.policy_number} cited on {claim.claim_id} is not on "
                            "file; match the FNOL to a policy before routing.")
        route: Route = req.route or t.recommended_route  # type: ignore[assignment]
        if route == "FAST_TRACK_PAY" and not t.fast_track.eligible:
            raise api_error(422, "ROUTE_NOT_ELIGIBLE", "This claim is not eligible for straight-through payment.",
                            {"blockers": t.fast_track.blockers})
        if route == "DENY_NO_COVERAGE" and t.coverage.status != "NOT_COVERED":
            raise api_error(422, "ROUTE_NOT_ELIGIBLE", f"Coverage is {t.coverage.status}; a no-coverage denial is not "
                            "supported by the policy terms.", {"coverage_reasons": t.coverage.reasons})
        reserve = e.reserve_for(t, route)
        skills = e.skills_for(claim, route, t.cat_event_matched)
        adjuster: Adjuster | None = None
        escalation = False
        if skills:
            if req.adjuster_id:
                adjuster = e.adjusters.get(req.adjuster_id)
                if adjuster is None:
                    raise api_error(404, "ADJUSTER_NOT_FOUND", f"Unknown adjuster {req.adjuster_id}.")
                problems = []
                if not set(skills) <= set(adjuster.skills):
                    problems.append(f"lacks skills {sorted(set(skills) - set(adjuster.skills))}")
                if claim.loss_state not in adjuster.licensed_states:
                    problems.append(f"not licensed in {claim.loss_state}")
                if problems:
                    raise api_error(422, "ADJUSTER_NOT_ELIGIBLE", f"{adjuster.adjuster_id} cannot take this claim.",
                                    {"problems": problems, "required_skills": skills})
                if adjuster.open_caseload >= adjuster.max_caseload:
                    raise api_error(409, "ADJUSTER_AT_CAPACITY", f"{adjuster.adjuster_id} is at capacity "
                                    f"({adjuster.open_caseload}/{adjuster.max_caseload}).")
                escalation = adjuster.authority_limit < reserve.total
            else:
                adjuster, escalation, blocker = e.select_adjuster(skills, claim.loss_state, reserve.total)
                if adjuster is None:
                    raise api_error(409, "NO_ELIGIBLE_ADJUSTER", blocker or "No eligible adjuster.",
                                    {"required_skills": skills, "state": claim.loss_state, "route": route})
        elif req.adjuster_id:
            raise api_error(422, "ADJUSTER_NOT_ELIGIBLE", "FAST_TRACK_PAY is straight-through and takes no adjuster.")
        fair = e.fair_claims(t, "NEW", today)
        notes: list[str] = []
        if route == "DENY_NO_COVERAGE":
            notes.append("Provisional only: the assigned adjuster must review the coverage position and, if confirmed, "
                         "issue a written denial citing the specific policy provision before "
                         f"{fair.decide_by} ({fair.reference}).")
        elif route == "SIU_REFERRAL":
            notes.append("SIU referral does not pause fair-claims deadlines: acknowledge by "
                         f"{fair.acknowledge_by}; consider a reservation-of-rights letter and any mandatory fraud "
                         "reporting in the loss state.")
        elif route == "FAST_TRACK_PAY":
            notes.append("Straight-through payment net of deductible and limits." +
                         (" Loss is below the deductible: close without payment and notify the insured."
                          if t.net_payable == 0 else ""))
        else:
            notes.append(f"Acknowledge by {fair.acknowledge_by} and accept or deny by {fair.decide_by} "
                         f"({fair.reference}).")
        if escalation:
            notes.append(f"Reserve {reserve.total} exceeds the adjuster's settlement authority; a manager must approve.")
        if t.subrogation.potential:
            notes.append(f"Open a subrogation file: estimated recovery {t.subrogation.recovery_estimate}.")
        payment = PaymentCalc(gross_loss=t.gross_loss, uncovered_loss=t.uncovered_loss,
                              coinsurance_reduction=t.coinsurance_reduction,
                              deductible_applied=t.deductible_applied, limit_reduction=t.limit_reduction,
                              net_payable=ZERO if route == "DENY_NO_COVERAGE" else t.net_payable,
                              payment_now=t.net_payable if route == "FAST_TRACK_PAY" else ZERO, exposures=t.exposures)
        overridden = req.route is not None and req.route != t.recommended_route
        result = AdjudicationResult(
            claim_id=claim.claim_id, policy_number=claim.policy_number, route=route,
            recommended_route=t.recommended_route, overridden=overridden, status_after=STATUS_FOR_ROUTE[route],
            adjuster=AdjusterView(adjuster_id=adjuster.adjuster_id, name=adjuster.name, skills=list(adjuster.skills),
                                  open_caseload=adjuster.open_caseload + (1 if commit else 0),
                                  max_caseload=adjuster.max_caseload, authority_limit=adjuster.authority_limit)
            if adjuster else None,
            required_skills=skills, authority_escalation_required=escalation, coverage_status=t.coverage.status,
            fraud_score=t.fraud.score, indicators=t.fraud.indicators, payment=payment, reserve=reserve,
            subrogation=t.subrogation, fair_claims=fair, human_review_required=route in ("DENY_NO_COVERAGE",
                                                                                       "SIU_REFERRAL"),
            notes=notes)
        if commit:
            if adjuster is not None:
                e.adjusters[adjuster.adjuster_id] = adjuster.model_copy(
                    update={"open_caseload": adjuster.open_caseload + 1})
            e.claims[claim.claim_id] = claim.model_copy(update={
                "status": STATUS_FOR_ROUTE[route], "assigned_adjuster_id": adjuster.adjuster_id if adjuster else None})
            e.records[claim.claim_id] = AdjudicationRecord(
                route=route, adjuster_id=adjuster.adjuster_id if adjuster else None, payment_amount=payment.payment_now,
                reserve=reserve, overridden=overridden, note=req.note, committed_at=utcnow(), committed_by=actor)
    response = AdjudicateResponse(idempotency_key=req.idempotency_key, idempotent_replay=False, mode=req.mode,
                                  committed=commit, result=result)
    state.idempotency.put(str(req.idempotency_key), (fingerprint, response))
    logger.info("adjudicate %s mode=%s route=%s recommended=%s adjuster=%s payment=%s reserve=%s score=%d actor=%s",
                claim.claim_id, req.mode, route, t.recommended_route, adjuster.adjuster_id if adjuster else None,
                payment.payment_now, reserve.total, t.fraud.score, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
