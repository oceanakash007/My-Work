"""
app.py -- Payroll Calculation & Multi-State Withholding
=======================================================

FastAPI + Pydantic v2 gross-to-net payroll engine for a multi-state employer.
Every monetary figure is a ``Decimal`` rounded half-up to the cent, and every
pay stub reconciles exactly: gross - pre-tax - taxes - post-tax = net.

* **FLSA.** Each workweek is priced on its own. The regular rate of pay is
  ``(straight-time pay for all hours worked + shift differentials +
  non-discretionary bonus + piece/commission earnings) / hours worked``
  (29 CFR 778.109); holiday and paid-leave hours are excluded from both the
  numerator and the denominator (29 CFR 778.218), and a week worked at two or
  more rates uses the weighted-average method (29 CFR 778.115). Overtime is
  the half-time premium on top of straight time, and the engine pays the
  greater of the FLSA half-time premium and the contractual premium
  (time-and-a-half / double time). Tipped employees are priced at the cash
  wage with the tip credit counted toward the regular rate (29 CFR 531.60),
  and a minimum-wage top-up is paid whenever cash wages plus tips fall short
  of the applicable minimum wage for the hours worked.
* **Federal withholding.** Publication 15-T Worksheet 1A percentage method
  for automated systems: annualise the period's taxable wages, apply the
  post-2020 Form W-4 Step 4(a)/4(b) adjustments and the Step 2 checkbox
  schedule, look the adjusted annual wage up in the bracket table, subtract
  the Step 3 credits, divide by the pay periods and add the Step 4(c) extra
  withholding. Discretionary bonuses are withheld at the supplemental flat
  rate. FICA is Social Security to the annual wage base plus Medicare with
  the Additional Medicare Tax above the threshold, tracked against the
  year-to-date accumulators so the wage base is never exceeded.
* **Pre-tax order and limits.** Section 125 medical, then dependent care
  (capped at the annual FSA limit), then the HSA (capped by coverage tier
  with the age-55 catch-up), then elective deferrals (capped at the
  IRC 402(g) limit plus the age-50 catch-up). Section 125 and HSA amounts
  reduce FIT, FICA, FUTA and SUTA wages; 401(k) deferrals reduce FIT only,
  and reduce state wages only in the states that exempt them. Group-term life
  over the excludable coverage is imputed with the Publication 15-B Table I
  rates.
* **Multi-state.** Wages are sourced to work states by hours worked. A
  reciprocity agreement with a nonresident certificate on file suppresses the
  work state's withholding; otherwise the resident state withholds on the
  same wages less a credit for the tax paid to the work state. Local wage
  taxes use the resident or nonresident rate with the same credit logic.
* **Garnishments.** Disposable earnings are gross less legally required
  withholding. Orders are applied in statutory priority against the Consumer
  Credit Protection Act limits (15 U.S.C. 1673): 50/55/60/65 % for support,
  the lesser of 25 % or the amount above 30x the federal minimum wage for
  creditor orders, 15 % for administrative wage garnishment, and the
  Publication 1494 exempt amount for a federal tax levy.

Endpoints
---------
GET  /api/v1/payroll/employees   Payroll register with year-to-date figures, flags and a summary.
POST /api/v1/payroll/run         Calculate one pay period (PREVIEW or COMMIT) with full stub detail.
GET  /health                     Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-payroll-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``PAYROLL_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="PAYROLL_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set PAYROLL_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Payroll Calculation & Multi-State Withholding"
    dataset_path: Path = BASE_DIR / "payroll_employees.json"
    max_employees_per_run: int = Field(default=250, ge=1, le=5000)
    overtime_threshold_hours: Decimal = Field(default=Decimal("40"), gt=0, le=60)
    wage_base_warning_fraction: Decimal = Field(default=Decimal("0.90"), gt=0, le=1)
    ccpa_creditor_fraction: Decimal = Field(default=Decimal("0.25"), gt=0, le=1)
    ccpa_student_loan_fraction: Decimal = Field(default=Decimal("0.15"), gt=0, le=1)
    ccpa_minimum_wage_multiple: Decimal = Field(default=Decimal("30"), gt=0, le=100)
    enforce_net_pay_floor: bool = True


settings = Settings()
logger = configure_logging("payroll")

ZERO = Decimal("0.00")
RATE_PLACES = Decimal("0.0001")
HOUR_PLACES = Decimal("0.01")
PRIORITY_ORDER = {"CHILD_SUPPORT": 1, "FEDERAL_TAX_LEVY": 2, "STUDENT_LOAN": 3, "CREDITOR": 4}


# =========================================================================== #
# Reference-table models (the dataset's tax_tables section)                   #
# =========================================================================== #
class TaxBracket(StrictModel):
    over: Decimal = Field(ge=0)
    base_tax: Decimal = Field(ge=0)
    rate: Decimal = Field(ge=0, le=1)


class FederalTables(StrictModel):
    percentage_method_annual_brackets: dict[str, dict[str, list[TaxBracket]]]
    step2_unchecked_deduction: dict[str, Decimal]
    supplemental_flat_rate: Decimal = Field(ge=0, le=1)
    supplemental_mandatory_rate: Decimal = Field(ge=0, le=1)
    supplemental_mandatory_threshold: Decimal = Field(gt=0)
    social_security_rate: Decimal = Field(gt=0, le=1)
    social_security_wage_base: Decimal = Field(gt=0)
    medicare_rate: Decimal = Field(gt=0, le=1)
    additional_medicare_rate: Decimal = Field(ge=0, le=1)
    additional_medicare_threshold: Decimal = Field(gt=0)
    futa_rate: Decimal = Field(ge=0, le=1)
    futa_wage_base: Decimal = Field(gt=0)
    minimum_wage: Decimal = Field(gt=0)
    levy_exempt_standard: dict[str, Decimal]
    levy_exempt_per_dependent: Decimal = Field(ge=0)


class StateTable(StrictModel):
    state: str = Field(pattern=r"^[A-Z]{2}$")
    name: str
    method: Literal["FLAT", "BRACKETED", "NONE"]
    flat_rate: Decimal = Field(ge=0, le=1)
    allowance_value: Decimal = Field(ge=0)
    annual_brackets: list[TaxBracket]
    pretax_401k_exempt: bool
    section125_exempt: bool
    hsa_exempt: bool
    unemployment_rate: Decimal = Field(ge=0, le=1)
    unemployment_wage_base: Decimal = Field(gt=0)
    minimum_wage: Decimal = Field(gt=0)
    tipped_cash_wage: Decimal = Field(gt=0)

    @model_validator(mode="after")
    def _method_consistent(self) -> "StateTable":
        if self.method == "BRACKETED" and not self.annual_brackets:
            raise ValueError(f"{self.state}: bracketed state without an annual bracket table")
        if self.method == "FLAT" and self.flat_rate <= 0:
            raise ValueError(f"{self.state}: flat state without a rate")
        return self


class LocalityTable(StrictModel):
    locality: str
    state: str = Field(pattern=r"^[A-Z]{2}$")
    name: str
    resident_rate: Decimal = Field(ge=0, le=1)
    nonresident_rate: Decimal = Field(ge=0, le=1)


class GroupTermLifeRow(StrictModel):
    max_age: int = Field(ge=0, le=200)
    monthly_cost_per_1000: Decimal = Field(ge=0)


class Limits(StrictModel):
    elective_deferral_402g: Decimal = Field(gt=0)
    catch_up_50_plus: Decimal = Field(ge=0)
    hsa_self_only: Decimal = Field(gt=0)
    hsa_family: Decimal = Field(gt=0)
    hsa_catch_up_55_plus: Decimal = Field(ge=0)
    dependent_care_fsa: Decimal = Field(gt=0)
    annual_compensation_limit: Decimal = Field(gt=0)


class TaxTables(StrictModel):
    tax_year: int = Field(ge=2000, le=2100)
    disclaimer: str
    federal: FederalTables
    states: dict[str, StateTable]
    localities: dict[str, LocalityTable]
    reciprocity: dict[str, list[str]]
    group_term_life_table_i: list[GroupTermLifeRow]
    group_term_life_excludable_coverage: Decimal = Field(ge=0)
    limits: Limits


# =========================================================================== #
# Employee models                                                             #
# =========================================================================== #
class PayGroup(StrictModel):
    pay_group_id: str = Field(pattern=r"^PG-[A-Z]{2,14}$")
    frequency: Literal["WEEKLY", "BIWEEKLY", "SEMIMONTHLY", "MONTHLY"]
    periods_per_year: int = Field(ge=1, le=366)
    workweeks_in_period: int = Field(ge=1, le=6)
    period_start: date
    period_end: date
    pay_date: date
    periods_paid_ytd: int = Field(ge=0, le=366)
    period_number: int = Field(ge=1, le=367)
    headcount: int = Field(ge=0)


class Segment(StrictModel):
    state: str = Field(pattern=r"^[A-Z]{2}$")
    locality: str | None = None
    hours: Decimal = Field(ge=0, le=200)
    pay_rate: Decimal = Field(ge=0, le=5000)
    flsa_base_rate: Decimal = Field(ge=0, le=5000)


class Workweek(StrictModel):
    week_start: date
    segments: list[Segment] = Field(min_length=1)
    overtime_hours: Decimal = Field(ge=0, le=120)
    double_time_hours: Decimal = Field(ge=0, le=120)
    shift_differential_hours: Decimal = Field(ge=0, le=200)
    shift_differential_rate: Decimal = Field(ge=0, le=100)
    nondiscretionary_bonus: Decimal = Field(ge=0, le=100000)
    tips_reported: Decimal = Field(ge=0, le=100000)
    piece_units: int = Field(ge=0, le=100000)
    piece_rate: Decimal = Field(ge=0, le=1000)
    commission_earnings: Decimal = Field(ge=0, le=500000)

    @model_validator(mode="after")
    def _premium_hours(self) -> "Workweek":
        if self.double_time_hours > self.overtime_hours:
            raise ValueError("double-time hours cannot exceed overtime hours")
        worked = sum((s.hours for s in self.segments), Decimal("0"))
        if self.overtime_hours > worked:
            raise ValueError("overtime hours cannot exceed hours worked")
        return self


class Timecard(StrictModel):
    workweeks: list[Workweek] = Field(min_length=1)
    holiday_hours: Decimal = Field(ge=0, le=200)
    paid_leave_hours: Decimal = Field(ge=0, le=400)


class FederalW4(StrictModel):
    filing_status: Literal["SINGLE", "MARRIED_JOINTLY", "HEAD_OF_HOUSEHOLD"]
    step2_multiple_jobs: bool
    step3_dependent_credit_annual: Decimal = Field(ge=0, le=100000)
    step4a_other_income_annual: Decimal = Field(ge=0, le=5000000)
    step4b_deductions_annual: Decimal = Field(ge=0, le=5000000)
    step4c_extra_withholding_per_period: Decimal = Field(ge=0, le=100000)
    exempt: bool
    form_year: int = Field(ge=2020, le=2100)


class StateCertificate(StrictModel):
    state: str = Field(pattern=r"^[A-Z]{2}$")
    filing_status: Literal["SINGLE", "MARRIED"]
    allowances: int = Field(ge=0, le=20)
    additional_withholding_per_period: Decimal = Field(ge=0, le=100000)
    exempt: bool
    on_file: bool
    reciprocity_exemption: bool


class PretaxDeductions(StrictModel):
    traditional_401k_percent: Decimal = Field(ge=0, le=1)
    hsa_coverage_tier: Literal["NONE", "SELF", "FAMILY"]
    hsa_per_period: Decimal = Field(ge=0, le=100000)
    section125_medical_per_period: Decimal = Field(ge=0, le=100000)
    section125_dependent_care_per_period: Decimal = Field(ge=0, le=100000)


class PosttaxDeductions(StrictModel):
    roth_401k_percent: Decimal = Field(ge=0, le=1)
    union_dues_per_period: Decimal = Field(ge=0, le=100000)


class GarnishmentOrder(StrictModel):
    order_id: str = Field(min_length=3, max_length=32)
    order_type: Literal["CHILD_SUPPORT", "FEDERAL_TAX_LEVY", "STUDENT_LOAN", "CREDITOR"]
    priority: int = Field(ge=1, le=9)
    amount_per_period: Decimal = Field(ge=0, le=1000000)
    supports_second_family: bool
    arrears_12_weeks: bool
    issued_on: date


class EmployerContributions(StrictModel):
    match_rate: Decimal = Field(ge=0, le=3)
    match_deferral_cap_percent: Decimal = Field(ge=0, le=1)
    health_premium_per_period: Decimal = Field(ge=0, le=100000)
    group_term_life_coverage: Decimal = Field(ge=0, le=100000000)


class YearToDate(StrictModel):
    periods_paid: int = Field(ge=0, le=366)
    gross: Decimal = Field(ge=0)
    federal_taxable_wages: Decimal = Field(ge=0)
    social_security_wages: Decimal = Field(ge=0)
    medicare_wages: Decimal = Field(ge=0)
    federal_income_tax: Decimal = Field(ge=0)
    social_security_tax: Decimal = Field(ge=0)
    medicare_tax: Decimal = Field(ge=0)
    additional_medicare_tax: Decimal = Field(ge=0)
    state_income_tax: Decimal = Field(ge=0)
    local_income_tax: Decimal = Field(ge=0)
    traditional_401k: Decimal = Field(ge=0)
    roth_401k: Decimal = Field(ge=0)
    hsa: Decimal = Field(ge=0)
    dependent_care_fsa: Decimal = Field(ge=0)
    futa_wages: Decimal = Field(ge=0)
    unemployment_wages_by_state: dict[str, Decimal]


class Employee(StrictModel):
    employee_id: str = Field(pattern=r"^EMP-\d{5}$")
    legal_name: str
    department: str
    pay_group_id: str
    hire_date: date
    age_at_year_end: int = Field(ge=14, le=100)
    pay_basis: Literal["HOURLY", "SALARIED_EXEMPT", "SALARIED_NONEXEMPT", "TIPPED", "PIECE_RATE", "COMMISSION"]
    flsa_status: Literal["EXEMPT", "NON_EXEMPT"]
    base_hourly_rate: Decimal = Field(ge=0, le=5000)
    annual_salary: Decimal = Field(ge=0, le=10000000)
    primary_work_state: str = Field(pattern=r"^[A-Z]{2}$")
    primary_work_locality: str | None = None
    residence_state: str = Field(pattern=r"^[A-Z]{2}$")
    residence_locality: str | None = None
    work_locations: list[dict[str, str | None]] = Field(min_length=1)
    federal_w4: FederalW4
    state_certificates: list[StateCertificate] = Field(min_length=1)
    pretax_deductions: PretaxDeductions
    posttax_deductions: PosttaxDeductions
    garnishment_orders: list[GarnishmentOrder]
    employer_contributions: EmployerContributions
    timecard: Timecard
    ytd: YearToDate
    synthetic_scenario: str


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class Flag(str, Enum):
    SS_WAGE_BASE_CROSSED_THIS_PERIOD = "SS_WAGE_BASE_CROSSED_THIS_PERIOD"
    SS_WAGE_BASE_ALREADY_MET = "SS_WAGE_BASE_ALREADY_MET"
    APPROACHING_SS_WAGE_BASE = "APPROACHING_SS_WAGE_BASE"
    ADDITIONAL_MEDICARE = "ADDITIONAL_MEDICARE"
    DEFERRAL_LIMIT_CAPPED = "DEFERRAL_LIMIT_CAPPED"
    CATCH_UP_ELIGIBLE = "CATCH_UP_ELIGIBLE"
    HSA_LIMIT_CAPPED = "HSA_LIMIT_CAPPED"
    DEPENDENT_CARE_LIMIT_CAPPED = "DEPENDENT_CARE_LIMIT_CAPPED"
    GARNISHMENT_IN_FORCE = "GARNISHMENT_IN_FORCE"
    GARNISHMENT_CAPPED = "GARNISHMENT_CAPPED"
    MISSING_STATE_CERTIFICATE = "MISSING_STATE_CERTIFICATE"
    NEGATIVE_NET_RISK = "NEGATIVE_NET_RISK"
    TIP_CREDIT_MAKEUP = "TIP_CREDIT_MAKEUP"
    MINIMUM_WAGE_MAKEUP = "MINIMUM_WAGE_MAKEUP"
    IMPUTED_GROUP_TERM_LIFE = "IMPUTED_GROUP_TERM_LIFE"
    MULTI_STATE_ALLOCATION = "MULTI_STATE_ALLOCATION"
    RECIPROCITY_APPLIED = "RECIPROCITY_APPLIED"
    RESIDENT_STATE_CREDIT = "RESIDENT_STATE_CREDIT"
    SUPPLEMENTAL_WITHHOLDING = "SUPPLEMENTAL_WITHHOLDING"


Sourcing = Literal["SINGLE_STATE", "MULTI_STATE", "RECIPROCITY_RESIDENCE", "WORK_STATE_WITH_RESIDENT_CREDIT"]


class WorkweekView(BaseModel):
    week_start: date
    hours_worked: float
    overtime_hours: float
    double_time_hours: float
    premium_hours: float
    straight_time_pay: Decimal
    shift_differential_pay: Decimal
    piece_earnings: Decimal
    commission_earnings: Decimal
    nondiscretionary_bonus: Decimal
    minimum_wage_makeup: Decimal
    tips_reported: Decimal
    weighted_average_base_rate: Decimal
    regular_rate_of_pay: Decimal
    flsa_half_time_premium: Decimal
    contractual_premium: Decimal
    premium_paid: Decimal
    premium_basis: Literal["NONE", "FLSA_HALF_TIME", "CONTRACTUAL"]
    minimum_wage_required: Decimal


class Earnings(BaseModel):
    hours_worked: float
    overtime_hours: float
    double_time_hours: float
    premium_hours: float
    holiday_hours: float
    paid_leave_hours: float
    straight_time: Decimal
    shift_differential: Decimal
    piece_earnings: Decimal
    commission: Decimal
    nondiscretionary_bonus: Decimal
    overtime_premium: Decimal
    minimum_wage_makeup: Decimal
    tips_reported: Decimal
    holiday_pay: Decimal
    paid_leave_pay: Decimal
    imputed_group_term_life: Decimal
    discretionary_bonus: Decimal
    gross_pay: Decimal


class TaxLine(BaseModel):
    code: str
    jurisdiction: str
    taxable_wages: Decimal
    method: str
    amount: Decimal


class DeductionLine(BaseModel):
    code: str
    description: str
    treatment: str
    requested: Decimal
    amount: Decimal
    capped_by: str | None
    reduces_fica_wages: bool
    reduces_federal_taxable_wages: bool


class GarnishmentLine(BaseModel):
    order_id: str
    order_type: str
    priority: int
    requested: Decimal
    statutory_limit: Decimal
    withheld: Decimal
    limited_by: str


class EmployerCost(BaseModel):
    retirement_match: Decimal
    social_security: Decimal
    medicare: Decimal
    futa: Decimal
    state_unemployment: Decimal
    state_unemployment_detail: dict[str, Decimal]
    health_premium: Decimal
    total: Decimal


class YtdSnapshot(BaseModel):
    periods_paid: int
    gross: Decimal
    federal_taxable_wages: Decimal
    social_security_wages: Decimal
    medicare_wages: Decimal
    federal_income_tax: Decimal
    social_security_tax: Decimal
    medicare_tax: Decimal
    additional_medicare_tax: Decimal
    state_income_tax: Decimal
    local_income_tax: Decimal
    traditional_401k: Decimal
    roth_401k: Decimal
    hsa: Decimal


class PayStub(BaseModel):
    employee_id: str
    legal_name: str
    department: str
    pay_group_id: str
    pay_frequency: str
    pay_basis: str
    flsa_status: str
    period_start: date
    period_end: date
    pay_date: date
    work_states: list[str]
    residence_state: str
    sourcing: Sourcing
    state_wage_allocation: dict[str, Decimal]
    hours_by_state: dict[str, float]
    workweeks: list[WorkweekView]
    earnings: Earnings
    pretax_deductions: list[DeductionLine]
    taxes: list[TaxLine]
    posttax_deductions: list[DeductionLine]
    garnishments: list[GarnishmentLine]
    total_pretax_deductions: Decimal
    federal_taxable_wages: Decimal
    fica_taxable_wages: Decimal
    social_security_taxable_wages: Decimal
    federal_income_tax: Decimal
    supplemental_income_tax: Decimal
    social_security_tax: Decimal
    medicare_tax: Decimal
    additional_medicare_tax: Decimal
    state_income_tax: Decimal
    local_income_tax: Decimal
    resident_state_credit: Decimal
    total_employee_taxes: Decimal
    total_posttax_deductions: Decimal
    disposable_earnings: Decimal
    total_garnishments: Decimal
    net_pay: Decimal
    employer_cost: EmployerCost
    total_cost_of_employment: Decimal
    ytd_before: YtdSnapshot
    ytd_after: YtdSnapshot
    flags: list[Flag]
    warnings: list[str]
    balanced: bool


class RegisterRow(BaseModel):
    employee_id: str
    legal_name: str
    department: str
    pay_group_id: str
    pay_frequency: str
    pay_basis: str
    flsa_status: str
    work_states: list[str]
    primary_work_state: str
    residence_state: str
    sourcing: Sourcing
    hours_worked: float
    overtime_hours: float
    max_regular_rate_of_pay: Decimal
    gross_pay: Decimal
    total_pretax_deductions: Decimal
    federal_income_tax: Decimal
    social_security_tax: Decimal
    medicare_tax: Decimal
    additional_medicare_tax: Decimal
    state_income_tax: Decimal
    local_income_tax: Decimal
    total_employee_taxes: Decimal
    total_posttax_deductions: Decimal
    disposable_earnings: Decimal
    total_garnishments: Decimal
    net_pay: Decimal
    employer_cost_total: Decimal
    total_cost_of_employment: Decimal
    ytd_gross: Decimal
    ytd_social_security_wages: Decimal
    ytd_medicare_wages: Decimal
    ytd_elective_deferrals: Decimal
    flags: list[Flag]
    balanced: bool


class RegisterPage(BaseModel):
    tax_year: int
    as_of: date
    data: list[RegisterRow]
    pagination: PageMeta
    summary: dict[str, Any]


class RunMode(str, Enum):
    PREVIEW = "PREVIEW"
    COMMIT = "COMMIT"


class RunRequest(StrictModel):
    request_id: uuid.UUID
    mode: RunMode = RunMode.PREVIEW
    pay_group_id: str | None = Field(default=None, pattern=r"^PG-[A-Z]{2,14}$")
    employee_ids: list[str] | None = Field(default=None, min_length=1, max_length=2000)
    department: str | None = Field(default=None, max_length=40)
    pay_basis: Literal["HOURLY", "SALARIED_EXEMPT", "SALARIED_NONEXEMPT", "TIPPED",
                       "PIECE_RATE", "COMMISSION"] | None = None
    discretionary_bonus: Decimal | None = Field(default=None, ge=0, le=1000000,
                                                max_digits=12, decimal_places=2)
    memo: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def _scope(self) -> "RunRequest":
        if not self.employee_ids and not self.pay_group_id:
            raise ValueError("provide employee_ids or pay_group_id")
        return self


class RunTotals(BaseModel):
    employees: int
    gross_pay: Decimal
    total_pretax_deductions: Decimal
    federal_income_tax: Decimal
    supplemental_income_tax: Decimal
    social_security_tax: Decimal
    medicare_tax: Decimal
    additional_medicare_tax: Decimal
    state_income_tax: Decimal
    local_income_tax: Decimal
    total_employee_taxes: Decimal
    total_posttax_deductions: Decimal
    total_garnishments: Decimal
    net_pay: Decimal
    employer_burden: Decimal
    total_cost_of_employment: Decimal


class DepositLiability(BaseModel):
    federal_941: Decimal
    federal_income_tax: Decimal
    employee_fica: Decimal
    employer_fica: Decimal
    futa: Decimal
    state_income_tax_by_state: dict[str, Decimal]
    local_income_tax_by_locality: dict[str, Decimal]
    state_unemployment_by_state: dict[str, Decimal]
    grand_total: Decimal


class CommitInfo(BaseModel):
    committed: bool
    period_end: date
    employees_committed: int
    accumulators_advanced: bool


class RunResponse(BaseModel):
    run_id: str
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: RunMode
    calculated_at: datetime
    pay_period: dict[str, Any]
    paystubs: list[PayStub]
    totals: RunTotals
    deposit_liability: DepositLiability
    committed_period: CommitInfo
    warnings: list[str]


# =========================================================================== #
# Arithmetic helpers                                                          #
# =========================================================================== #
def bracket_tax(rows: list[TaxBracket], amount: Decimal) -> Decimal:
    """Percentage-method lookup: tax = base + rate * (amount - threshold)."""
    chosen = rows[0]
    for row in rows:
        if amount >= row.over:
            chosen = row
        else:
            break
    return chosen.base_tax + chosen.rate * (amount - chosen.over)


def split_amount(total: Decimal, weights: list[tuple[str, Decimal]]) -> dict[str, Decimal]:
    """Apportion ``total`` by weight, giving the residual to the last key so the parts sum exactly."""
    if not weights:
        return {}
    denominator = sum((w for _, w in weights), Decimal("0"))
    out: dict[str, Decimal] = {}
    if denominator <= 0:
        out[weights[0][0]] = money(total)
        for key, _ in weights[1:]:
            out[key] = ZERO
        return out
    running = ZERO
    for index, (key, weight) in enumerate(weights):
        if index == len(weights) - 1:
            out[key] = money(total) - running
        else:
            part = money(total * weight / denominator)
            out[key] = part
            running += part
    return out


def table_i_rate(tables: TaxTables, age: int) -> Decimal:
    for row in tables.group_term_life_table_i:
        if age <= row.max_age:
            return row.monthly_cost_per_1000
    return tables.group_term_life_table_i[-1].monthly_cost_per_1000


class WeekMath:
    """One workweek priced under the FLSA."""

    def __init__(self, week: Workweek, hours: Decimal, straight: Decimal, shift: Decimal, piece: Decimal,
                 commission: Decimal, bonus: Decimal, makeup: Decimal, required: Decimal,
                 base_numerator: Decimal) -> None:
        self.week = week
        self.hours = hours
        self.straight = straight
        self.shift = shift
        self.piece = piece
        self.commission = commission
        self.bonus = bonus
        self.makeup = makeup
        self.required = required
        self.base_numerator = base_numerator
        self.premium_hours = week.overtime_hours + week.double_time_hours
        if hours > 0:
            self.weighted_base = (base_numerator / hours).quantize(RATE_PLACES, rounding=ROUND_HALF_UP)
            self.regular_rate = ((base_numerator + shift + bonus) / hours).quantize(
                RATE_PLACES, rounding=ROUND_HALF_UP)
        else:
            self.weighted_base = ZERO
            self.regular_rate = ZERO
        self.flsa_premium = money(Decimal("0.5") * self.regular_rate * self.premium_hours)
        self.contractual = money(Decimal("0.5") * self.weighted_base * week.overtime_hours
                                 + Decimal("1.0") * self.weighted_base * week.double_time_hours)
        if self.premium_hours <= 0:
            self.paid = ZERO
            self.basis = "NONE"
        elif self.flsa_premium >= self.contractual:
            self.paid = self.flsa_premium
            self.basis = "FLSA_HALF_TIME"
        else:
            self.paid = self.contractual
            self.basis = "CONTRACTUAL"

    def view(self) -> WorkweekView:
        return WorkweekView(
            week_start=self.week.week_start, hours_worked=float(self.hours),
            overtime_hours=float(self.week.overtime_hours), double_time_hours=float(self.week.double_time_hours),
            premium_hours=float(self.premium_hours), straight_time_pay=self.straight,
            shift_differential_pay=self.shift, piece_earnings=self.piece, commission_earnings=self.commission,
            nondiscretionary_bonus=self.bonus, minimum_wage_makeup=self.makeup,
            tips_reported=self.week.tips_reported, weighted_average_base_rate=self.weighted_base,
            regular_rate_of_pay=self.regular_rate, flsa_half_time_premium=self.flsa_premium,
            contractual_premium=self.contractual, premium_paid=self.paid, premium_basis=self.basis,
            minimum_wage_required=self.required)


# =========================================================================== #
# Payroll engine                                                              #
# =========================================================================== #
class PayrollEngine:
    def __init__(self, employees: list[Employee], groups: list[PayGroup], tables: TaxTables,
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.tables = tables
        self.groups = {g.pay_group_id: g for g in groups}
        self.employees: dict[str, Employee] = {}
        self.committed: set[tuple[str, str]] = set()
        self.lock = threading.RLock()
        for employee in employees:
            if employee.employee_id in self.employees:
                raise ValueError(f"duplicate employee {employee.employee_id}")
            if employee.pay_group_id not in self.groups:
                raise ValueError(f"{employee.employee_id}: unknown pay group {employee.pay_group_id}")
            if employee.residence_state not in tables.states:
                raise ValueError(f"{employee.employee_id}: unknown residence state")
            for week in employee.timecard.workweeks:
                for segment in week.segments:
                    if segment.state not in tables.states:
                        raise ValueError(f"{employee.employee_id}: unknown work state {segment.state}")
                    if segment.locality and segment.locality not in tables.localities:
                        raise ValueError(f"{employee.employee_id}: unknown locality {segment.locality}")
            self.employees[employee.employee_id] = employee

    # ---------------------------------------------------------------- helpers
    def certificate(self, employee: Employee, state: str) -> StateCertificate:
        for cert in employee.state_certificates:
            if cert.state == state:
                return cert
        # No certificate on file: default to single with zero allowances (the
        # conservative default most states require of the employer).
        return StateCertificate(state=state, filing_status="SINGLE", allowances=0,
                                additional_withholding_per_period=ZERO, exempt=False, on_file=False,
                                reciprocity_exemption=False)

    def reciprocity_applies(self, work_state: str, residence_state: str, cert: StateCertificate) -> bool:
        if work_state == residence_state:
            return False
        return (residence_state in self.tables.reciprocity.get(work_state, [])
                and cert.reciprocity_exemption and cert.on_file)

    def state_withholding(self, state: str, cert: StateCertificate, wages: Decimal, periods: int) -> tuple[Decimal, str]:
        table = self.tables.states[state]
        if table.method == "NONE":
            return ZERO, "NO_STATE_INCOME_TAX"
        if cert.exempt:
            return ZERO, "CERTIFICATE_EXEMPT"
        if wages <= 0:
            return ZERO, f"{table.method}_ZERO_WAGES"
        if table.method == "FLAT":
            return money(wages * table.flat_rate), f"FLAT_{table.flat_rate}"
        annual = wages * Decimal(periods) - Decimal(cert.allowances) * table.allowance_value
        annual = max(ZERO, annual)
        tax = bracket_tax(table.annual_brackets, annual) / Decimal(periods)
        return money(max(ZERO, tax)), f"ANNUALISED_BRACKETS_{periods}_PERIODS"

    def state_taxable(self, state: str, gross: Decimal, sec125: Decimal, dep_care: Decimal,
                      hsa: Decimal, deferral: Decimal) -> Decimal:
        table = self.tables.states[state]
        taxable = gross
        if table.section125_exempt:
            taxable -= sec125 + dep_care
        if table.hsa_exempt:
            taxable -= hsa
        if table.pretax_401k_exempt:
            taxable -= deferral
        return max(ZERO, money(taxable))

    def federal_income_tax(self, employee: Employee, group: PayGroup, taxable: Decimal) -> tuple[Decimal, str]:
        """Publication 15-T Worksheet 1A, percentage method for automated systems."""
        w4 = employee.federal_w4
        if w4.exempt:
            return ZERO, "W4_EXEMPT"
        periods = Decimal(group.periods_per_year)
        annual = taxable * periods + w4.step4a_other_income_annual - w4.step4b_deductions_annual
        if not w4.step2_multiple_jobs:
            annual -= self.tables.federal.step2_unchecked_deduction.get(w4.filing_status, ZERO)
        adjusted = max(ZERO, annual)
        schedule = "STEP2_CHECKBOX" if w4.step2_multiple_jobs else "STANDARD"
        rows = self.tables.federal.percentage_method_annual_brackets[schedule][w4.filing_status]
        tentative = bracket_tax(rows, adjusted) - w4.step3_dependent_credit_annual
        tentative = max(ZERO, tentative)
        per_period = money(tentative / periods) + w4.step4c_extra_withholding_per_period
        return money(max(ZERO, per_period)), f"PUB15T_W1A_{schedule}_{w4.filing_status}"

    def _withhold(self, employee: Employee, group: PayGroup, gross: Decimal, sec125: Decimal,
                  dep_care: Decimal, hsa: Decimal, trad: Decimal, disc_bonus: Decimal,
                  ctx: dict[str, Any]) -> dict[str, Any]:
        """Every statutory withholding for one set of pre-tax amounts.

        Called twice: once with zero pre-tax deductions to find how much of
        gross pay the taxes will claim (withholding is monotonically
        non-increasing in pre-tax deductions, so that is an upper bound), and
        once with the real elections. The first pass is what stops an
        over-elected deduction from producing a negative cheque.
        """
        tables = self.tables
        fed = tables.federal
        periods = group.periods_per_year
        flags: set[Flag] = set()
        warnings: list[str] = []
        hours_by_state: "OrderedDict[str, Decimal]" = ctx["hours_by_state"]
        hours_by_locality: "OrderedDict[str, Decimal]" = ctx["hours_by_locality"]
        work_states: list[str] = ctx["work_states"]
        weights: list[tuple[str, Decimal]] = ctx["weights"]
        residence: str = ctx["residence"]
        res_cert: StateCertificate = ctx["res_cert"]
        total_hours = sum(hours_by_state.values(), Decimal("0"))

        fica_taxable = max(ZERO, money(gross - sec125 - dep_care - hsa))
        fit_taxable = max(ZERO, money(fica_taxable - trad))
        fit_regular_taxable = max(ZERO, money(fit_taxable - disc_bonus))

        fit, fit_method = self.federal_income_tax(employee, group, fit_regular_taxable)
        lines: list[TaxLine] = [TaxLine(code="FIT", jurisdiction="US", taxable_wages=fit_regular_taxable,
                                        method=fit_method, amount=fit)]
        supp_tax = ZERO
        if disc_bonus > 0:
            rate = fed.supplemental_flat_rate
            label = f"SUPPLEMENTAL_FLAT_{rate}"
            if employee.ytd.gross + disc_bonus > fed.supplemental_mandatory_threshold:
                rate = fed.supplemental_mandatory_rate
                label = f"SUPPLEMENTAL_MANDATORY_{rate}"
            supp_tax = money(disc_bonus * rate)
            lines.append(TaxLine(code="FIT-SUPP", jurisdiction="US", taxable_wages=disc_bonus,
                                 method=label, amount=supp_tax))
            flags.add(Flag.SUPPLEMENTAL_WITHHOLDING)

        ss_room = max(ZERO, fed.social_security_wage_base - employee.ytd.social_security_wages)
        ss_wages = money(min(fica_taxable, ss_room))
        ss_tax = money(ss_wages * fed.social_security_rate)
        lines.append(TaxLine(code="SS", jurisdiction="US", taxable_wages=ss_wages,
                             method=f"OASDI_{fed.social_security_rate}_TO_WAGE_BASE", amount=ss_tax))
        if employee.ytd.social_security_wages >= fed.social_security_wage_base:
            flags.add(Flag.SS_WAGE_BASE_ALREADY_MET)
            warnings.append("Social Security wage base reached in an earlier period; no OASDI withheld")
        elif ss_wages < fica_taxable:
            flags.add(Flag.SS_WAGE_BASE_CROSSED_THIS_PERIOD)
            warnings.append(f"Social Security wage base reached this period: only {ss_wages} of "
                            f"{fica_taxable} taxable wages are subject to OASDI")
        elif employee.ytd.social_security_wages >= fed.social_security_wage_base * settings.wage_base_warning_fraction:
            flags.add(Flag.APPROACHING_SS_WAGE_BASE)
        medicare_tax = money(fica_taxable * fed.medicare_rate)
        lines.append(TaxLine(code="MEDICARE", jurisdiction="US", taxable_wages=fica_taxable,
                             method=f"HI_{fed.medicare_rate}", amount=medicare_tax))
        prior_med = employee.ytd.medicare_wages
        threshold = fed.additional_medicare_threshold
        addl_base = max(ZERO, prior_med + fica_taxable - threshold) - max(ZERO, prior_med - threshold)
        addl_base = money(max(ZERO, addl_base))
        addl_tax = money(addl_base * fed.additional_medicare_rate)
        if addl_tax > 0:
            flags.add(Flag.ADDITIONAL_MEDICARE)
            warnings.append(f"Additional Medicare Tax on {addl_base} of wages above the {threshold} threshold")
        lines.append(TaxLine(code="MEDICARE-ADDL", jurisdiction="US", taxable_wages=addl_base,
                             method=f"ADDITIONAL_MEDICARE_{fed.additional_medicare_rate}", amount=addl_tax))

        res_taxable_total = self.state_taxable(residence, gross, sec125, dep_care, hsa, trad)
        res_wages = split_amount(res_taxable_total, weights)
        state_alloc: dict[str, Decimal] = {}
        work_tax: dict[str, Decimal] = {}
        credit_total = ZERO
        resident_extra = ZERO
        for code in work_states:
            cert = self.certificate(employee, code)
            if code == residence:
                wages_state = res_wages[code]
            else:
                own_total = self.state_taxable(code, gross, sec125, dep_care, hsa, trad)
                share = hours_by_state[code] / total_hours if total_hours > 0 else Decimal("1")
                wages_state = money(own_total * share)
            state_alloc[code] = wages_state
            if self.reciprocity_applies(code, residence, cert):
                work_tax[code] = ZERO
                warnings.append(f"{code}/{residence} reciprocity agreement: no {code} withholding, wages "
                                f"sourced to the resident state")
                flags.add(Flag.RECIPROCITY_APPLIED)
            else:
                amount, method = self.state_withholding(code, cert, wages_state, periods)
                work_tax[code] = amount
                lines.append(TaxLine(code=f"SIT-{code}", jurisdiction=code, taxable_wages=wages_state,
                                     method=method, amount=amount))
        if tables.states[residence].method != "NONE" and not res_cert.exempt:
            for code in work_states:
                if code == residence:
                    continue
                res_amount, _ = self.state_withholding(residence, res_cert, res_wages[code], periods)
                credit = min(work_tax[code], res_amount)
                credit_total += credit
                resident_extra += max(ZERO, res_amount - credit)
            if resident_extra > 0 or (credit_total > 0 and residence not in work_states):
                lines.append(TaxLine(
                    code=f"SIT-{residence}-RES", jurisdiction=residence,
                    taxable_wages=money(sum((res_wages[s] for s in work_states if s != residence), Decimal("0"))),
                    method=f"RESIDENT_STATE_LESS_CREDIT_{credit_total}", amount=money(resident_extra)))
        additional_target = residence if tables.states[residence].method != "NONE" else work_states[0]
        add_cert = self.certificate(employee, additional_target)
        if add_cert.additional_withholding_per_period > 0 and tables.states[additional_target].method != "NONE":
            lines.append(TaxLine(code=f"SIT-{additional_target}-ADDL", jurisdiction=additional_target,
                                 taxable_wages=ZERO, method="CERTIFICATE_ADDITIONAL_WITHHOLDING",
                                 amount=add_cert.additional_withholding_per_period))

        local_total_paid = ZERO
        for locality, local_hours in hours_by_locality.items():
            table = tables.localities[locality]
            own_total = self.state_taxable(table.state, gross, sec125, dep_care, hsa, trad)
            share = local_hours / total_hours if total_hours > 0 else Decimal("1")
            wages_local = money(own_total * share)
            resident_here = employee.residence_locality == locality
            rate = table.resident_rate if resident_here else table.nonresident_rate
            amount = money(wages_local * rate)
            local_total_paid += amount
            lines.append(TaxLine(code=f"LIT-{locality}", jurisdiction=locality, taxable_wages=wages_local,
                                 method=f"{'RESIDENT' if resident_here else 'NONRESIDENT'}_RATE_{rate}",
                                 amount=amount))
        if employee.residence_locality and employee.residence_locality not in hours_by_locality:
            table = tables.localities[employee.residence_locality]
            own_total = self.state_taxable(table.state, gross, sec125, dep_care, hsa, trad)
            res_local = money(own_total * table.resident_rate)
            credit = min(res_local, local_total_paid)
            lines.append(TaxLine(code=f"LIT-{employee.residence_locality}-RES",
                                 jurisdiction=employee.residence_locality, taxable_wages=own_total,
                                 method=f"RESIDENT_RATE_{table.resident_rate}_LESS_CREDIT_{credit}",
                                 amount=money(max(ZERO, res_local - credit))))

        state_income_tax = money(sum((x.amount for x in lines if x.code.startswith("SIT-")), Decimal("0")))
        local_income_tax = money(sum((x.amount for x in lines if x.code.startswith("LIT-")), Decimal("0")))
        return {"lines": lines, "fit": fit, "supplemental": supp_tax, "ss_wages": ss_wages, "ss_tax": ss_tax,
                "medicare": medicare_tax, "additional_medicare": addl_tax, "state": state_income_tax,
                "local": local_income_tax, "credit": money(credit_total), "state_alloc": state_alloc,
                "fica_taxable": fica_taxable, "fit_taxable": fit_taxable, "flags": flags,
                "warnings": warnings,
                "total": money(sum((x.amount for x in lines), Decimal("0")))}

    # ----------------------------------------------------------------- engine
    def calculate(self, employee: Employee, supplemental: Decimal) -> PayStub:
        tables = self.tables
        fed = tables.federal
        group = self.groups[employee.pay_group_id]
        periods = group.periods_per_year
        weeks = employee.timecard.workweeks
        flags: set[Flag] = set()
        warnings: list[str] = []
        salaried = employee.pay_basis in ("SALARIED_EXEMPT", "SALARIED_NONEXEMPT")

        # --- Salary allocation across the whole workweeks in the period -----
        period_salary = money(employee.annual_salary / Decimal(periods)) if salaried else ZERO
        salary_alloc = split_amount(period_salary, [(str(i), Decimal("1")) for i in range(len(weeks))]) \
            if salaried else {}

        # --- Price each workweek under the FLSA -----------------------------
        week_math: list[WeekMath] = []
        for index, week in enumerate(weeks):
            hours = sum((s.hours for s in week.segments), Decimal("0")).quantize(HOUR_PLACES)
            if salaried:
                straight = salary_alloc[str(index)]
                flsa_straight = straight
            else:
                straight = money(sum((s.hours * s.pay_rate for s in week.segments), Decimal("0")))
                flsa_straight = money(sum((s.hours * s.flsa_base_rate for s in week.segments), Decimal("0")))
            shift = money(week.shift_differential_hours * week.shift_differential_rate)
            piece = money(Decimal(week.piece_units) * week.piece_rate)
            commission = week.commission_earnings
            bonus = week.nondiscretionary_bonus
            required = money(sum((s.hours * tables.states[s.state].minimum_wage for s in week.segments),
                                 Decimal("0")))
            received = straight + shift + piece + commission + bonus + week.tips_reported
            makeup = ZERO
            if employee.flsa_status == "NON_EXEMPT" and received < required:
                makeup = money(required - received)
            base_numerator = flsa_straight + piece + commission
            if employee.pay_basis != "TIPPED":
                base_numerator += makeup
            week_math.append(WeekMath(week, hours, straight, shift, piece, commission, bonus, makeup,
                                      required, base_numerator))
            if employee.flsa_status == "NON_EXEMPT" and hours > settings.overtime_threshold_hours \
                    and week.overtime_hours <= 0:
                warnings.append(f"week {week.week_start}: {hours} hours worked above the "
                                f"{settings.overtime_threshold_hours}-hour FLSA threshold with no premium "
                                f"hours on the timecard")
            if makeup > 0:
                flags.add(Flag.TIP_CREDIT_MAKEUP if employee.pay_basis == "TIPPED"
                          else Flag.MINIMUM_WAGE_MAKEUP)
                warnings.append(f"week {week.week_start}: minimum-wage top-up of {makeup} paid "
                                f"({'tip credit shortfall' if employee.pay_basis == 'TIPPED' else 'rate shortfall'})")

        hours_worked = sum((w.hours for w in week_math), Decimal("0"))
        overtime_hours = sum((w.week.overtime_hours for w in week_math), Decimal("0"))
        double_time_hours = sum((w.week.double_time_hours for w in week_math), Decimal("0"))
        premium_hours = overtime_hours + double_time_hours

        # --- Earnings by code ----------------------------------------------
        straight_time = money(sum((w.straight for w in week_math), Decimal("0")))
        shift_total = money(sum((w.shift for w in week_math), Decimal("0")))
        piece_total = money(sum((w.piece for w in week_math), Decimal("0")))
        commission_total = money(sum((w.commission for w in week_math), Decimal("0")))
        bonus_total = money(sum((w.bonus for w in week_math), Decimal("0")))
        premium_total = money(sum((w.paid for w in week_math), Decimal("0")))
        makeup_total = money(sum((w.makeup for w in week_math), Decimal("0")))
        tips_total = money(sum((w.week.tips_reported for w in week_math), Decimal("0")))
        holiday_pay = ZERO if salaried else money(employee.timecard.holiday_hours * employee.base_hourly_rate)
        leave_pay = ZERO if salaried else money(employee.timecard.paid_leave_hours * employee.base_hourly_rate)
        coverage = employee.employer_contributions.group_term_life_coverage
        excess = max(ZERO, coverage - tables.group_term_life_excludable_coverage)
        monthly_gtl = money(excess / Decimal("1000") * table_i_rate(tables, employee.age_at_year_end))
        imputed_gtl = money(monthly_gtl * Decimal("12") / Decimal(periods))
        if imputed_gtl > 0:
            flags.add(Flag.IMPUTED_GROUP_TERM_LIFE)
            warnings.append(f"imputed income of {imputed_gtl} for group-term life over "
                            f"{tables.group_term_life_excludable_coverage} (Publication 15-B Table I)")
        disc_bonus = money(supplemental) if supplemental > 0 else ZERO
        if disc_bonus > 0:
            flags.add(Flag.SUPPLEMENTAL_WITHHOLDING)
        gross = (straight_time + shift_total + piece_total + commission_total + bonus_total + premium_total
                 + makeup_total + tips_total + holiday_pay + leave_pay + imputed_gtl + disc_bonus)
        gross = money(gross)
        earnings = Earnings(
            hours_worked=float(hours_worked), overtime_hours=float(overtime_hours),
            double_time_hours=float(double_time_hours), premium_hours=float(premium_hours),
            holiday_hours=float(employee.timecard.holiday_hours),
            paid_leave_hours=float(employee.timecard.paid_leave_hours), straight_time=straight_time,
            shift_differential=shift_total, piece_earnings=piece_total, commission=commission_total,
            nondiscretionary_bonus=bonus_total, overtime_premium=premium_total,
            minimum_wage_makeup=makeup_total, tips_reported=tips_total, holiday_pay=holiday_pay,
            paid_leave_pay=leave_pay, imputed_group_term_life=imputed_gtl, discretionary_bonus=disc_bonus,
            gross_pay=gross)

        # --- Multi-state sourcing (needed before the tax passes) ------------
        hours_by_state: "OrderedDict[str, Decimal]" = OrderedDict()
        hours_by_locality: "OrderedDict[str, Decimal]" = OrderedDict()
        for math_week in week_math:
            for segment in math_week.week.segments:
                hours_by_state[segment.state] = hours_by_state.get(segment.state, ZERO) + segment.hours
                if segment.locality:
                    hours_by_locality[segment.locality] = hours_by_locality.get(segment.locality, ZERO) \
                        + segment.hours
        if not hours_by_state:
            hours_by_state[employee.primary_work_state] = Decimal("1")
        work_states = list(hours_by_state)
        residence = employee.residence_state
        res_cert = self.certificate(employee, residence)
        if len(work_states) > 1:
            sourcing: Sourcing = "MULTI_STATE"
            flags.add(Flag.MULTI_STATE_ALLOCATION)
        elif work_states[0] == residence:
            sourcing = "SINGLE_STATE"
        elif self.reciprocity_applies(work_states[0], residence, self.certificate(employee, work_states[0])):
            sourcing = "RECIPROCITY_RESIDENCE"
        else:
            sourcing = "WORK_STATE_WITH_RESIDENT_CREDIT"
            flags.add(Flag.RESIDENT_STATE_CREDIT)
        for code in work_states:
            cert = self.certificate(employee, code)
            if not cert.on_file and tables.states[code].method != "NONE":
                flags.add(Flag.MISSING_STATE_CERTIFICATE)
                warnings.append(f"no {code} withholding certificate on file; withheld as single with "
                                f"zero allowances")
        ctx = {"hours_by_state": hours_by_state, "hours_by_locality": hours_by_locality,
               "work_states": work_states, "weights": [(s, h) for s, h in hours_by_state.items()],
               "residence": residence, "res_cert": res_cert}

        # --- How much of gross the statutory withholding will claim ---------
        # Withholding never rises when a pre-tax deduction rises, so the
        # zero-deduction pass is an upper bound on the taxes. Capping the
        # pre-tax elections at what is left guarantees a non-negative cheque.
        probe = self._withhold(employee, group, gross, ZERO, ZERO, ZERO, ZERO, disc_bonus, ctx)
        capacity = max(ZERO, money(gross - probe["total"])) if settings.enforce_net_pay_floor else gross

        # --- Pre-tax deductions, in statutory order -------------------------
        pretax_lines: list[DeductionLine] = []
        med_requested = employee.pretax_deductions.section125_medical_per_period
        sec125 = money(max(ZERO, min(med_requested, capacity)))
        pretax_lines.append(DeductionLine(
            code="SEC125_MEDICAL", description="Section 125 cafeteria medical premium",
            treatment="SECTION_125_PRETAX", requested=med_requested, amount=sec125,
            capped_by="NET_PAY_AVAILABLE" if sec125 < med_requested else None,
            reduces_fica_wages=True, reduces_federal_taxable_wages=True))
        dep_requested = employee.pretax_deductions.section125_dependent_care_per_period
        dep_room = max(ZERO, tables.limits.dependent_care_fsa - employee.ytd.dependent_care_fsa)
        dep_care = money(min(dep_requested, dep_room, max(ZERO, capacity - sec125)))
        dep_cap = None
        if dep_care < dep_requested:
            if dep_room < dep_requested:
                dep_cap = "DEPENDENT_CARE_FSA_LIMIT"
                flags.add(Flag.DEPENDENT_CARE_LIMIT_CAPPED)
                warnings.append(f"dependent-care FSA capped at {dep_care} by the annual limit "
                                f"{tables.limits.dependent_care_fsa}")
            else:
                dep_cap = "NET_PAY_AVAILABLE"
        pretax_lines.append(DeductionLine(
            code="SEC125_DEPENDENT_CARE", description="Section 129 dependent-care assistance",
            treatment="SECTION_125_PRETAX", requested=dep_requested, amount=dep_care, capped_by=dep_cap,
            reduces_fica_wages=True, reduces_federal_taxable_wages=True))
        hsa_requested = employee.pretax_deductions.hsa_per_period
        tier = employee.pretax_deductions.hsa_coverage_tier
        hsa_annual = {"NONE": ZERO, "SELF": tables.limits.hsa_self_only,
                      "FAMILY": tables.limits.hsa_family}[tier]
        if employee.age_at_year_end >= 55 and tier != "NONE":
            hsa_annual += tables.limits.hsa_catch_up_55_plus
        hsa_room = max(ZERO, hsa_annual - employee.ytd.hsa)
        hsa = money(min(hsa_requested, hsa_room, max(ZERO, capacity - sec125 - dep_care)))
        hsa_cap = None
        if hsa < hsa_requested:
            if hsa_room < hsa_requested:
                hsa_cap = "HSA_ANNUAL_LIMIT"
                flags.add(Flag.HSA_LIMIT_CAPPED)
                warnings.append(f"HSA contribution capped at {hsa} by the {tier} annual limit {hsa_annual}")
            else:
                hsa_cap = "NET_PAY_AVAILABLE"
        pretax_lines.append(DeductionLine(
            code="HSA", description=f"Health savings account ({tier.lower()} coverage)",
            treatment="SECTION_125_PRETAX", requested=hsa_requested, amount=hsa, capped_by=hsa_cap,
            reduces_fica_wages=True, reduces_federal_taxable_wages=True))

        deferral_comp = money(max(ZERO, gross - imputed_gtl))
        trad_requested = money(deferral_comp * employee.pretax_deductions.traditional_401k_percent)
        roth_requested = money(deferral_comp * employee.posttax_deductions.roth_401k_percent)
        deferral_limit = tables.limits.elective_deferral_402g
        if employee.age_at_year_end >= 50:
            deferral_limit += tables.limits.catch_up_50_plus
            flags.add(Flag.CATCH_UP_ELIGIBLE)
        deferral_room = max(ZERO, deferral_limit - employee.ytd.traditional_401k - employee.ytd.roth_401k)
        trad_allowed = money(min(trad_requested, deferral_room))
        roth = money(min(roth_requested, max(ZERO, deferral_room - trad_allowed)))
        limit_capped = (trad_allowed + roth) < (trad_requested + roth_requested)
        if limit_capped:
            flags.add(Flag.DEFERRAL_LIMIT_CAPPED)
            warnings.append(f"elective deferral capped at {trad_allowed + roth} of "
                            f"{trad_requested + roth_requested} requested by the IRC 402(g) limit "
                            f"{deferral_limit}")
        trad = money(min(trad_allowed, max(ZERO, capacity - sec125 - dep_care - hsa)))
        trad_cap = None
        if trad < trad_requested:
            trad_cap = "IRC_402G_LIMIT" if trad >= trad_allowed else "NET_PAY_AVAILABLE"
        pretax_lines.append(DeductionLine(
            code="TRADITIONAL_401K", description="Traditional 401(k) elective deferral",
            treatment="PRETAX_401K_ELECTIVE_DEFERRAL", requested=trad_requested, amount=trad,
            capped_by=trad_cap, reduces_fica_wages=False, reduces_federal_taxable_wages=True))
        total_pretax = money(sum((line.amount for line in pretax_lines), Decimal("0")))
        if total_pretax < money(med_requested + dep_requested + hsa_requested + trad_requested) \
                and not (limit_capped or Flag.HSA_LIMIT_CAPPED in flags
                         or Flag.DEPENDENT_CARE_LIMIT_CAPPED in flags):
            flags.add(Flag.NEGATIVE_NET_RISK)
            warnings.append("pre-tax elections exceed the wages left after statutory withholding and were "
                            "reduced; the balance goes into deduction arrears")

        # --- Taxes, with the real pre-tax amounts ---------------------------
        withheld = self._withhold(employee, group, gross, sec125, dep_care, hsa, trad, disc_bonus, ctx)
        flags |= withheld["flags"]
        warnings += withheld["warnings"]
        tax_lines: list[TaxLine] = withheld["lines"]
        fica_taxable = withheld["fica_taxable"]
        fit_taxable = withheld["fit_taxable"]
        fit = withheld["fit"]
        supp_tax = withheld["supplemental"]
        ss_wages = withheld["ss_wages"]
        ss_tax = withheld["ss_tax"]
        medicare_tax = withheld["medicare"]
        addl_tax = withheld["additional_medicare"]
        state_income_tax = withheld["state"]
        local_income_tax = withheld["local"]
        credit_total = withheld["credit"]
        state_alloc = withheld["state_alloc"]
        weights = ctx["weights"]
        total_taxes = withheld["total"]

        # --- Post-tax deductions --------------------------------------------
        posttax_lines: list[DeductionLine] = []
        cash_before_posttax = money(gross - total_pretax - total_taxes)
        remaining = cash_before_posttax
        tips_offset = money(min(tips_total, max(ZERO, remaining)))
        remaining -= tips_offset
        if tips_total > 0:
            posttax_lines.append(DeductionLine(
                code="TIPS_RECEIVED_IN_CASH", description="Reported tips already received by the employee",
                treatment="TIPS_PAID_OUT", requested=tips_total, amount=tips_offset,
                capped_by="NET_PAY_AVAILABLE" if tips_offset < tips_total else None,
                reduces_fica_wages=False, reduces_federal_taxable_wages=False))
        gtl_offset = money(min(imputed_gtl, max(ZERO, remaining)))
        remaining -= gtl_offset
        if imputed_gtl > 0:
            posttax_lines.append(DeductionLine(
                code="IMPUTED_GTL_OFFSET", description="Non-cash imputed group-term-life income",
                treatment="IMPUTED_INCOME_OFFSET", requested=imputed_gtl, amount=gtl_offset,
                capped_by="NET_PAY_AVAILABLE" if gtl_offset < imputed_gtl else None,
                reduces_fica_wages=False, reduces_federal_taxable_wages=False))
        roth_paid = money(min(roth, max(ZERO, remaining))) if settings.enforce_net_pay_floor else roth
        remaining -= roth_paid
        if roth_requested > 0:
            posttax_lines.append(DeductionLine(
                code="ROTH_401K", description="Roth 401(k) elective deferral",
                treatment="POSTTAX_ROTH_401K", requested=roth_requested, amount=roth_paid,
                capped_by=("NET_PAY_AVAILABLE" if roth_paid < roth
                           else ("IRC_402G_LIMIT" if roth < roth_requested else None)),
                reduces_fica_wages=False, reduces_federal_taxable_wages=False))
        dues_requested = employee.posttax_deductions.union_dues_per_period
        dues = money(min(dues_requested, max(ZERO, remaining))) if settings.enforce_net_pay_floor else dues_requested
        remaining -= dues
        if dues_requested > 0:
            posttax_lines.append(DeductionLine(
                code="UNION_DUES", description="Union dues", treatment="POSTTAX_VOLUNTARY",
                requested=dues_requested, amount=dues,
                capped_by="NET_PAY_AVAILABLE" if dues < dues_requested else None,
                reduces_fica_wages=False, reduces_federal_taxable_wages=False))
        if roth_paid < roth or dues < dues_requested or tips_offset < tips_total or gtl_offset < imputed_gtl:
            flags.add(Flag.NEGATIVE_NET_RISK)
            warnings.append("voluntary post-tax deductions reduced to protect a non-negative net pay")
        total_posttax = money(sum((line.amount for line in posttax_lines), Decimal("0")))

        # --- Garnishments against the CCPA limits ---------------------------
        disposable = money(gross - total_taxes)
        cash_available = money(gross - total_pretax - total_taxes - total_posttax)
        garnishment_lines: list[GarnishmentLine] = []
        dependents = int(employee.federal_w4.step3_dependent_credit_annual / Decimal("2000"))
        weeks_in_period = Decimal(group.workweeks_in_period)
        protected = money(settings.ccpa_minimum_wage_multiple * fed.minimum_wage * weeks_in_period)
        general_cap = money(min(disposable * settings.ccpa_creditor_fraction, max(ZERO, disposable - protected)))
        student_cap = money(disposable * settings.ccpa_student_loan_fraction)
        orders = sorted(employee.garnishment_orders,
                        key=lambda o: (PRIORITY_ORDER.get(o.order_type, o.priority), o.priority, o.order_id))
        has_support = any(o.order_type == "CHILD_SUPPORT" for o in orders)
        support_pct = ZERO
        for order in orders:
            if order.order_type != "CHILD_SUPPORT":
                continue
            pct = Decimal("0.50") if order.supports_second_family else Decimal("0.60")
            if order.arrears_12_weeks:
                pct += Decimal("0.05")
            support_pct = max(support_pct, pct)
        support_cap = money(disposable * support_pct) if has_support else ZERO
        title3_cap = support_cap if has_support else general_cap
        title3_used = ZERO
        support_used = ZERO
        garn_cash = cash_available
        for order in orders:
            requested = order.amount_per_period
            if order.order_type == "CHILD_SUPPORT":
                limit = money(max(ZERO, support_cap - support_used))
                reason = f"CCPA_SUPPORT_CAP_{support_pct}"
            elif order.order_type == "FEDERAL_TAX_LEVY":
                exempt_amount = money((fed.levy_exempt_standard.get(employee.federal_w4.filing_status, ZERO)
                                       + fed.levy_exempt_per_dependent * Decimal(dependents)) / Decimal(periods))
                limit = money(max(ZERO, disposable - exempt_amount))
                reason = "IRS_PUB1494_EXEMPT_AMOUNT"
            elif order.order_type == "STUDENT_LOAN":
                limit = money(max(ZERO, min(student_cap, title3_cap - title3_used)))
                reason = "AWG_15_PERCENT"
            else:
                limit = money(max(ZERO, min(general_cap, title3_cap - title3_used)))
                reason = "CCPA_25_PERCENT_OR_30X_MINIMUM_WAGE"
            withheld = money(min(requested, limit, max(ZERO, garn_cash)))
            if withheld >= requested:
                limited_by = "ORDER_AMOUNT"
            elif withheld >= limit and limit <= garn_cash:
                limited_by = reason
            else:
                limited_by = "NET_PAY_AVAILABLE"
            if withheld < requested:
                flags.add(Flag.GARNISHMENT_CAPPED)
                warnings.append(f"garnishment {order.order_id} ({order.order_type}) limited to {withheld} of "
                                f"{requested} by {limited_by}")
            garn_cash -= withheld
            if order.order_type == "CHILD_SUPPORT":
                support_used += withheld
                title3_used += withheld
            elif order.order_type != "FEDERAL_TAX_LEVY":
                title3_used += withheld
            garnishment_lines.append(GarnishmentLine(
                order_id=order.order_id, order_type=order.order_type, priority=order.priority,
                requested=requested, statutory_limit=limit, withheld=withheld, limited_by=limited_by))
        if orders:
            flags.add(Flag.GARNISHMENT_IN_FORCE)
        total_garnishments = money(sum((line.withheld for line in garnishment_lines), Decimal("0")))
        net_pay = money(gross - total_pretax - total_taxes - total_posttax - total_garnishments)
        if net_pay < 0:
            flags.add(Flag.NEGATIVE_NET_RISK)

        # --- Employer side ---------------------------------------------------
        comp_cap = money(tables.limits.annual_compensation_limit / Decimal(periods))
        match_base = min(deferral_comp, comp_cap)
        matchable = money(min(trad + roth_paid,
                              match_base * employee.employer_contributions.match_deferral_cap_percent))
        match = money(matchable * employee.employer_contributions.match_rate)
        er_ss = money(ss_wages * fed.social_security_rate)
        er_med = money(fica_taxable * fed.medicare_rate)
        futa_room = max(ZERO, fed.futa_wage_base - employee.ytd.futa_wages)
        futa = money(min(fica_taxable, futa_room) * fed.futa_rate)
        suta_detail: dict[str, Decimal] = {}
        fica_by_state = split_amount(fica_taxable, weights)
        for state in work_states:
            table = tables.states[state]
            prior = employee.ytd.unemployment_wages_by_state.get(state, ZERO)
            room = max(ZERO, table.unemployment_wage_base - prior)
            suta_detail[state] = money(min(fica_by_state[state], room) * table.unemployment_rate)
        suta_total = money(sum(suta_detail.values(), Decimal("0")))
        health = employee.employer_contributions.health_premium_per_period
        employer = EmployerCost(retirement_match=match, social_security=er_ss, medicare=er_med, futa=futa,
                                state_unemployment=suta_total, state_unemployment_detail=suta_detail,
                                health_premium=health,
                                total=money(match + er_ss + er_med + futa + suta_total + health))

        ytd_before = YtdSnapshot(
            periods_paid=employee.ytd.periods_paid, gross=employee.ytd.gross,
            federal_taxable_wages=employee.ytd.federal_taxable_wages,
            social_security_wages=employee.ytd.social_security_wages, medicare_wages=employee.ytd.medicare_wages,
            federal_income_tax=employee.ytd.federal_income_tax, social_security_tax=employee.ytd.social_security_tax,
            medicare_tax=employee.ytd.medicare_tax, additional_medicare_tax=employee.ytd.additional_medicare_tax,
            state_income_tax=employee.ytd.state_income_tax, local_income_tax=employee.ytd.local_income_tax,
            traditional_401k=employee.ytd.traditional_401k, roth_401k=employee.ytd.roth_401k, hsa=employee.ytd.hsa)
        ytd_after = YtdSnapshot(
            periods_paid=employee.ytd.periods_paid + 1, gross=money(employee.ytd.gross + gross),
            federal_taxable_wages=money(employee.ytd.federal_taxable_wages + fit_taxable),
            social_security_wages=money(employee.ytd.social_security_wages + ss_wages),
            medicare_wages=money(employee.ytd.medicare_wages + fica_taxable),
            federal_income_tax=money(employee.ytd.federal_income_tax + fit + supp_tax),
            social_security_tax=money(employee.ytd.social_security_tax + ss_tax),
            medicare_tax=money(employee.ytd.medicare_tax + medicare_tax),
            additional_medicare_tax=money(employee.ytd.additional_medicare_tax + addl_tax),
            state_income_tax=money(employee.ytd.state_income_tax + state_income_tax),
            local_income_tax=money(employee.ytd.local_income_tax + local_income_tax),
            traditional_401k=money(employee.ytd.traditional_401k + trad),
            roth_401k=money(employee.ytd.roth_401k + roth_paid), hsa=money(employee.ytd.hsa + hsa))

        balanced = (money(gross - total_pretax - total_taxes - total_posttax - total_garnishments) == net_pay
                    and total_taxes == money(fit + supp_tax + ss_tax + medicare_tax + addl_tax
                                             + state_income_tax + local_income_tax)
                    and employer.total == money(match + er_ss + er_med + futa + suta_total + health))
        return PayStub(
            employee_id=employee.employee_id, legal_name=employee.legal_name, department=employee.department,
            pay_group_id=group.pay_group_id, pay_frequency=group.frequency, pay_basis=employee.pay_basis,
            flsa_status=employee.flsa_status, period_start=group.period_start, period_end=group.period_end,
            pay_date=group.pay_date, work_states=work_states, residence_state=residence, sourcing=sourcing,
            state_wage_allocation=state_alloc,
            hours_by_state={s: float(h) for s, h in hours_by_state.items()},
            workweeks=[w.view() for w in week_math], earnings=earnings, pretax_deductions=pretax_lines,
            taxes=tax_lines, posttax_deductions=posttax_lines, garnishments=garnishment_lines,
            total_pretax_deductions=total_pretax, federal_taxable_wages=fit_taxable,
            fica_taxable_wages=fica_taxable, social_security_taxable_wages=ss_wages, federal_income_tax=fit,
            supplemental_income_tax=supp_tax, social_security_tax=ss_tax, medicare_tax=medicare_tax,
            additional_medicare_tax=addl_tax, state_income_tax=state_income_tax,
            local_income_tax=local_income_tax, resident_state_credit=money(credit_total),
            total_employee_taxes=total_taxes, total_posttax_deductions=total_posttax,
            disposable_earnings=disposable, total_garnishments=total_garnishments, net_pay=net_pay,
            employer_cost=employer, total_cost_of_employment=money(gross + employer.total),
            ytd_before=ytd_before, ytd_after=ytd_after,
            flags=sorted(flags, key=lambda f: f.value), warnings=warnings, balanced=balanced)

    def row(self, stub: PayStub, employee: Employee) -> RegisterRow:
        return RegisterRow(
            employee_id=stub.employee_id, legal_name=stub.legal_name, department=stub.department,
            pay_group_id=stub.pay_group_id, pay_frequency=stub.pay_frequency, pay_basis=stub.pay_basis,
            flsa_status=stub.flsa_status, work_states=stub.work_states,
            primary_work_state=employee.primary_work_state, residence_state=stub.residence_state,
            sourcing=stub.sourcing, hours_worked=stub.earnings.hours_worked,
            overtime_hours=stub.earnings.premium_hours,
            max_regular_rate_of_pay=max((w.regular_rate_of_pay for w in stub.workweeks), default=ZERO),
            gross_pay=stub.earnings.gross_pay, total_pretax_deductions=stub.total_pretax_deductions,
            federal_income_tax=money(stub.federal_income_tax + stub.supplemental_income_tax),
            social_security_tax=stub.social_security_tax, medicare_tax=stub.medicare_tax,
            additional_medicare_tax=stub.additional_medicare_tax, state_income_tax=stub.state_income_tax,
            local_income_tax=stub.local_income_tax, total_employee_taxes=stub.total_employee_taxes,
            total_posttax_deductions=stub.total_posttax_deductions, disposable_earnings=stub.disposable_earnings,
            total_garnishments=stub.total_garnishments, net_pay=stub.net_pay,
            employer_cost_total=stub.employer_cost.total, total_cost_of_employment=stub.total_cost_of_employment,
            ytd_gross=employee.ytd.gross, ytd_social_security_wages=employee.ytd.social_security_wages,
            ytd_medicare_wages=employee.ytd.medicare_wages,
            ytd_elective_deferrals=money(employee.ytd.traditional_401k + employee.ytd.roth_401k),
            flags=stub.flags, balanced=stub.balanced)

    def commit(self, stubs: list[PayStub]) -> None:
        """Advance the year-to-date accumulators all-or-nothing under the engine lock."""
        for stub in stubs:
            employee = self.employees[stub.employee_id]
            after = stub.ytd_after
            suta = dict(employee.ytd.unemployment_wages_by_state)
            fica_by_state = split_amount(stub.fica_taxable_wages,
                                         [(s, Decimal(str(h))) for s, h in stub.hours_by_state.items()])
            for state, amount in fica_by_state.items():
                table = self.tables.states[state]
                prior = suta.get(state, ZERO)
                suta[state] = money(min(table.unemployment_wage_base, prior + amount))
            updated = employee.ytd.model_copy(update={
                "periods_paid": after.periods_paid, "gross": after.gross,
                "federal_taxable_wages": after.federal_taxable_wages,
                "social_security_wages": after.social_security_wages, "medicare_wages": after.medicare_wages,
                "federal_income_tax": after.federal_income_tax, "social_security_tax": after.social_security_tax,
                "medicare_tax": after.medicare_tax, "additional_medicare_tax": after.additional_medicare_tax,
                "state_income_tax": after.state_income_tax, "local_income_tax": after.local_income_tax,
                "traditional_401k": after.traditional_401k, "roth_401k": after.roth_401k, "hsa": after.hsa,
                "dependent_care_fsa": money(employee.ytd.dependent_care_fsa + sum(
                    (line.amount for line in stub.pretax_deductions if line.code == "SEC125_DEPENDENT_CARE"),
                    Decimal("0"))),
                "futa_wages": money(min(self.tables.federal.futa_wage_base,
                                        employee.ytd.futa_wages + stub.fica_taxable_wages)),
                "unemployment_wages_by_state": suta})
            self.employees[stub.employee_id] = employee.model_copy(update={"ytd": updated})
            self.committed.add((stub.employee_id, stub.period_end.isoformat()))


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: PayrollEngine
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    if "tax_tables" not in raw:
        raise ValueError("dataset is missing the 'tax_tables' section")
    tables = TaxTables.model_validate(raw["tax_tables"])
    state.engine = PayrollEngine(parse_rows(Employee, raw, "employees"), parse_rows(PayGroup, raw, "pay_groups"),
                                 tables, raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d employees across %d pay groups for tax year %d", len(state.engine.employees),
                len(state.engine.groups), tables.tax_year)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    anchor = state.engine.metadata.get("anchor_utc")
    age_days = None
    if anchor:
        try:
            age_days = (utcnow() - datetime.fromisoformat(str(anchor).replace("Z", "+00:00"))).days
        except ValueError:
            age_days = None
    return {"status": "ok", "version": settings.app_version, "employees": len(state.engine.employees),
            "pay_groups": len(state.engine.groups), "tax_year": state.engine.tables.tax_year,
            "committed_employee_periods": len(state.engine.committed), "dataset_age_days": age_days,
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/payroll/employees", response_model=RegisterPage, tags=["payroll"])
def payroll_register(
    _: Annotated[str, Depends(require_api_key)],
    employee_id: Annotated[str | None, Query(pattern=r"^EMP-\d{5}$")] = None,
    state_code: Annotated[list[str] | None, Query(alias="state", max_length=2)] = None,
    work_state: Annotated[list[str] | None, Query(max_length=2)] = None,
    residence_state: Annotated[str | None, Query(max_length=2)] = None,
    pay_group_id: Annotated[list[str] | None, Query()] = None,
    pay_basis: Annotated[list[str] | None, Query()] = None,
    flsa_status: Annotated[Literal["EXEMPT", "NON_EXEMPT"] | None, Query()] = None,
    department: Annotated[list[str] | None, Query()] = None,
    flag: Annotated[list[Flag] | None, Query()] = None,
    flag_free: Annotated[bool | None, Query(description="Only employees with no flags raised at all")] = None,
    cross_border_only: Annotated[bool | None, Query()] = None,
    with_garnishment: Annotated[bool | None, Query()] = None,
    min_gross: Annotated[Decimal | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["employee_id", "gross", "net", "state_tax", "employer_cost", "ytd_gross"],
                       Query()] = "gross",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> RegisterPage:
    states_filter = {s.upper() for s in state_code} if state_code else None
    work_filter = {s.upper() for s in work_state} if work_state else None
    groups_filter = {g.upper() for g in pay_group_id} if pay_group_id else None
    basis_filter = {b.upper() for b in pay_basis} if pay_basis else None
    dept_filter = {d.upper() for d in department} if department else None
    flag_filter = {f for f in flag} if flag else None
    rows: list[RegisterRow] = []
    with state.engine.lock:
        for employee in state.engine.employees.values():
            if employee_id and employee.employee_id != employee_id:
                continue
            if groups_filter and employee.pay_group_id.upper() not in groups_filter:
                continue
            if basis_filter and employee.pay_basis not in basis_filter:
                continue
            if flsa_status and employee.flsa_status != flsa_status:
                continue
            if dept_filter and employee.department.upper() not in dept_filter:
                continue
            if residence_state and employee.residence_state != residence_state.upper():
                continue
            stub = state.engine.calculate(employee, ZERO)
            if states_filter and not (set(stub.work_states) | {employee.residence_state}) & states_filter:
                continue
            if work_filter and not set(stub.work_states) & work_filter:
                continue
            if cross_border_only is not None:
                crosses = any(s != employee.residence_state for s in stub.work_states)
                if crosses != cross_border_only:
                    continue
            if with_garnishment is not None and bool(employee.garnishment_orders) != with_garnishment:
                continue
            if flag_filter and not flag_filter & set(stub.flags):
                continue
            if flag_free is not None and (len(stub.flags) == 0) != flag_free:
                continue
            if min_gross is not None and stub.earnings.gross_pay < min_gross:
                continue
            rows.append(state.engine.row(stub, employee))
    keys = {"employee_id": lambda r: r.employee_id,
            "gross": lambda r: (-r.gross_pay, r.employee_id),
            "net": lambda r: (-r.net_pay, r.employee_id),
            "state_tax": lambda r: (-(r.state_income_tax + r.local_income_tax), r.employee_id),
            "employer_cost": lambda r: (-r.employer_cost_total, r.employee_id),
            "ytd_gross": lambda r: (-r.ytd_gross, r.employee_id)}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    headcount_state: dict[str, int] = defaultdict(int)
    headcount_basis: dict[str, int] = defaultdict(int)
    flag_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for code in row.work_states:
            headcount_state[code] += 1
        headcount_basis[row.pay_basis] += 1
        for item in row.flags:
            flag_counts[item.value] += 1
    base = state.engine.tables.federal.social_security_wage_base
    summary = {
        "employees": len(rows),
        "headcount_by_work_state": dict(sorted(headcount_state.items())),
        "headcount_by_pay_basis": dict(sorted(headcount_basis.items())),
        "gross_pay": str(money(sum((r.gross_pay for r in rows), Decimal("0")))),
        "total_employee_taxes": str(money(sum((r.total_employee_taxes for r in rows), Decimal("0")))),
        "net_pay": str(money(sum((r.net_pay for r in rows), Decimal("0")))),
        "employer_burden": str(money(sum((r.employer_cost_total for r in rows), Decimal("0")))),
        "total_cost_of_employment": str(money(sum((r.total_cost_of_employment for r in rows), Decimal("0")))),
        "total_garnishments": str(money(sum((r.total_garnishments for r in rows), Decimal("0")))),
        "at_social_security_wage_base": sum(1 for r in rows if r.ytd_social_security_wages >= base),
        "limit_capped": {
            "elective_deferral": flag_counts.get(Flag.DEFERRAL_LIMIT_CAPPED.value, 0),
            "hsa": flag_counts.get(Flag.HSA_LIMIT_CAPPED.value, 0),
            "dependent_care": flag_counts.get(Flag.DEPENDENT_CARE_LIMIT_CAPPED.value, 0),
            "garnishment": flag_counts.get(Flag.GARNISHMENT_CAPPED.value, 0),
        },
        "flag_counts": dict(sorted(flag_counts.items())),
        "unbalanced_paystubs": sum(1 for r in rows if not r.balanced),
    }
    return RegisterPage(tax_year=state.engine.tables.tax_year, as_of=utcnow().date(), data=window,
                        pagination=meta, summary=summary)


def _payload_digest(req: RunRequest) -> str:
    body = req.model_dump(mode="json", exclude={"request_id"})
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


@app.post("/api/v1/payroll/run", response_model=RunResponse, tags=["payroll"])
def payroll_run(req: RunRequest, actor: Annotated[str, Depends(require_api_key)]) -> RunResponse:
    digest = _payload_digest(req)
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        if cached["digest"] != digest:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": str(req.request_id)})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    supplemental = req.discretionary_bonus or ZERO
    with state.engine.lock:
        engine = state.engine
        if req.employee_ids:
            unknown = [e for e in req.employee_ids if e not in engine.employees]
            if unknown:
                raise api_error(404, "EMPLOYEE_NOT_FOUND", "Unknown employee ids.", {"unknown": unknown[:20]})
            targets = [engine.employees[e] for e in dict.fromkeys(req.employee_ids)]
            group_ids = {t.pay_group_id for t in targets}
            if len(group_ids) > 1:
                raise api_error(422, "MIXED_PAY_GROUPS", "All employees in a run must share one pay group.",
                                {"pay_groups": sorted(group_ids)})
        else:
            if req.pay_group_id not in engine.groups:
                raise api_error(404, "PAY_GROUP_NOT_FOUND", "Unknown pay group.",
                                {"known": sorted(engine.groups)})
            targets = [e for e in engine.employees.values() if e.pay_group_id == req.pay_group_id]
        if req.department:
            targets = [e for e in targets if e.department.upper() == req.department.upper()]
        if req.pay_basis:
            targets = [e for e in targets if e.pay_basis == req.pay_basis]
        if not targets:
            raise api_error(404, "NO_EMPLOYEES", "No employees match the requested scope.",
                            {"pay_group_id": req.pay_group_id, "department": req.department,
                             "pay_basis": req.pay_basis})
        if len(targets) > settings.max_employees_per_run:
            raise api_error(413, "TOO_MANY_EMPLOYEES",
                            f"At most {settings.max_employees_per_run} employees per run.",
                            {"requested": len(targets), "limit": settings.max_employees_per_run})
        group = engine.groups[targets[0].pay_group_id]
        if req.mode is RunMode.COMMIT:
            already = [e.employee_id for e in targets
                       if (e.employee_id, group.period_end.isoformat()) in engine.committed]
            if already:
                raise api_error(409, "PERIOD_ALREADY_COMMITTED",
                                "This pay period is already committed for one or more employees.",
                                {"period_end": group.period_end.isoformat(), "employees": already[:20]})
        stubs = [engine.calculate(employee, supplemental) for employee in targets]
        if req.mode is RunMode.COMMIT:
            engine.commit(stubs)
    totals = RunTotals(
        employees=len(stubs),
        gross_pay=money(sum((s.earnings.gross_pay for s in stubs), Decimal("0"))),
        total_pretax_deductions=money(sum((s.total_pretax_deductions for s in stubs), Decimal("0"))),
        federal_income_tax=money(sum((s.federal_income_tax for s in stubs), Decimal("0"))),
        supplemental_income_tax=money(sum((s.supplemental_income_tax for s in stubs), Decimal("0"))),
        social_security_tax=money(sum((s.social_security_tax for s in stubs), Decimal("0"))),
        medicare_tax=money(sum((s.medicare_tax for s in stubs), Decimal("0"))),
        additional_medicare_tax=money(sum((s.additional_medicare_tax for s in stubs), Decimal("0"))),
        state_income_tax=money(sum((s.state_income_tax for s in stubs), Decimal("0"))),
        local_income_tax=money(sum((s.local_income_tax for s in stubs), Decimal("0"))),
        total_employee_taxes=money(sum((s.total_employee_taxes for s in stubs), Decimal("0"))),
        total_posttax_deductions=money(sum((s.total_posttax_deductions for s in stubs), Decimal("0"))),
        total_garnishments=money(sum((s.total_garnishments for s in stubs), Decimal("0"))),
        net_pay=money(sum((s.net_pay for s in stubs), Decimal("0"))),
        employer_burden=money(sum((s.employer_cost.total for s in stubs), Decimal("0"))),
        total_cost_of_employment=money(sum((s.total_cost_of_employment for s in stubs), Decimal("0"))))
    sit_by_state: dict[str, Decimal] = defaultdict(lambda: ZERO)
    lit_by_locality: dict[str, Decimal] = defaultdict(lambda: ZERO)
    suta_by_state: dict[str, Decimal] = defaultdict(lambda: ZERO)
    for stub in stubs:
        for line in stub.taxes:
            if line.code.startswith("SIT-"):
                sit_by_state[line.jurisdiction] = money(sit_by_state[line.jurisdiction] + line.amount)
            elif line.code.startswith("LIT-"):
                lit_by_locality[line.jurisdiction] = money(lit_by_locality[line.jurisdiction] + line.amount)
        for code, amount in stub.employer_cost.state_unemployment_detail.items():
            suta_by_state[code] = money(suta_by_state[code] + amount)
    employee_fica = money(totals.social_security_tax + totals.medicare_tax + totals.additional_medicare_tax)
    employer_fica = money(sum((s.employer_cost.social_security + s.employer_cost.medicare for s in stubs),
                              Decimal("0")))
    futa_total = money(sum((s.employer_cost.futa for s in stubs), Decimal("0")))
    fit_total = money(totals.federal_income_tax + totals.supplemental_income_tax)
    deposit = DepositLiability(
        federal_941=money(fit_total + employee_fica + employer_fica), federal_income_tax=fit_total,
        employee_fica=employee_fica, employer_fica=employer_fica, futa=futa_total,
        state_income_tax_by_state=dict(sorted(sit_by_state.items())),
        local_income_tax_by_locality=dict(sorted(lit_by_locality.items())),
        state_unemployment_by_state=dict(sorted(suta_by_state.items())),
        grand_total=money(fit_total + employee_fica + employer_fica + futa_total
                          + sum(sit_by_state.values(), Decimal("0"))
                          + sum(lit_by_locality.values(), Decimal("0"))
                          + sum(suta_by_state.values(), Decimal("0"))))
    run_warnings = sorted({w for stub in stubs for w in stub.warnings})[:25]
    response = RunResponse(
        run_id=f"PR-{uuid.uuid4().hex[:12].upper()}", request_id=req.request_id, idempotent_replay=False,
        mode=req.mode, calculated_at=utcnow(),
        pay_period={"pay_group_id": group.pay_group_id, "frequency": group.frequency,
                    "period_start": group.period_start.isoformat(), "period_end": group.period_end.isoformat(),
                    "pay_date": group.pay_date.isoformat(), "periods_per_year": group.periods_per_year,
                    "workweeks_in_period": group.workweeks_in_period, "period_number": group.period_number},
        paystubs=stubs, totals=totals, deposit_liability=deposit,
        committed_period=CommitInfo(committed=req.mode is RunMode.COMMIT, period_end=group.period_end,
                                    employees_committed=len(stubs) if req.mode is RunMode.COMMIT else 0,
                                    accumulators_advanced=req.mode is RunMode.COMMIT),
        warnings=run_warnings)
    state.idempotency.put(str(req.request_id), {"digest": digest, "response": response})
    logger.info("payroll run %s mode=%s group=%s employees=%d gross=%s net=%s employer=%s actor=%s",
                response.run_id, req.mode.value, group.pay_group_id, len(stubs), totals.gross_pay,
                totals.net_pay, totals.employer_burden, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
