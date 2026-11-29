"""
app.py -- Employee Expense Policy Compliance
============================================

FastAPI + Pydantic v2 rule engine that audits employee expense reports
against a travel and expense (T&E) policy before reimbursement.

* **Per-line rules.** Receipt threshold, blocked merchant category codes,
  nightly lodging caps by city, M&IE per diem with the 75 % first/last-day
  rule, client-meal cap per attendee, cabin class by flight duration and
  grade, advance booking, the mileage rate, trip-window dates, weekend
  spend, future-dated and late-submitted lines, and round amounts.
* **Cross-line and history rules.** Exact duplicates (same employee, against
  every previously submitted report), shared-meal double claims across
  colleagues, split transactions that dodge the receipt threshold, and
  repeated "threshold hugging" just under the receipt limit over 90 days.
* **Approval chain.** Self-approval, approval by a subordinate, unknown
  approvers and inactive employees.
* **Decision.** Every line ends approved, reduced, held or rejected, with a
  reimbursable amount. The report gets a decision (APPROVE,
  APPROVE_WITH_WARNINGS, APPROVE_PARTIAL, RETURN_TO_EMPLOYEE or
  REJECT_ESCALATE), a 0 to 100 risk score and a finance-review flag.

Endpoints
---------
GET  /api/v1/expenses/violations   Audited reports with violations, filters and totals.
POST /api/v1/expenses/audit        Audit a new report (PREVIEW, or SUBMIT to record it).
GET  /health                       Liveness and readiness.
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
from datetime import date, datetime, timedelta, timezone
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
DEV_API_KEY = "dev-expense-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``EXPENSE_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="EXPENSE_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set EXPENSE_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Employee Expense Policy Compliance"
    dataset_path: Path = BASE_DIR / "expense_reports.json"
    finance_review_amount_usd: Decimal = Field(default=Decimal("5000.00"), gt=0)
    finance_review_risk_score: int = Field(default=50, ge=1, le=100)
    hugging_band_fraction: float = Field(default=0.9, gt=0.5, lt=1)
    hugging_min_occurrences: int = Field(default=3, ge=2)
    hugging_lookback_days: int = Field(default=90, ge=7)
    ground_transport_trip_slack_days: int = Field(default=1, ge=0, le=3)


settings = Settings()
logger = configure_logging("expense")

CATEGORIES = ("AIRFARE", "LODGING", "MEALS_TRAVEL", "MEALS_CLIENT", "GROUND_TRANSPORT", "MILEAGE", "CONFERENCE",
              "OFFICE_SUPPLIES", "SOFTWARE", "PHONE_INTERNET", "OTHER")
TRAVEL_CATEGORIES = {"AIRFARE", "LODGING", "MEALS_TRAVEL", "GROUND_TRANSPORT", "CONFERENCE"}
GRADE_ORDER = ["IC1", "IC2", "IC3", "IC4", "IC5", "M1", "M2", "M3", "D1", "VP"]
CABIN_MULTIPLIER = {"ECONOMY": Decimal("1.0"), "PREMIUM_ECONOMY": Decimal("1.6"), "BUSINESS": Decimal("3.0"),
                    "FIRST": Decimal("5.0")}
FINANCE_APPROVER = "EMP-FINANCE"


# =========================================================================== #
# Models                                                                      #
# =========================================================================== #
class PolicyCity(StrictModel):
    city: str
    country: str = Field(pattern=r"^[A-Z]{2}$")
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    domestic: bool
    lodging_cap_usd: Decimal = Field(gt=0)
    mie_usd: Decimal = Field(gt=0)


class Policy(StrictModel):
    receipt_threshold_usd: Decimal = Field(gt=0)
    submission_window_days: int = Field(ge=1, le=365)
    mileage_rate_usd_per_mile: Decimal = Field(gt=0, le=5)
    client_meal_cap_per_attendee_usd: Decimal = Field(gt=0)
    first_last_day_mie_fraction: float = Field(gt=0, le=1)
    lodging_tolerance_pct: float = Field(ge=0, le=100)
    premium_economy_min_hours: float = Field(ge=0)
    business_min_hours: float = Field(ge=0)
    business_min_grade: str
    business_min_hours_any_grade: float = Field(ge=0)
    advance_booking_days_domestic: int = Field(ge=0)
    advance_booking_days_international: int = Field(ge=0)
    blocked_mcc: dict[str, str]
    cities: list[PolicyCity] = Field(min_length=1)


class Employee(StrictModel):
    employee_id: str
    name: str
    grade: Literal["IC1", "IC2", "IC3", "IC4", "IC5", "M1", "M2", "M3", "D1", "VP"]
    department: str
    cost_center: str
    home_city: str
    manager_id: str | None
    active: bool


class Trip(StrictModel):
    destination: str = Field(min_length=2, max_length=80)
    start_date: date
    end_date: date
    purpose: str = Field(min_length=2, max_length=200)

    @model_validator(mode="after")
    def _order(self) -> "Trip":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if (self.end_date - self.start_date).days > 90:
            raise ValueError("trips longer than 90 days must be filed as relocation or assignment expenses")
        return self


class ExpenseLine(StrictModel):
    line_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    date: date
    category: Literal["AIRFARE", "LODGING", "MEALS_TRAVEL", "MEALS_CLIENT", "GROUND_TRANSPORT", "MILEAGE",
                      "CONFERENCE", "OFFICE_SUPPLIES", "SOFTWARE", "PHONE_INTERNET", "OTHER"]
    merchant: str = Field(min_length=1, max_length=120)
    mcc: str = Field(pattern=r"^\d{4}$", description="ISO 18245 merchant category code")
    amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    receipt_attached: bool
    payment_method: Literal["CORPORATE_CARD", "PERSONAL"]
    description: str = Field(default="", max_length=300)
    attendees: int | None = Field(default=None, ge=1, le=200)
    nights: int | None = Field(default=None, ge=1, le=90)
    cabin: Literal["ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST"] | None = None
    flight_hours: float | None = Field(default=None, gt=0, le=30)
    booked_days_ahead: int | None = Field(default=None, ge=0, le=365)
    miles: float | None = Field(default=None, gt=0, le=2000)

    @model_validator(mode="after")
    def _category_fields(self) -> "ExpenseLine":
        required = {"LODGING": ("nights",), "MILEAGE": ("miles",), "MEALS_CLIENT": ("attendees",),
                    "AIRFARE": ("cabin", "flight_hours", "booked_days_ahead")}.get(self.category, ())
        missing = [f for f in required if getattr(self, f) is None]
        if missing:
            raise ValueError(f"{self.category} lines require: {', '.join(missing)}")
        return self


class ReportIn(StrictModel):
    report_id: str = Field(pattern=r"^EXP-[A-Z0-9-]{3,30}$")
    employee_id: str = Field(min_length=3, max_length=20)
    approver_id: str = Field(min_length=3, max_length=20)
    submitted_at: datetime
    purpose: str = Field(min_length=2, max_length=200)
    trip: Trip | None = None
    lines: list[ExpenseLine] = Field(min_length=1, max_length=200)

    @field_validator("submitted_at")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "submitted_at")  # type: ignore[return-value]

    @model_validator(mode="after")
    def _unique_lines(self) -> "ReportIn":
        ids = [l.line_id for l in self.lines]
        if len(ids) != len(set(ids)):
            raise ValueError("line_id values must be unique within a report")
        return self


class StoredReport(ReportIn):
    synthetic_violations: list[dict[str, Any]] = Field(default_factory=list)


class Severity(str, Enum):
    INFO = "INFO"
    WARN = "WARN"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


SEVERITY_RANK = {Severity.INFO: 0, Severity.WARN: 1, Severity.HIGH: 2, Severity.CRITICAL: 3}
SEVERITY_WEIGHT = {Severity.INFO: 2, Severity.WARN: 8, Severity.HIGH: 20, Severity.CRITICAL: 40}


class Violation(BaseModel):
    code: str
    severity: Severity
    line_id: str | None
    message: str
    amount_disallowed_usd: Decimal
    related: list[str] = Field(default_factory=list, description="Other line or report ids involved")


class LineResult(BaseModel):
    line_id: str
    date: date
    category: str
    merchant: str
    amount: Decimal
    currency: str
    amount_usd: Decimal
    reimbursable_usd: Decimal
    disallowed_usd: Decimal
    held_usd: Decimal
    status: Literal["APPROVED", "REDUCED", "HELD", "REJECTED"]
    violation_codes: list[str]


Decision = Literal["APPROVE", "APPROVE_WITH_WARNINGS", "APPROVE_PARTIAL", "RETURN_TO_EMPLOYEE", "REJECT_ESCALATE"]


class ReportAudit(BaseModel):
    report_id: str
    employee_id: str
    employee_name: str
    department: str
    grade: str
    approver_id: str
    submitted_at: datetime
    purpose: str
    trip: Trip | None
    decision: Decision
    risk_score: int
    requires_finance_review: bool
    claimed_usd: Decimal
    reimbursable_usd: Decimal
    disallowed_usd: Decimal
    held_usd: Decimal
    taxable_if_paid_usd: Decimal
    max_severity: Severity | None
    violations: list[Violation]
    lines: list[LineResult]


class ReportSummaryView(BaseModel):
    report_id: str
    employee_id: str
    employee_name: str
    department: str
    submitted_at: datetime
    decision: Decision
    risk_score: int
    requires_finance_review: bool
    claimed_usd: Decimal
    reimbursable_usd: Decimal
    disallowed_usd: Decimal
    held_usd: Decimal
    max_severity: Severity | None
    violations: list[Violation]
    lines: list[LineResult] | None = None


class ViolationPage(BaseModel):
    data: list[ReportSummaryView]
    pagination: PageMeta
    summary: dict[str, Any]


class AuditRequest(StrictModel):
    idempotency_key: uuid.UUID
    mode: Literal["PREVIEW", "SUBMIT"] = "PREVIEW"
    report: ReportIn


class AuditResponse(BaseModel):
    idempotency_key: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    audit: ReportAudit


# =========================================================================== #
# Rule engine                                                                 #
# =========================================================================== #
def normalise_merchant(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


class LineWork:
    """Mutable per-line accumulator used while rules run."""

    def __init__(self, line: ExpenseLine, usd: Decimal) -> None:
        self.line = line
        self.usd = usd
        self.disallowed = Decimal("0")
        self.held = False
        self.codes: list[str] = []

    def disallow(self, amount: Decimal) -> Decimal:
        room = self.usd - self.disallowed
        take = max(Decimal("0"), min(room, amount))
        self.disallowed += take
        return take


class Auditor:
    def __init__(self, policy: Policy, fx: dict[str, Decimal], employees: list[Employee]) -> None:
        self.policy = policy
        self.fx = fx
        self.employees = {e.employee_id: e for e in employees}
        self.cities = {c.city.lower(): c for c in policy.cities}
        self.lock = threading.RLock()
        self.reports: dict[str, StoredReport | ReportIn] = {}
        self.audits: dict[str, ReportAudit] = {}
        # (merchant, date, currency, amount) -> [(report_id, line_id, employee_id)]
        self.line_index: dict[tuple[str, date, str, Decimal], list[tuple[str, str, str]]] = defaultdict(list)
        self.hugging: dict[str, list[tuple[date, str]]] = defaultdict(list)

    # ---- helpers -------------------------------------------------------- #
    def to_usd(self, line: ExpenseLine) -> Decimal:
        rate = self.fx.get(line.currency)
        if rate is None:
            raise api_error(422, "UNSUPPORTED_CURRENCY", f"No FX rate for {line.currency}.",
                            {"line_id": line.line_id, "supported": sorted(self.fx)})
        return money(line.amount * rate)

    def city_for(self, report: ReportIn) -> PolicyCity | None:
        if report.trip is None:
            return None
        city = self.cities.get(report.trip.destination.lower())
        if city is None:
            raise api_error(422, "UNKNOWN_CITY", f"No per-diem entry for {report.trip.destination}.",
                            {"known_cities": sorted(c.city for c in self.policy.cities)})
        return city

    def is_hugging(self, w: LineWork) -> bool:
        threshold = self.policy.receipt_threshold_usd
        return (w.line.category != "MILEAGE" and not w.line.receipt_attached
                and threshold * Decimal(str(settings.hugging_band_fraction)) <= w.usd < threshold)

    # ---- main audit ----------------------------------------------------- #
    def audit(self, report: ReportIn, commit: bool) -> ReportAudit:
        p = self.policy
        emp = self.employees.get(report.employee_id)
        if emp is None:
            raise api_error(404, "EMPLOYEE_NOT_FOUND", f"Unknown employee {report.employee_id}.")
        city = self.city_for(report)
        trip = report.trip
        submitted_day = report.submitted_at.date()
        violations: list[Violation] = []
        works = [LineWork(l, self.to_usd(l)) for l in report.lines]
        taxable = Decimal("0")

        def flag(code: str, sev: Severity, w: LineWork | None, msg: str, disallow: Decimal = Decimal("0"),
                 related: list[str] | None = None, hold: bool = False) -> None:
            taken = Decimal("0")
            if w is not None:
                taken = w.disallow(disallow) if disallow > 0 else Decimal("0")
                if hold:
                    w.held = True
                if code not in w.codes:
                    w.codes.append(code)
            violations.append(Violation(code=code, severity=sev, line_id=w.line.line_id if w else None, message=msg,
                                        amount_disallowed_usd=money(taken), related=related or []))

        # Approval chain and employee status.
        if report.approver_id == report.employee_id:
            flag("SELF_APPROVAL", Severity.CRITICAL, None, "The employee is listed as their own approver.")
        elif report.approver_id != FINANCE_APPROVER:
            approver = self.employees.get(report.approver_id)
            if approver is None:
                flag("UNKNOWN_APPROVER", Severity.HIGH, None, f"Approver {report.approver_id} is not in the directory.")
            elif approver.manager_id == emp.employee_id:
                flag("APPROVER_SUBORDINATE", Severity.HIGH, None,
                     f"Approver {approver.employee_id} reports to the claimant.")
            elif not approver.active:
                flag("APPROVER_INACTIVE", Severity.HIGH, None, f"Approver {approver.employee_id} is inactive.")
        if not emp.active:
            flag("EMPLOYEE_INACTIVE", Severity.HIGH, None, "Claimant is not an active employee.")

        threshold = p.receipt_threshold_usd
        domestic = city.domestic if city else True
        for w in works:
            l = w.line
            # Dates.
            if l.date > submitted_day:
                flag("FUTURE_DATED", Severity.CRITICAL, w, f"Expense date {l.date} is after submission.", w.usd)
            reference = trip.end_date if (trip and l.category in TRAVEL_CATEGORIES and l.date <= trip.end_date) else l.date
            age = (submitted_day - reference).days
            if age > p.submission_window_days:
                taxable += w.usd
                flag("LATE_SUBMISSION", Severity.HIGH, w,
                     f"Submitted {age} days after the expense (window {p.submission_window_days}); under an IRS "
                     "accountable plan a late reimbursement is treated as taxable wages.")
            # Merchant category.
            if l.mcc in p.blocked_mcc:
                flag("BLOCKED_MCC", Severity.CRITICAL, w, f"MCC {l.mcc} ({p.blocked_mcc[l.mcc]}) is not reimbursable.",
                     w.usd)
            # Receipts.
            if l.category != "MILEAGE" and w.usd >= threshold and not l.receipt_attached:
                flag("MISSING_RECEIPT", Severity.HIGH, w,
                     f"Receipt required at or above {threshold} USD; line held until one is attached.", hold=True)
            elif l.category != "MILEAGE" and not l.receipt_attached and w.usd >= 50 and l.amount % 10 == 0:
                flag("ROUND_AMOUNT", Severity.INFO, w, "Round amount with no receipt.")
            # Category rules.
            if l.category == "LODGING":
                if city is None:
                    flag("LODGING_WITHOUT_TRIP", Severity.HIGH, w, "Lodging claimed on a report with no trip.", w.usd)
                else:
                    nightly = w.usd / l.nights  # type: ignore[operator]
                    allowed = city.lodging_cap_usd * (1 + Decimal(str(p.lodging_tolerance_pct)) / 100)
                    if nightly > allowed:
                        excess = (nightly - allowed) * l.nights  # type: ignore[operator]
                        sev = Severity.HIGH if nightly > city.lodging_cap_usd * Decimal("1.5") else Severity.WARN
                        flag("OVER_LODGING_CAP", sev, w,
                             f"{money(nightly)} USD/night exceeds the {city.city} cap of {city.lodging_cap_usd} "
                             f"(+{p.lodging_tolerance_pct:g} % tolerance).", money(excess))
                    if trip and not (trip.start_date <= l.date <= trip.end_date + timedelta(days=1)):
                        flag("OUTSIDE_TRIP_DATES", Severity.WARN, w, "Lodging dated outside the trip window.")
            elif l.category == "MEALS_CLIENT":
                cap = p.client_meal_cap_per_attendee_usd * l.attendees  # type: ignore[operator]
                if w.usd > cap:
                    flag("CLIENT_MEAL_PER_PERSON", Severity.WARN, w,
                         f"{money(w.usd / l.attendees)} USD per attendee exceeds the "  # type: ignore[operator]
                         f"{p.client_meal_cap_per_attendee_usd} cap.", w.usd - cap)
                if l.attendees is not None and l.attendees < 2:
                    flag("CLIENT_MEAL_NO_GUESTS", Severity.WARN, w, "Client meal with a single attendee.")
            elif l.category == "AIRFARE":
                hours = l.flight_hours or 0
                senior = GRADE_ORDER.index(emp.grade) >= GRADE_ORDER.index(p.business_min_grade)
                cabin = l.cabin or "ECONOMY"
                allowed_cabin = (cabin == "ECONOMY"
                                 or (cabin == "PREMIUM_ECONOMY" and hours >= p.premium_economy_min_hours)
                                 or (cabin == "BUSINESS" and (hours >= p.business_min_hours_any_grade
                                                              or (hours >= p.business_min_hours and senior))))
                if not allowed_cabin:
                    economy = w.usd / CABIN_MULTIPLIER[cabin]
                    sev = Severity.WARN if cabin == "PREMIUM_ECONOMY" else Severity.HIGH
                    flag("CABIN_CLASS", sev, w, f"{cabin} is not permitted for a {hours:g} h flight at grade {emp.grade}; "
                         "the estimated economy-fare difference is disallowed.", w.usd - economy)
                need = p.advance_booking_days_domestic if domestic else p.advance_booking_days_international
                if (l.booked_days_ahead or 0) < need:
                    flag("LATE_BOOKING", Severity.WARN, w,
                         f"Booked {l.booked_days_ahead} days ahead; policy asks for {need}.")
                if trip is None:
                    flag("AIRFARE_WITHOUT_TRIP", Severity.WARN, w, "Airfare on a report with no trip details.")
            elif l.category == "MILEAGE":
                expected = money(Decimal(str(l.miles)) * p.mileage_rate_usd_per_mile)
                if w.usd > expected + CENT:
                    flag("MILEAGE_RATE_EXCEEDED", Severity.WARN, w,
                         f"{l.miles:g} miles at {p.mileage_rate_usd_per_mile} USD/mile = {expected} USD.",
                         w.usd - expected)
            elif l.category == "MEALS_TRAVEL" and trip is None:
                flag("MEALS_WITHOUT_TRIP", Severity.HIGH, w, "Per-diem meals claimed without a trip.", w.usd)
            if l.category == "GROUND_TRANSPORT" and trip:
                slack = timedelta(days=settings.ground_transport_trip_slack_days)
                if not (trip.start_date - slack <= l.date <= trip.end_date + slack):
                    flag("OUTSIDE_TRIP_DATES", Severity.WARN, w, "Ground transport outside the trip window.")
            # Weekend spend on non-travel business.
            in_trip = trip is not None and trip.start_date <= l.date <= trip.end_date
            if (l.date.weekday() >= 5 and not in_trip
                    and l.category in ("MEALS_CLIENT", "OFFICE_SUPPLIES", "GROUND_TRANSPORT", "MILEAGE")):
                flag("WEEKEND_NON_TRAVEL", Severity.WARN, w, f"{l.category} on a {l.date.strftime('%A')} outside travel;"
                     " needs a business justification.")

        # Per-diem meals by day.
        if trip and city:
            per_day: dict[date, list[LineWork]] = defaultdict(list)
            for w in works:
                if w.line.category == "MEALS_TRAVEL":
                    if not (trip.start_date <= w.line.date <= trip.end_date):
                        flag("OUTSIDE_TRIP_DATES", Severity.WARN, w, "Travel meal dated outside the trip; treated as "
                             "personal.", w.usd)
                    else:
                        per_day[w.line.date].append(w)
            for day, group in sorted(per_day.items()):
                frac = Decimal(str(p.first_last_day_mie_fraction)) if day in (trip.start_date, trip.end_date) and \
                    trip.start_date != trip.end_date else Decimal("1")
                allowance = money(city.mie_usd * frac)
                spent = sum((g.usd - g.disallowed for g in group), Decimal("0"))
                if spent > allowance:
                    excess = spent - allowance
                    biggest = max(group, key=lambda g: g.usd)
                    remaining = excess - min(excess, biggest.usd - biggest.disallowed)
                    flag("MIE_EXCEEDED", Severity.WARN, biggest,
                         f"Meals on {day} total {money(spent)} USD against an M&IE allowance of {allowance} "
                         f"({city.city}{', first/last day' if frac < 1 else ''}).", excess,
                         related=[g.line.line_id for g in group if g is not biggest])
                    for g in sorted(group, key=lambda g: -g.usd):
                        if remaining <= 0 or g is biggest:
                            continue
                        remaining -= g.disallow(remaining)

        # Duplicates (history and within report).
        seen_here: dict[tuple[str, date, str, Decimal], str] = {}
        for w in works:
            l = w.line
            key = (normalise_merchant(l.merchant), l.date, l.currency, l.amount)
            if key in seen_here:
                flag("DUPLICATE", Severity.CRITICAL, w, "Identical line appears earlier in this report.", w.usd,
                     related=[seen_here[key]])
                continue
            seen_here[key] = l.line_id
            prior = [x for x in self.line_index.get(key, []) if x[0] != report.report_id]
            same = [x for x in prior if x[2] == emp.employee_id]
            other = [x for x in prior if x[2] != emp.employee_id]
            if same:
                flag("DUPLICATE", Severity.CRITICAL, w, f"Already claimed in {same[0][0]} ({same[0][1]}).", w.usd,
                     related=[f"{x[0]}:{x[1]}" for x in same])
            elif other and l.category not in ("SOFTWARE", "PHONE_INTERNET", "MILEAGE"):
                flag("SHARED_MEAL_DUPLICATE" if l.category.startswith("MEALS") else "CROSS_EMPLOYEE_DUPLICATE",
                     Severity.HIGH, w, f"Same merchant, date and amount already claimed by {other[0][2]} in {other[0][0]}.",
                     w.usd, related=[f"{x[0]}:{x[1]}" for x in other])

        # Split transactions within the report.
        groups: dict[tuple[str, date], list[LineWork]] = defaultdict(list)
        for w in works:
            if w.line.category not in ("MEALS_TRAVEL", "LODGING", "MILEAGE") and "DUPLICATE" not in w.codes:
                groups[(normalise_merchant(w.line.merchant), w.line.date)].append(w)
        for (_, day), group in groups.items():
            if len(group) < 2 or any(g.usd >= threshold for g in group):
                continue
            total = sum((g.usd for g in group), Decimal("0"))
            if total >= threshold:
                missing = not all(g.line.receipt_attached for g in group)
                for g in group:
                    flag("SPLIT_TRANSACTION", Severity.HIGH, g,
                         f"{len(group)} charges at {g.line.merchant} on {day} total {money(total)} USD, each under the "
                         f"{threshold} receipt threshold.", related=[x.line.line_id for x in group if x is not g],
                         hold=missing)

        # Threshold hugging across 90 days.
        hug_lines = [w for w in works if self.is_hugging(w)]
        if hug_lines:
            window_start = min(w.line.date for w in hug_lines) - timedelta(days=settings.hugging_lookback_days)
            history = [h for h in self.hugging.get(emp.employee_id, []) if h[0] >= window_start
                       and not h[1].startswith(report.report_id + ":")]
            occurrences = len(history) + len(hug_lines)
            if occurrences >= settings.hugging_min_occurrences:
                for w in hug_lines:
                    if "THRESHOLD_HUGGING" not in w.codes:
                        w.codes.append("THRESHOLD_HUGGING")
                flag("THRESHOLD_HUGGING", Severity.WARN, None,
                     f"{occurrences} unreceipted charges between {money(threshold * Decimal(str(settings.hugging_band_fraction)))}"
                     f" and {threshold} USD within {settings.hugging_lookback_days} days.",
                     related=[w.line.line_id for w in hug_lines] + [h[1] for h in history][:10])

        # Roll up.
        results = []
        claimed = disallowed = held = Decimal("0")
        for w in works:
            held_amt = (w.usd - w.disallowed) if w.held else Decimal("0")
            reimb = w.usd - w.disallowed - held_amt
            if w.disallowed >= w.usd:
                status = "REJECTED"
            elif w.held:
                status = "HELD"
            elif w.disallowed > 0:
                status = "REDUCED"
            else:
                status = "APPROVED"
            claimed += w.usd
            disallowed += w.disallowed
            held += held_amt
            results.append(LineResult(line_id=w.line.line_id, date=w.line.date, category=w.line.category,
                                      merchant=w.line.merchant, amount=w.line.amount, currency=w.line.currency,
                                      amount_usd=w.usd, reimbursable_usd=money(reimb), disallowed_usd=money(w.disallowed),
                                      held_usd=money(held_amt), status=status, violation_codes=w.codes))
        max_sev = max((v.severity for v in violations), key=lambda s: SEVERITY_RANK[s], default=None)
        risk = min(100, sum(SEVERITY_WEIGHT[v.severity] for v in violations)
                   + (10 if claimed > settings.finance_review_amount_usd else 0))
        if max_sev == Severity.CRITICAL:
            decision = "REJECT_ESCALATE"
        elif held > 0:
            decision = "RETURN_TO_EMPLOYEE"
        elif disallowed > 0:
            decision = "APPROVE_PARTIAL"
        elif max_sev in (Severity.WARN, Severity.HIGH):
            decision = "APPROVE_WITH_WARNINGS"
        else:
            decision = "APPROVE"
        chain_issue = any(v.code in ("SELF_APPROVAL", "APPROVER_SUBORDINATE", "UNKNOWN_APPROVER", "APPROVER_INACTIVE")
                          for v in violations)
        audit = ReportAudit(
            report_id=report.report_id, employee_id=emp.employee_id, employee_name=emp.name,
            department=emp.department, grade=emp.grade, approver_id=report.approver_id,
            submitted_at=report.submitted_at, purpose=report.purpose, trip=trip, decision=decision, risk_score=risk,
            requires_finance_review=(claimed > settings.finance_review_amount_usd
                                     or risk >= settings.finance_review_risk_score or chain_issue),
            claimed_usd=money(claimed), reimbursable_usd=money(claimed - disallowed - held),
            disallowed_usd=money(disallowed), held_usd=money(held), taxable_if_paid_usd=money(taxable),
            max_severity=max_sev, violations=violations, lines=results)
        if commit:
            self.commit(report, audit, works)
        return audit

    def commit(self, report: ReportIn, audit: ReportAudit, works: list[LineWork]) -> None:
        self.reports[report.report_id] = report
        self.audits[report.report_id] = audit
        for w in works:
            l = w.line
            self.line_index[(normalise_merchant(l.merchant), l.date, l.currency, l.amount)].append(
                (report.report_id, l.line_id, report.employee_id))
            if self.is_hugging(w):
                self.hugging[report.employee_id].append((l.date, f"{report.report_id}:{l.line_id}"))


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    auditor: Auditor
    idempotency: IdempotencyCache
    started_at: datetime
    metadata: dict[str, Any]


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    try:
        policy = Policy.model_validate(raw["policy"])
        fx = {k: Decimal(str(v)) for k, v in raw["fx_rates"].items()}
    except (KeyError, ValidationError) as exc:
        raise RuntimeError(f"Invalid policy section in {settings.dataset_path}: {exc}") from exc
    auditor = Auditor(policy, fx, parse_rows(Employee, raw, "employees"))
    reports = sorted(parse_rows(StoredReport, raw, "reports"), key=lambda r: (r.submitted_at, r.report_id))
    for r in reports:
        if r.report_id in auditor.reports:
            raise RuntimeError(f"duplicate report {r.report_id}")
        auditor.audit(r, commit=True)
    state.auditor = auditor
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    state.metadata = raw.get("metadata", {})
    flagged = sum(1 for a in auditor.audits.values() if a.violations)
    logger.info("Audited %d reports at boot (%d with violations)", len(auditor.audits), flagged)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    a = state.auditor
    return {"status": "ok", "version": settings.app_version, "reports": len(a.reports), "employees": len(a.employees),
            "cities": len(a.cities), "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/expenses/violations", response_model=ViolationPage, tags=["expenses"])
def list_violations(
    _: Annotated[str, Depends(require_api_key)],
    employee_id: Annotated[str | None, Query(max_length=20)] = None,
    department: Annotated[str | None, Query(max_length=60)] = None,
    decision: Annotated[list[Literal["APPROVE", "APPROVE_WITH_WARNINGS", "APPROVE_PARTIAL", "RETURN_TO_EMPLOYEE",
                                     "REJECT_ESCALATE"]] | None, Query()] = None,
    code: Annotated[list[str] | None, Query(description="Violation codes (any match)")] = None,
    min_severity: Annotated[Severity, Query()] = Severity.WARN,
    submitted_from: Annotated[date | None, Query()] = None,
    submitted_to: Annotated[date | None, Query()] = None,
    min_risk: Annotated[int | None, Query(ge=0, le=100)] = None,
    finance_review_only: Annotated[bool, Query()] = False,
    include_lines: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["risk", "disallowed", "claimed", "submitted_at"], Query()] = "risk",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ViolationPage:
    if submitted_from and submitted_to and submitted_to < submitted_from:
        raise api_error(422, "INVALID_RANGE", "submitted_to must be on or after submitted_from.")
    codes = {c.upper() for c in code} if code else None
    decisions = set(decision) if decision else None
    floor = SEVERITY_RANK[min_severity]
    rows: list[ReportAudit] = []
    with state.auditor.lock:
        audits = list(state.auditor.audits.values())
    for a in audits:
        relevant = [v for v in a.violations if SEVERITY_RANK[v.severity] >= floor]
        if not relevant:
            continue
        if employee_id and a.employee_id != employee_id:
            continue
        if department and a.department.lower() != department.lower():
            continue
        if decisions and a.decision not in decisions:
            continue
        if codes and not any(v.code in codes for v in a.violations):
            continue
        day = a.submitted_at.date()
        if (submitted_from and day < submitted_from) or (submitted_to and day > submitted_to):
            continue
        if min_risk is not None and a.risk_score < min_risk:
            continue
        if finance_review_only and not a.requires_finance_review:
            continue
        rows.append(a)
    keys = {"risk": lambda a: (-a.risk_score, -a.disallowed_usd), "disallowed": lambda a: (-a.disallowed_usd, -a.risk_score),
            "claimed": lambda a: -a.claimed_usd, "submitted_at": lambda a: a.submitted_at}
    rows.sort(key=keys[sort_by], reverse=False)
    if sort_by == "submitted_at":
        rows.reverse()
    by_code: dict[str, int] = defaultdict(int)
    by_emp: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    for a in rows:
        for v in a.violations:
            if SEVERITY_RANK[v.severity] >= floor:
                by_code[v.code] += 1
        by_emp[a.employee_id] += a.disallowed_usd + a.held_usd
    window, meta = paginate(rows, page, page_size)
    data = [ReportSummaryView(
        report_id=a.report_id, employee_id=a.employee_id, employee_name=a.employee_name, department=a.department,
        submitted_at=a.submitted_at, decision=a.decision, risk_score=a.risk_score,
        requires_finance_review=a.requires_finance_review, claimed_usd=a.claimed_usd,
        reimbursable_usd=a.reimbursable_usd, disallowed_usd=a.disallowed_usd, held_usd=a.held_usd,
        max_severity=a.max_severity, violations=a.violations, lines=a.lines if include_lines else None) for a in window]
    return ViolationPage(data=data, pagination=meta, summary={
        "reports_audited": len(audits),
        "reports_matching": len(rows),
        "by_decision": {d: sum(1 for a in rows if a.decision == d) for d in
                        ("APPROVE", "APPROVE_WITH_WARNINGS", "APPROVE_PARTIAL", "RETURN_TO_EMPLOYEE", "REJECT_ESCALATE")},
        "by_violation_code": dict(sorted(by_code.items(), key=lambda kv: -kv[1])),
        "claimed_usd": str(money(sum((a.claimed_usd for a in rows), Decimal("0")))),
        "disallowed_usd": str(money(sum((a.disallowed_usd for a in rows), Decimal("0")))),
        "held_usd": str(money(sum((a.held_usd for a in rows), Decimal("0")))),
        "top_employees_at_risk": [{"employee_id": k, "amount_usd": str(money(v))}
                                  for k, v in sorted(by_emp.items(), key=lambda kv: -kv[1])[:5]],
    })


@app.post("/api/v1/expenses/audit", response_model=AuditResponse, tags=["expenses"])
def audit_report(req: AuditRequest, actor: Annotated[str, Depends(require_api_key)]) -> AuditResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.idempotency_key))
    if cached is not None:
        prior_fp, prior = cached
        if prior_fp != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This idempotency_key was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    if req.report.submitted_at > utcnow() + timedelta(minutes=5):
        raise api_error(422, "SUBMITTED_IN_FUTURE", "submitted_at cannot be in the future.")
    commit = req.mode == "SUBMIT"
    with state.auditor.lock:
        if commit and req.report.report_id in state.auditor.reports:
            raise api_error(409, "REPORT_EXISTS", f"{req.report.report_id} has already been submitted.")
        result = state.auditor.audit(req.report, commit=commit)
    response = AuditResponse(idempotency_key=req.idempotency_key, idempotent_replay=False, mode=req.mode,
                             committed=commit, audit=result)
    state.idempotency.put(str(req.idempotency_key), (fingerprint, response))
    logger.info("audit %s mode=%s decision=%s risk=%d claimed=%s disallowed=%s actor=%s", req.report.report_id,
                req.mode, result.decision, result.risk_score, result.claimed_usd, result.disallowed_usd, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
