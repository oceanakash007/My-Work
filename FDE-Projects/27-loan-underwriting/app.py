"""
app.py -- Consumer Loan & Mortgage Underwriting
===============================================

FastAPI + Pydantic v2 underwriting and pricing engine for a four-program
consumer lending shop: two first-lien fixed-rate mortgage programs, an auto
loan secured by the vehicle and an unsecured personal installment loan.

* **Qualifying income.** Each income type is developed the way the agency
  selling guides develop it: salaried base at face value, variable (hourly,
  overtime, bonus, commission) income averaged over the documented history,
  self-employment income as the two-year average of net income plus the
  non-cash add-backs (depreciation, depletion, amortisation, business use of
  home) with the lower year used when income is declining, rental income at
  gross rents less the vacancy factor, and fixed retirement income at face
  value once continuance is documented.  A caller may post the component
  breakdown; otherwise the file's already-averaged monthly figure is used and
  the documentation requirement is stipulated.

* **Capacity.** Total monthly obligations, the housing expense (PITIA =
  principal, interest, taxes, insurance, mortgage insurance and association
  dues), the front-end and back-end debt-to-income ratios, reserves expressed
  in months of PITIA, and residual income after tax, debt and maintenance.

* **Collateral.** LTV on the lesser of price and appraised value, CLTV with
  subordinate liens, HCLTV with undrawn lines, the program's maximum LTV by
  occupancy and purpose, and mortgage-insurance coverage by LTV band above the
  80 % threshold.

* **Ability to repay and QM.** The eight ability-to-repay factors of
  12 CFR 1026.43(c)(2), the price-based General QM threshold of
  1026.43(e)(2)(vi) (APR over the average prime offer rate by more than the
  tiered spread) and the points-and-fees cap of 1026.43(e)(3) with the bona
  fide discount point exclusion of 1026.32(b)(1)(i)(E).  Every threshold is a
  configurable setting and every figure here is illustrative.

* **Pricing.** Base rate by program and credit-score band plus loan-level
  price adjustments by score and LTV band, cash-out, second-home and
  investment adjustments, less discount points, converted to rate at the sheet
  factor and rounded up to the next eighth for mortgages.  The APR is solved
  by the actuarial method of 12 CFR 1026.22 over the amount financed.

* **Decision.** APPROVE, APPROVE_WITH_CONDITIONS, COUNTER_OFFER, REFER or
  DECLINE, with ECOA (Regulation B, 12 CFR 1002.9) principal reason codes, a
  stipulation list, policy exceptions and the largest loan amount that fits
  the policy DTI and LTV limits.  No protected-class attribute is on file, read
  or inferred anywhere in the engine.

Endpoints
---------
GET  /api/v1/applications/pipeline   Underwriting pipeline with ratios, findings and status.
POST /api/v1/underwriting/decision   Underwrite one application (dry run or commit).
GET  /health                         Liveness and readiness.
"""

from decimal import ROUND_CEILING, ROUND_FLOOR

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
from datetime import date, datetime, timedelta, timezone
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
DEV_API_KEY = "dev-loan-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``LOAN_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="LOAN_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set LOAN_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Consumer Loan & Mortgage Underwriting"
    dataset_path: Path = BASE_DIR / "loan_applications.json"

    # --- qualifying income (stability factors; 1.0 = face value) -----------
    income_factor_salaried: Decimal = Field(default=Decimal("1.00"), gt=0, le=2)
    income_factor_hourly_variable: Decimal = Field(default=Decimal("1.00"), gt=0, le=2)
    income_factor_self_employed: Decimal = Field(default=Decimal("1.00"), gt=0, le=2)
    income_factor_retirement_fixed: Decimal = Field(default=Decimal("1.00"), gt=0, le=2)
    rental_vacancy_factor_pct: Decimal = Field(default=Decimal("25.0"), ge=0, le=100)
    variable_income_months_required: int = Field(default=24, ge=1, le=60)
    other_income_continuance_months: int = Field(default=36, ge=1, le=120)

    # --- documentation and data quality -----------------------------------
    document_validity_days: int = Field(default=120, ge=30, le=400)
    duplicate_window_days: int = Field(default=60, ge=1, le=365)
    appraisal_variance_tolerance_pct: Decimal = Field(default=Decimal("10.0"), gt=0, le=100)
    down_payment_tolerance: Decimal = Field(default=Decimal("100.00"), ge=0)
    undisclosed_debt_min_delta: Decimal = Field(default=Decimal("100.00"), ge=0)
    undisclosed_debt_delta_pct: Decimal = Field(default=Decimal("15.0"), gt=0, le=100)

    # --- capacity and reserves --------------------------------------------
    effective_tax_rate_pct: Decimal = Field(default=Decimal("22.0"), ge=0, lt=100)
    maintenance_utilities_monthly: Decimal = Field(default=Decimal("250.00"), ge=0)
    residual_income_floor: Decimal = Field(default=Decimal("0.00"), ge=0)
    payment_shock_ratio: Decimal = Field(default=Decimal("2.0"), gt=1, le=10)

    # --- collateral and mortgage insurance --------------------------------
    mi_coverage_pct_to_85: Decimal = Field(default=Decimal("12.0"), ge=0, le=100)
    mi_coverage_pct_to_90: Decimal = Field(default=Decimal("25.0"), ge=0, le=100)
    mi_coverage_pct_to_95: Decimal = Field(default=Decimal("30.0"), ge=0, le=100)
    mi_coverage_pct_above_95: Decimal = Field(default=Decimal("35.0"), ge=0, le=100)
    vehicle_gap_ltv_pct: Decimal = Field(default=Decimal("100.0"), gt=0, le=200)

    # --- pricing adjustment triggers --------------------------------------
    auto_ltv_adjust_tier1_pct: Decimal = Field(default=Decimal("100.0"), gt=0, le=200)
    auto_ltv_adjust_tier2_pct: Decimal = Field(default=Decimal("120.0"), gt=0, le=200)
    auto_long_term_months: int = Field(default=72, ge=12, le=120)
    personal_long_term_months: int = Field(default=48, ge=12, le=120)
    bona_fide_discount_points_max: Decimal = Field(default=Decimal("2.0"), ge=0, le=5)
    bona_fide_point_apor_spread_pct: Decimal = Field(default=Decimal("1.0"), ge=0, le=5)
    apor_override_pct: Decimal | None = Field(default=None, gt=0, le=25)

    # --- General QM, 12 CFR 1026.43(e) (illustrative, annually adjusted) --
    qm_price_spread_pct: Decimal = Field(default=Decimal("2.25"), gt=0, le=10)
    qm_price_spread_small_pct: Decimal = Field(default=Decimal("3.50"), gt=0, le=10)
    qm_price_spread_very_small_pct: Decimal = Field(default=Decimal("6.50"), gt=0, le=12)
    qm_small_loan_amount: Decimal = Field(default=Decimal("110260.00"), gt=0)
    qm_very_small_loan_amount: Decimal = Field(default=Decimal("66156.00"), gt=0)
    qm_points_fees_tier1_amount: Decimal = Field(default=Decimal("130461.00"), gt=0)
    qm_points_fees_tier1_pct: Decimal = Field(default=Decimal("3.0"), gt=0, le=20)
    qm_points_fees_tier2_amount: Decimal = Field(default=Decimal("78277.00"), gt=0)
    qm_points_fees_tier2_flat: Decimal = Field(default=Decimal("3914.00"), gt=0)
    qm_points_fees_tier3_amount: Decimal = Field(default=Decimal("26092.00"), gt=0)
    qm_points_fees_tier3_pct: Decimal = Field(default=Decimal("5.0"), gt=0, le=20)
    qm_points_fees_tier4_amount: Decimal = Field(default=Decimal("16308.00"), gt=0)
    qm_points_fees_tier4_flat: Decimal = Field(default=Decimal("1305.00"), gt=0)
    qm_points_fees_floor_pct: Decimal = Field(default=Decimal("8.0"), gt=0, le=20)
    qm_max_term_months: int = Field(default=360, ge=120, le=600)

    # --- counteroffer and notices -----------------------------------------
    counteroffer_min_fraction: Decimal = Field(default=Decimal("0.50"), gt=0, lt=1)
    counteroffer_increment: int = Field(default=100, ge=1, le=10_000)
    adverse_action_days: int = Field(default=30, ge=1, le=90)
    aging_alert_days: int = Field(default=30, ge=1, le=365)


settings = Settings()
logger = configure_logging("loan")

ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")
BPS = Decimal("0.01")
RATE_Q = Decimal("0.001")
MONTHS_PER_YEAR = Decimal("12")
DAYS_PER_MONTH = Decimal("30.44")
MORTGAGE_PRODUCTS = ("MORTGAGE_30Y", "MORTGAGE_15Y")

# Regulation B (12 CFR 1002.9) principal-reason statements, worded after the
# sample reasons in the model Form C-1 of appendix C to part 1002.
ECOA_REASONS: dict[str, str] = {
    "CREDIT_SCORE_BELOW_MINIMUM": "Credit score does not meet the minimum required for this program",
    "DELINQUENT_PAST_OR_PRESENT_CREDIT_OBLIGATIONS": "Delinquent past or present credit obligations with others",
    "BANKRUPTCY": "Bankruptcy",
    "EXCESSIVE_OBLIGATIONS_IN_RELATION_TO_INCOME": "Excessive obligations in relation to income",
    "INSUFFICIENT_INCOME_FOR_AMOUNT_OF_CREDIT_REQUESTED": "Income insufficient for the amount of credit requested",
    "VALUE_OR_TYPE_OF_COLLATERAL_NOT_SUFFICIENT": "Value or type of collateral not sufficient",
    "INSUFFICIENT_LENGTH_OF_EMPLOYMENT": "Length of employment",
    "TEMPORARY_OR_IRREGULAR_EMPLOYMENT": "Temporary or irregular employment",
    "UNABLE_TO_VERIFY_INCOME": "Unable to verify income",
    "UNABLE_TO_VERIFY_CREDIT_REFERENCES": "Unable to verify credit references",
    "NO_CREDIT_FILE": "No credit file",
    "INSUFFICIENT_CASH_FOR_DOWN_PAYMENT_AND_CLOSING": "Insufficient cash (down payment and closing costs)",
    "LOAN_AMOUNT_OUTSIDE_PROGRAM_LIMITS": "Amount of credit requested is outside the limits of this program",
    "CREDIT_APPLICATION_INCOMPLETE": "Credit application incomplete",
}

# The eight ability-to-repay factors of 12 CFR 1026.43(c)(2).
ATR_FACTORS = ("current_or_expected_income_or_assets", "current_employment_status",
               "monthly_payment_on_covered_transaction", "monthly_payment_on_simultaneous_loans",
               "monthly_payment_for_mortgage_related_obligations", "current_debt_alimony_child_support",
               "monthly_debt_to_income_or_residual_income", "credit_history")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Product(StrictModel):
    product: str
    description: str
    secured_by: Literal["PROPERTY", "VEHICLE", "NONE"]
    allowed_terms_months: list[int] = Field(min_length=1)
    min_amount: Decimal = Field(gt=0)
    max_amount: Decimal = Field(gt=0)
    min_credit_score: int = Field(ge=300, le=850)
    max_front_dti_pct: Decimal | None = Field(default=None, gt=0, le=100)
    max_back_dti_pct: Decimal = Field(gt=0, le=100)
    max_ltv_pct: Decimal | None = Field(default=None, gt=0, le=200)
    max_cltv_pct: Decimal | None = Field(default=None, gt=0, le=200)
    cash_out_max_ltv_pct: Decimal | None = Field(default=None, gt=0, le=200)
    occupancy_max_ltv_pct: dict[str, Decimal]
    reserves_months_required: Decimal = Field(ge=0, le=60)
    occupancy_reserves_months: dict[str, Decimal]
    requires_verified_income: bool
    stated_income_max_amount: Decimal | None = Field(default=None, gt=0)
    bankruptcy_wait_months_ch7: int = Field(ge=0, le=240)
    bankruptcy_wait_months_ch13: int = Field(ge=0, le=240)
    max_lates_30d_12m: int = Field(ge=0, le=24)
    max_lates_90d_24m: int = Field(ge=0, le=24)
    min_employment_months: int = Field(ge=0, le=240)
    min_self_employed_months: int = Field(ge=0, le=240)

    @model_validator(mode="after")
    def _amounts(self) -> "Product":
        if self.max_amount < self.min_amount:
            raise ValueError("max_amount below min_amount")
        return self


class ScoreBand(StrictModel):
    band: str
    min_score: int = Field(ge=300, le=850)
    max_score: int = Field(ge=300, le=850)


class LtvBand(StrictModel):
    band: str
    max_ltv_pct: Decimal = Field(gt=0)


class RateSheet(StrictModel):
    effective_date: date
    illustrative: bool
    points_to_rate_factor: Decimal = Field(gt=0, le=1)
    mortgage_rate_rounding: Decimal = Field(gt=0, le=1)
    score_bands: list[ScoreBand] = Field(min_length=1)
    base_rates_pct: dict[str, dict[str, Decimal]]
    mortgage_ltv_bands: list[LtvBand] = Field(min_length=1)
    mortgage_llpa_points: dict[str, list[Decimal]]
    adjustments: dict[str, Decimal]


class PmiBand(StrictModel):
    max_ltv_pct: Decimal = Field(gt=0)
    annual_pct: Decimal = Field(ge=0, le=10)


class Assumptions(StrictModel):
    property_tax_rate_annual_pct: Decimal = Field(ge=0, le=20)
    hazard_insurance_rate_annual_pct: Decimal = Field(ge=0, le=20)
    pmi_threshold_ltv_pct: Decimal = Field(gt=0, le=200)
    pmi_annual_pct_by_ltv: list[PmiBand] = Field(min_length=1)
    note: str


class Bankruptcy(StrictModel):
    chapter: Literal[7, 13]
    filed_on: date
    discharged_on: date | None = None


class ApplicantIncome(StrictModel):
    gross_monthly: Decimal = Field(gt=0)
    type: Literal["SALARIED", "HOURLY_VARIABLE", "SELF_EMPLOYED", "RETIREMENT_FIXED"]
    verification: Literal["VERIFIED", "STATED"]
    verified_on: date | None = None


class Fees(StrictModel):
    origination_fee: Decimal = Field(ge=0)
    discount_points_pct: Decimal = Field(ge=0, le=10)
    other_prepaid_finance_charges: Decimal = Field(ge=0)
    third_party_non_finance_charges: Decimal = Field(ge=0)


class Application(StrictModel):
    application_id: str = Field(pattern=r"^APP-\d{6}$")
    applicant_ref: str = Field(pattern=r"^CUST-[A-Z0-9]{8}$")
    received_at: datetime
    status: Literal["PENDING", "DECISIONED", "FUNDED", "WITHDRAWN"]
    status_changed_at: datetime
    decisioned_at: datetime | None = None
    product: str
    loan_purpose: Literal["PURCHASE", "RATE_TERM_REFI", "CASH_OUT_REFI", "DEBT_CONSOLIDATION", "OTHER"]
    occupancy: Literal["PRIMARY", "SECOND_HOME", "INVESTMENT"] | None = None
    requested_amount: Decimal = Field(gt=0)
    term_months: int = Field(ge=6, le=600)
    purchase_price: Decimal | None = Field(default=None, gt=0)
    collateral_value: Decimal | None = Field(default=None, gt=0)
    down_payment: Decimal = Field(ge=0)
    financed_extras: Decimal = Field(ge=0)
    subordinate_liens: Decimal = Field(ge=0)
    income: ApplicantIncome
    current_housing_payment: Decimal = Field(ge=0)
    monthly_debts_stated: Decimal = Field(ge=0)
    monthly_debts_bureau: Decimal | None = Field(default=None, ge=0)
    credit_score: int | None = Field(default=None, ge=300, le=850)
    lates_30d_12m: int = Field(ge=0, le=60)
    lates_90d_24m: int = Field(ge=0, le=60)
    bankruptcies: list[Bankruptcy]
    employment_months: int = Field(ge=0, le=720)
    liquid_assets: Decimal = Field(ge=0)
    estimated_closing_costs: Decimal = Field(ge=0)
    monthly_hoa: Decimal = Field(ge=0)
    fees: Fees
    # Ground truth: generated labels, never read by the engine.
    synthetic_scenario: str
    synthetic_true_decision: str
    synthetic_data_issues: list[str]


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class Decision(str, Enum):
    APPROVE = "APPROVE"
    APPROVE_WITH_CONDITIONS = "APPROVE_WITH_CONDITIONS"
    COUNTER_OFFER = "COUNTER_OFFER"
    REFER = "REFER"
    DECLINE = "DECLINE"


Severity = Literal["REFER", "DECLINE", "LIMIT", "EXCEPTION", "CONDITION", "INFO"]


class Finding(BaseModel):
    code: str
    severity: Severity
    statement: str
    evidence: str


class ReasonCode(BaseModel):
    code: str
    statement: str


class IncomeAnalysis(BaseModel):
    income_type: str
    method: str
    gross_monthly_on_file: Decimal
    qualifying_monthly: Decimal
    stability_factor: Decimal
    verification: str
    verified_on: date | None
    documentation_age_days: int | None
    components: dict[str, Decimal] | None


class Capacity(BaseModel):
    qualifying_income_monthly: Decimal
    principal_and_interest: Decimal
    property_tax_monthly: Decimal
    hazard_insurance_monthly: Decimal
    mortgage_insurance_monthly: Decimal
    hoa_monthly: Decimal
    housing_payment_pitia: Decimal
    other_housing_payment: Decimal
    monthly_debts_used: Decimal
    total_monthly_obligations: Decimal
    front_end_dti_pct: Decimal | None
    back_end_dti_pct: Decimal
    max_front_end_dti_pct: Decimal | None
    max_back_end_dti_pct: Decimal
    reserves_after_closing: Decimal
    reserves_months: Decimal | None
    reserves_months_required: Decimal
    residual_income_monthly: Decimal
    payment_shock_ratio: Decimal | None


class Collateral(BaseModel):
    secured_by: str
    purchase_price: Decimal | None
    appraised_value: Decimal | None
    value_used: Decimal | None
    ltv_pct: Decimal | None
    cltv_pct: Decimal | None
    hcltv_pct: Decimal | None
    max_ltv_pct: Decimal | None
    max_cltv_pct: Decimal | None
    mortgage_insurance_required: bool
    mi_coverage_pct: Decimal | None
    mi_annual_premium_pct: Decimal | None
    cash_to_close: Decimal


class Pricing(BaseModel):
    score_band: str
    ltv_band: str | None
    base_rate_pct: Decimal
    adjustments_points: list[dict[str, Any]]
    total_adjustment_points: Decimal
    discount_points_pct: Decimal
    note_rate_pct: Decimal
    monthly_payment: Decimal
    amount_financed: Decimal
    prepaid_finance_charges: Decimal
    finance_charge_total: Decimal
    apr_pct: Decimal
    apor_pct: Decimal
    apr_apor_spread_pct: Decimal


class QmAssessment(BaseModel):
    covered_transaction: bool
    status: Literal["SAFE_HARBOR", "NON_QM", "NOT_APPLICABLE"]
    price_threshold_pct: Decimal | None
    price_test_passed: bool | None
    points_and_fees: Decimal
    points_and_fees_cap: Decimal | None
    points_and_fees_pct: Decimal | None
    points_and_fees_test_passed: bool | None
    bona_fide_discount_points_excluded: Decimal
    term_test_passed: bool | None
    citation: str


class Counteroffer(BaseModel):
    offered: bool
    max_qualifying_amount: Decimal | None
    requested_amount: Decimal
    fraction_of_request: Decimal | None
    note_rate_pct: Decimal | None
    housing_payment_pitia: Decimal | None
    back_end_dti_pct: Decimal | None
    ltv_pct: Decimal | None
    additional_cash_required: Decimal | None
    cash_sufficient: bool | None
    reason: str


class FairLending(BaseModel):
    protected_attributes_considered: list[str]
    attributes_evaluated: list[str]
    adverse_action_required: bool
    adverse_action_due_by: date | None
    notice_basis: str
    statement: str


class DecisionRecord(BaseModel):
    decision: Decision
    committed_at: datetime
    committed_by: str
    request_id: uuid.UUID
    approved_amount: Decimal | None
    note_rate_pct: Decimal | None
    reason_codes: list[str]
    conditions: list[str]
    overridden: bool
    note: str | None


class Underwriting(BaseModel):
    application_id: str
    applicant_ref: str
    product: str
    product_description: str
    loan_purpose: str
    occupancy: str | None
    status: str
    received_at: datetime
    decisioned_at: datetime | None
    age_days: Decimal
    turn_time_days: Decimal | None
    aged_over_alert: bool
    requested_amount: Decimal
    term_months: int
    credit_score: int | None
    score_band: str
    decision: Decision
    income: IncomeAnalysis
    capacity: Capacity
    collateral: Collateral
    pricing: Pricing
    qm: QmAssessment
    atr: dict[str, bool]
    findings: list[Finding]
    data_issues: list[str]
    conditions: list[str]
    exceptions: list[str]
    reason_codes: list[ReasonCode]
    counteroffer: Counteroffer
    fair_lending: FairLending
    conditions_outstanding: bool
    committed_decision: DecisionRecord | None


class PipelinePage(BaseModel):
    as_of: datetime
    data: list[Underwriting]
    pagination: PageMeta
    summary: dict[str, Any]


class IncomeComponents(StrictModel):
    """Component breakdown for a documented qualifying-income calculation."""

    base_monthly: Decimal | None = Field(default=None, ge=0, le=1_000_000, decimal_places=2)
    overtime_12m_total: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    overtime_prior_12m_total: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    bonus_12m_total: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    bonus_prior_12m_total: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    commission_12m_total: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    commission_prior_12m_total: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    self_employed_year1_net: Decimal | None = Field(default=None, ge=-10_000_000, le=10_000_000, decimal_places=2)
    self_employed_year1_add_backs: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    self_employed_year2_net: Decimal | None = Field(default=None, ge=-10_000_000, le=10_000_000, decimal_places=2)
    self_employed_year2_add_backs: Decimal | None = Field(default=None, ge=0, le=10_000_000, decimal_places=2)
    rental_gross_monthly: Decimal | None = Field(default=None, ge=0, le=1_000_000, decimal_places=2)
    rental_monthly_expenses: Decimal | None = Field(default=None, ge=0, le=1_000_000, decimal_places=2)
    retirement_monthly: Decimal | None = Field(default=None, ge=0, le=1_000_000, decimal_places=2)
    other_monthly: Decimal | None = Field(default=None, ge=0, le=1_000_000, decimal_places=2)
    other_continuance_months: int | None = Field(default=None, ge=0, le=600)

    @model_validator(mode="after")
    def _something(self) -> "IncomeComponents":
        if not any(getattr(self, name) is not None for name in self.model_fields if name != "other_continuance_months"):
            raise ValueError("provide at least one income component")
        if self.other_monthly is not None and self.other_continuance_months is None:
            raise ValueError("other_monthly requires other_continuance_months")
        return self


class UnderwriterOverride(StrictModel):
    decision: Decision
    justification: str = Field(min_length=20, max_length=600)


class DecisionRequest(StrictModel):
    request_id: uuid.UUID
    application_id: str = Field(pattern=r"^APP-\d{6}$")
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    income_components: IncomeComponents | None = None
    override: UnderwriterOverride | None = None
    note: str | None = Field(default=None, max_length=600)


class DecisionResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    committed: bool
    mode: str
    as_of: datetime
    result: Underwriting
    overridden: bool
    engine_decision: Decision
    note: str | None


# =========================================================================== #
# Money, rate and amortisation helpers                                        #
# =========================================================================== #
def q2(value: Decimal) -> Decimal:
    return value.quantize(BPS, rounding=ROUND_HALF_UP)


def q3(value: Decimal) -> Decimal:
    return value.quantize(RATE_Q, rounding=ROUND_HALF_UP)


def ratio_pct(numerator: Decimal, denominator: Decimal) -> Decimal:
    """A percentage rounded to the basis point; zero when the denominator is zero."""
    if denominator <= 0:
        return ZERO
    return q2(numerator / denominator * HUNDRED)


def level_payment(principal: Decimal, annual_rate_pct: Decimal, months: int) -> Decimal:
    """Level fully-amortising payment: P * i / (1 - (1+i)^-n), i = annual rate / 12."""
    if principal <= 0 or months <= 0:
        return ZERO
    i = annual_rate_pct / HUNDRED / MONTHS_PER_YEAR
    if i == 0:
        return money(principal / Decimal(months))
    factor = (ONE + i) ** months
    return money(principal * i * factor / (factor - ONE))


def present_value(payment: Decimal, monthly_rate: Decimal, months: int) -> Decimal:
    if months <= 0:
        return ZERO
    if monthly_rate == 0:
        return payment * Decimal(months)
    factor = (ONE + monthly_rate) ** months
    return payment * (factor - ONE) / (monthly_rate * factor)


def solve_apr_pct(amount_financed: Decimal, payment: Decimal, months: int) -> Decimal:
    """Actuarial-method APR (12 CFR 1026.22 and appendix J): the rate that discounts
    the payment stream back to the amount financed, expressed as a nominal annual rate."""
    if amount_financed <= 0 or payment <= 0 or months <= 0:
        return ZERO
    if present_value(payment, ZERO, months) <= amount_financed:
        return ZERO
    low, high = ZERO, ONE
    for _ in range(48):
        mid = (low + high) / 2
        if present_value(payment, mid, months) > amount_financed:
            low = mid
        else:
            high = mid
    return q3((low + high) / 2 * HUNDRED * MONTHS_PER_YEAR)


def months_between(earlier: date, later: date) -> Decimal:
    """Elapsed whole-and-fractional months, using the 30.44-day mean month."""
    return (Decimal((later - earlier).days) / DAYS_PER_MONTH).quantize(BPS, rounding=ROUND_HALF_UP)


# =========================================================================== #
# Policy engine                                                               #
# =========================================================================== #
class Policy:
    """Program guidelines, the rate sheet and the escrow assumptions, as loaded."""

    def __init__(self, products: list[Product], rate_sheet: RateSheet, assumptions: Assumptions) -> None:
        self.products = {p.product: p for p in products}
        self.sheet = rate_sheet
        self.assumptions = assumptions
        for name in self.sheet.base_rates_pct:
            if name not in self.products:
                raise ValueError(f"rate sheet prices unknown product {name}")
        for band in self.sheet.score_bands:
            if band.band not in self.sheet.mortgage_llpa_points:
                raise ValueError(f"no LLPA row for score band {band.band}")

    # -- bands ------------------------------------------------------------- #
    def score_band(self, score: int | None) -> ScoreBand:
        if score is not None:
            for band in self.sheet.score_bands:
                if band.min_score <= score <= band.max_score:
                    return band
        return self.sheet.score_bands[-1]

    def ltv_band_index(self, ltv_pct: Decimal) -> int:
        for index, band in enumerate(self.sheet.mortgage_ltv_bands):
            if ltv_pct <= band.max_ltv_pct:
                return index
        return len(self.sheet.mortgage_ltv_bands) - 1

    def mi_annual_pct(self, ltv_pct: Decimal | None) -> Decimal:
        if ltv_pct is None or ltv_pct <= self.assumptions.pmi_threshold_ltv_pct:
            return ZERO
        for band in self.assumptions.pmi_annual_pct_by_ltv:
            if ltv_pct <= band.max_ltv_pct:
                return band.annual_pct
        return self.assumptions.pmi_annual_pct_by_ltv[-1].annual_pct

    def mi_coverage_pct(self, ltv_pct: Decimal | None) -> Decimal | None:
        """Standard borrower-paid MI coverage by LTV band (illustrative)."""
        if ltv_pct is None or ltv_pct <= self.assumptions.pmi_threshold_ltv_pct:
            return None
        if ltv_pct <= Decimal("85"):
            return settings.mi_coverage_pct_to_85
        if ltv_pct <= Decimal("90"):
            return settings.mi_coverage_pct_to_90
        if ltv_pct <= Decimal("95"):
            return settings.mi_coverage_pct_to_95
        return settings.mi_coverage_pct_above_95

    def max_ltv(self, product: Product, purpose: str, occupancy: str | None) -> Decimal | None:
        if product.max_ltv_pct is None:
            return None
        cap = product.max_ltv_pct
        if occupancy and occupancy in product.occupancy_max_ltv_pct:
            cap = min(cap, product.occupancy_max_ltv_pct[occupancy])
        if purpose == "CASH_OUT_REFI" and product.cash_out_max_ltv_pct is not None:
            cap = min(cap, product.cash_out_max_ltv_pct)
        return cap

    def reserves_required(self, product: Product, occupancy: str | None) -> Decimal:
        if occupancy and occupancy in product.occupancy_reserves_months:
            return product.occupancy_reserves_months[occupancy]
        return product.reserves_months_required

    def apor_pct(self, product_name: str) -> Decimal:
        """Illustrative average prime offer rate: the sheet's best-score base rate for the
        program, or ``APOR_OVERRIDE_PCT`` when a published APOR table is wired in."""
        if settings.apor_override_pct is not None:
            return settings.apor_override_pct
        row = self.sheet.base_rates_pct[product_name]
        return row[self.sheet.score_bands[0].band]

    # -- pricing ----------------------------------------------------------- #
    def price(self, product_name: str, score: int | None, ltv_pct: Decimal | None, purpose: str,
              occupancy: str | None, term_months: int, discount_points_pct: Decimal) -> tuple[Decimal, str, str | None,
                                                                                              Decimal, list[dict[str, Any]], Decimal]:
        """Return (note rate, score band, LTV band, base rate, adjustment detail, total points)."""
        band = self.score_band(score)
        base = self.sheet.base_rates_pct[product_name][band.band]
        adjustments: list[dict[str, Any]] = []
        if product_name in MORTGAGE_PRODUCTS:
            index = self.ltv_band_index(ltv_pct if ltv_pct is not None else ZERO)
            ltv_band = self.sheet.mortgage_ltv_bands[index].band
            points = self.sheet.mortgage_llpa_points[band.band][index]
            adjustments.append({"code": "LLPA_SCORE_LTV", "points": str(points),
                                "basis": f"score band {band.band} x LTV band {ltv_band}"})
            if purpose == "CASH_OUT_REFI":
                add = self.sheet.adjustments["CASH_OUT_REFI_POINTS"]
                points += add
                adjustments.append({"code": "CASH_OUT_REFI", "points": str(add), "basis": "cash-out refinance"})
            if occupancy == "SECOND_HOME":
                add = self.sheet.adjustments["SECOND_HOME_POINTS"]
                points += add
                adjustments.append({"code": "SECOND_HOME", "points": str(add), "basis": "second home"})
            elif occupancy == "INVESTMENT":
                add = self.sheet.adjustments["INVESTMENT_POINTS"]
                points += add
                adjustments.append({"code": "INVESTMENT", "points": str(add), "basis": "investment property"})
            if discount_points_pct > 0:
                points -= discount_points_pct
                adjustments.append({"code": "DISCOUNT_POINTS", "points": str(-discount_points_pct),
                                    "basis": "borrower-paid discount points"})
            raw = base + points * self.sheet.points_to_rate_factor
            step = self.sheet.mortgage_rate_rounding
            rate = (raw / step).to_integral_value(rounding=ROUND_CEILING) * step
            return q3(rate), band.band, ltv_band, base, adjustments, points
        rate_add = ZERO
        if product_name == "AUTO":
            if ltv_pct is not None and ltv_pct > settings.auto_ltv_adjust_tier2_pct:
                rate_add += self.sheet.adjustments["AUTO_LTV_OVER_120_RATE"]
                adjustments.append({"code": "AUTO_LTV_OVER_120_RATE",
                                    "rate_pct": str(self.sheet.adjustments["AUTO_LTV_OVER_120_RATE"]),
                                    "basis": f"LTV above {settings.auto_ltv_adjust_tier2_pct}%"})
            elif ltv_pct is not None and ltv_pct > settings.auto_ltv_adjust_tier1_pct:
                rate_add += self.sheet.adjustments["AUTO_LTV_OVER_100_RATE"]
                adjustments.append({"code": "AUTO_LTV_OVER_100_RATE",
                                    "rate_pct": str(self.sheet.adjustments["AUTO_LTV_OVER_100_RATE"]),
                                    "basis": f"LTV above {settings.auto_ltv_adjust_tier1_pct}%"})
            if term_months > settings.auto_long_term_months:
                rate_add += self.sheet.adjustments["AUTO_TERM_OVER_72_RATE"]
                adjustments.append({"code": "AUTO_TERM_OVER_72_RATE",
                                    "rate_pct": str(self.sheet.adjustments["AUTO_TERM_OVER_72_RATE"]),
                                    "basis": f"term over {settings.auto_long_term_months} months"})
        elif term_months > settings.personal_long_term_months:
            rate_add += self.sheet.adjustments["PERSONAL_TERM_OVER_48_RATE"]
            adjustments.append({"code": "PERSONAL_TERM_OVER_48_RATE",
                                "rate_pct": str(self.sheet.adjustments["PERSONAL_TERM_OVER_48_RATE"]),
                                "basis": f"term over {settings.personal_long_term_months} months"})
        return q3(base + rate_add), band.band, None, base, adjustments, ZERO

    # -- QM thresholds ----------------------------------------------------- #
    def qm_price_threshold(self, loan_amount: Decimal) -> Decimal:
        """12 CFR 1026.43(e)(2)(vi): the APR/APOR spread a General QM may not reach,
        tiered by loan size.  Illustrative thresholds; the real ones adjust annually."""
        if loan_amount >= settings.qm_small_loan_amount:
            return settings.qm_price_spread_pct
        if loan_amount >= settings.qm_very_small_loan_amount:
            return settings.qm_price_spread_small_pct
        return settings.qm_price_spread_very_small_pct

    def points_and_fees_cap(self, loan_amount: Decimal) -> Decimal:
        """12 CFR 1026.43(e)(3)(i) tiered points-and-fees cap (illustrative amounts)."""
        if loan_amount >= settings.qm_points_fees_tier1_amount:
            return money(loan_amount * settings.qm_points_fees_tier1_pct / HUNDRED)
        if loan_amount >= settings.qm_points_fees_tier2_amount:
            return money(settings.qm_points_fees_tier2_flat)
        if loan_amount >= settings.qm_points_fees_tier3_amount:
            return money(loan_amount * settings.qm_points_fees_tier3_pct / HUNDRED)
        if loan_amount >= settings.qm_points_fees_tier4_amount:
            return money(settings.qm_points_fees_tier4_flat)
        return money(loan_amount * settings.qm_points_fees_floor_pct / HUNDRED)


class Structure(BaseModel):
    """The priced loan structure at one trial amount."""

    amount: Decimal
    value_used: Decimal | None
    ltv_pct: Decimal | None
    cltv_pct: Decimal | None
    hcltv_pct: Decimal | None
    note_rate_pct: Decimal
    score_band: str
    ltv_band: str | None
    base_rate_pct: Decimal
    adjustments: list[dict[str, Any]]
    total_points: Decimal
    principal_and_interest: Decimal
    property_tax_monthly: Decimal
    hazard_insurance_monthly: Decimal
    mi_annual_pct: Decimal
    mi_monthly: Decimal
    mi_coverage_pct: Decimal | None
    hoa_monthly: Decimal
    pitia: Decimal


def collateral_value(app: Application) -> Decimal | None:
    """The lesser of the contract price and the appraised or book value."""
    candidates = [v for v in (app.purchase_price, app.collateral_value) if v is not None]
    return min(candidates) if candidates else None


def build_structure(app: Application, product: Product, policy: Policy, amount: Decimal) -> Structure:
    secured = product.secured_by != "NONE"
    value = collateral_value(app) if secured else None
    ltv = ratio_pct(amount, value) if value else None
    cltv = ratio_pct(amount + app.subordinate_liens, value) if value else None
    rate, score_band, ltv_band, base, adjustments, points = policy.price(
        app.product, app.credit_score, ltv, app.loan_purpose, app.occupancy, app.term_months,
        app.fees.discount_points_pct)
    pi = level_payment(amount, rate, app.term_months)
    mortgage = product.secured_by == "PROPERTY"
    tax = money(value * policy.assumptions.property_tax_rate_annual_pct / HUNDRED / MONTHS_PER_YEAR) \
        if mortgage and value else ZERO
    insurance = money(value * policy.assumptions.hazard_insurance_rate_annual_pct / HUNDRED / MONTHS_PER_YEAR) \
        if mortgage and value else ZERO
    mi_pct = policy.mi_annual_pct(ltv) if mortgage else ZERO
    mi = money(amount * mi_pct / HUNDRED / MONTHS_PER_YEAR)
    hoa = app.monthly_hoa if mortgage else ZERO
    return Structure(amount=amount, value_used=value, ltv_pct=ltv, cltv_pct=cltv, hcltv_pct=cltv,
                     note_rate_pct=rate, score_band=score_band, ltv_band=ltv_band, base_rate_pct=base,
                     adjustments=adjustments, total_points=points, principal_and_interest=pi,
                     property_tax_monthly=tax, hazard_insurance_monthly=insurance, mi_annual_pct=mi_pct,
                     mi_monthly=mi, mi_coverage_pct=policy.mi_coverage_pct(ltv) if mortgage else None,
                     hoa_monthly=hoa, pitia=money(pi + tax + insurance + mi + hoa))


def analyse_income(app: Application, components: IncomeComponents | None, as_of: date) -> IncomeAnalysis:
    """Develop qualifying monthly income from the documented components, or from the
    already-averaged figure on file when no breakdown is posted."""
    factors = {"SALARIED": settings.income_factor_salaried,
               "HOURLY_VARIABLE": settings.income_factor_hourly_variable,
               "SELF_EMPLOYED": settings.income_factor_self_employed,
               "RETIREMENT_FIXED": settings.income_factor_retirement_fixed}
    factor = factors[app.income.type]
    age = (as_of - app.income.verified_on).days if app.income.verified_on else None
    detail: dict[str, Decimal] | None = None
    if components is None:
        method = {
            "SALARIED": "W-2 base salary at face value (file carries the verified monthly figure)",
            "HOURLY_VARIABLE": f"variable wage income averaged over the documented "
                               f"{settings.variable_income_months_required} months",
            "SELF_EMPLOYED": "two-year average of net business income plus non-cash add-backs",
            "RETIREMENT_FIXED": "fixed retirement income at face value with continuance documented",
        }[app.income.type]
        qualifying = money(app.income.gross_monthly * factor)
    else:
        detail = {}
        total = ZERO
        if components.base_monthly is not None:
            detail["base"] = money(components.base_monthly)
            total += detail["base"]
        for label, current, prior in (("overtime", components.overtime_12m_total, components.overtime_prior_12m_total),
                                      ("bonus", components.bonus_12m_total, components.bonus_prior_12m_total),
                                      ("commission", components.commission_12m_total,
                                       components.commission_prior_12m_total)):
            if current is None:
                continue
            if prior is not None:
                # Two-year average; the lower of the averages when the trend is down.
                two_year = (current + prior) / Decimal(24)
                one_year = current / Decimal(12)
                value = min(two_year, one_year) if current < prior else two_year
            else:
                value = current / Decimal(12)
            detail[label] = money(value)
            total += detail[label]
        y1, y2 = components.self_employed_year1_net, components.self_employed_year2_net
        if y1 is not None or y2 is not None:
            a1 = (y1 or ZERO) + (components.self_employed_year1_add_backs or ZERO)
            a2 = (y2 or ZERO) + (components.self_employed_year2_add_backs or ZERO)
            if y1 is not None and y2 is not None:
                # Declining self-employment income qualifies on the lower (most recent) year.
                value = a1 / Decimal(12) if a1 < a2 else (a1 + a2) / Decimal(24)
            else:
                value = (a1 if y1 is not None else a2) / Decimal(12)
            detail["self_employed"] = money(value)
            total += detail["self_employed"]
        if components.rental_gross_monthly is not None:
            net_rent = (components.rental_gross_monthly
                        * (HUNDRED - settings.rental_vacancy_factor_pct) / HUNDRED
                        - (components.rental_monthly_expenses or ZERO))
            detail["rental"] = money(net_rent)
            total += detail["rental"]
        if components.retirement_monthly is not None:
            detail["retirement"] = money(components.retirement_monthly)
            total += detail["retirement"]
        if components.other_monthly is not None:
            months = components.other_continuance_months or 0
            value = components.other_monthly if months >= settings.other_income_continuance_months else ZERO
            detail["other"] = money(value)
            total += detail["other"]
        qualifying = money(total * factor)
        method = ("documented components: base at face value, variable income averaged over the documented "
                  "period, self-employment as the two-year average of net income plus add-backs, rental at "
                  f"gross rents less a {settings.rental_vacancy_factor_pct}% vacancy factor")
    return IncomeAnalysis(income_type=app.income.type, method=method,
                          gross_monthly_on_file=money(app.income.gross_monthly),
                          qualifying_monthly=max(qualifying, Decimal("0.01")), stability_factor=factor,
                          verification=app.income.verification, verified_on=app.income.verified_on,
                          documentation_age_days=age, components=detail)


def capacity_for(app: Application, product: Product, structure: Structure, income: Decimal,
                 reserves_required: Decimal = ZERO) -> Capacity:
    mortgage = product.secured_by == "PROPERTY"
    subject_is_primary = mortgage and app.occupancy == "PRIMARY"
    other_housing = ZERO if subject_is_primary else app.current_housing_payment
    debts = max(app.monthly_debts_stated, app.monthly_debts_bureau or ZERO)
    obligations = money(structure.pitia + other_housing + debts)
    front = ratio_pct(structure.pitia, income) if product.max_front_dti_pct is not None else None
    back = ratio_pct(obligations, income)
    reserves = money(app.liquid_assets - app.down_payment - app.estimated_closing_costs)
    months = (reserves / structure.pitia).quantize(BPS, rounding=ROUND_HALF_UP) if structure.pitia > 0 else None
    tax_withheld = money(income * settings.effective_tax_rate_pct / HUNDRED)
    upkeep = settings.maintenance_utilities_monthly if mortgage else ZERO
    residual = money(income - obligations - tax_withheld - upkeep)
    shock = None
    if subject_is_primary and app.current_housing_payment > 0:
        shock = (structure.pitia / app.current_housing_payment).quantize(BPS, rounding=ROUND_HALF_UP)
    return Capacity(qualifying_income_monthly=income, principal_and_interest=structure.principal_and_interest,
                    property_tax_monthly=structure.property_tax_monthly,
                    hazard_insurance_monthly=structure.hazard_insurance_monthly,
                    mortgage_insurance_monthly=structure.mi_monthly, hoa_monthly=structure.hoa_monthly,
                    housing_payment_pitia=structure.pitia, other_housing_payment=other_housing,
                    monthly_debts_used=debts, total_monthly_obligations=obligations,
                    front_end_dti_pct=front, back_end_dti_pct=back,
                    max_front_end_dti_pct=product.max_front_dti_pct, max_back_end_dti_pct=product.max_back_dti_pct,
                    reserves_after_closing=reserves, reserves_months=months,
                    reserves_months_required=reserves_required, residual_income_monthly=residual,
                    payment_shock_ratio=shock)


def within_limits(app: Application, product: Product, policy: Policy, structure: Structure,
                  income: Decimal) -> bool:
    """Does this structure satisfy every amount, LTV and DTI guideline?"""
    if structure.amount < product.min_amount or structure.amount > product.max_amount:
        return False
    cap = policy.max_ltv(product, app.loan_purpose, app.occupancy)
    if cap is not None and structure.ltv_pct is not None and structure.ltv_pct > cap:
        return False
    if (product.max_cltv_pct is not None and structure.cltv_pct is not None
            and structure.cltv_pct > product.max_cltv_pct):
        return False
    cap_capacity = capacity_for(app, product, structure, income)
    if cap_capacity.back_end_dti_pct > product.max_back_dti_pct:
        return False
    if (product.max_front_dti_pct is not None and cap_capacity.front_end_dti_pct is not None
            and cap_capacity.front_end_dti_pct > product.max_front_dti_pct):
        return False
    return True


def largest_qualifying_amount(app: Application, product: Product, policy: Policy,
                              income: Decimal) -> tuple[Decimal | None, Structure | None]:
    """Bisect the $100 grid for the largest amount that fits every policy limit.  The
    housing payment rises monotonically with the amount (a higher LTV never prices
    better), so the feasible set is an interval ending at the answer."""
    step = Decimal(settings.counteroffer_increment)
    ceiling = min(app.requested_amount, product.max_amount)
    high = (ceiling / step).to_integral_value(rounding=ROUND_FLOOR) * step
    low = (product.min_amount / step).to_integral_value(rounding=ROUND_CEILING) * step
    if high < low:
        return None, None
    best: tuple[Decimal, Structure] | None = None
    top = build_structure(app, product, policy, high)
    if within_limits(app, product, policy, top, income):
        return high, top
    bottom = build_structure(app, product, policy, low)
    if not within_limits(app, product, policy, bottom, income):
        return None, None
    best = (low, bottom)
    lo_n, hi_n = int(low / step), int(high / step)
    while hi_n - lo_n > 1:
        mid_n = (lo_n + hi_n) // 2
        trial = build_structure(app, product, policy, Decimal(mid_n) * step)
        if within_limits(app, product, policy, trial, income):
            lo_n, best = mid_n, (Decimal(mid_n) * step, trial)
        else:
            hi_n = mid_n
    return best[0], best[1]


def pricing_for(app: Application, product: Product, policy: Policy,
                structure: Structure) -> tuple[Pricing, QmAssessment]:
    """Reg Z disclosure arithmetic and the General QM tests of 12 CFR 1026.43(e)."""
    discount_charge = money(structure.amount * app.fees.discount_points_pct / HUNDRED)
    prepaid = money(app.fees.origination_fee + discount_charge + app.fees.other_prepaid_finance_charges)
    amount_financed = money(structure.amount - prepaid)
    apr = solve_apr_pct(amount_financed, structure.principal_and_interest, app.term_months)
    total_payments = money(structure.principal_and_interest * Decimal(app.term_months))
    apor = policy.apor_pct(app.product)
    spread = q3(apr - apor)
    pricing = Pricing(score_band=structure.score_band, ltv_band=structure.ltv_band,
                      base_rate_pct=structure.base_rate_pct, adjustments_points=structure.adjustments,
                      total_adjustment_points=structure.total_points,
                      discount_points_pct=app.fees.discount_points_pct, note_rate_pct=structure.note_rate_pct,
                      monthly_payment=structure.principal_and_interest, amount_financed=amount_financed,
                      prepaid_finance_charges=prepaid, finance_charge_total=money(total_payments - amount_financed),
                      apr_pct=apr, apor_pct=apor, apr_apor_spread_pct=spread)
    if product.secured_by != "PROPERTY":
        qm = QmAssessment(covered_transaction=False, status="NOT_APPLICABLE", price_threshold_pct=None,
                          price_test_passed=None, points_and_fees=money(app.fees.origination_fee + discount_charge
                                                                        + app.fees.other_prepaid_finance_charges),
                          points_and_fees_cap=None, points_and_fees_pct=None, points_and_fees_test_passed=None,
                          bona_fide_discount_points_excluded=ZERO, term_test_passed=None,
                          citation="12 CFR 1026.43 applies to closed-end dwelling-secured credit only")
        return pricing, qm
    # 12 CFR 1026.32(b)(1)(i)(E): up to two bona fide discount points are excluded from
    # points and fees when the undiscounted rate is within one point of the APOR.
    undiscounted = policy.price(app.product, app.credit_score, structure.ltv_pct, app.loan_purpose, app.occupancy,
                                app.term_months, ZERO)[0]
    excluded = ZERO
    if app.fees.discount_points_pct > 0 and undiscounted <= apor + settings.bona_fide_point_apor_spread_pct:
        allowed = min(app.fees.discount_points_pct, settings.bona_fide_discount_points_max)
        excluded = money(structure.amount * allowed / HUNDRED)
    points_fees = money(app.fees.origination_fee + discount_charge
                        + app.fees.other_prepaid_finance_charges - excluded)
    cap = policy.points_and_fees_cap(structure.amount)
    threshold = policy.qm_price_threshold(structure.amount)
    price_ok = spread < threshold
    fees_ok = points_fees <= cap
    term_ok = app.term_months <= settings.qm_max_term_months
    qm = QmAssessment(covered_transaction=True, status="SAFE_HARBOR" if (price_ok and fees_ok and term_ok) else "NON_QM",
                      price_threshold_pct=threshold, price_test_passed=price_ok, points_and_fees=points_fees,
                      points_and_fees_cap=cap, points_and_fees_pct=ratio_pct(points_fees, structure.amount),
                      points_and_fees_test_passed=fees_ok, bona_fide_discount_points_excluded=excluded,
                      term_test_passed=term_ok,
                      citation="12 CFR 1026.43(e)(2) price-based General QM, (e)(3) points-and-fees cap")
    return pricing, qm


def bankruptcy_findings(app: Application, product: Product, as_of: date) -> list[Finding]:
    """Seasoning is measured from the discharge date to the application date; it is
    re-measured to the note date before closing."""
    out: list[Finding] = []
    for record in app.bankruptcies:
        wait = (product.bankruptcy_wait_months_ch7 if record.chapter == 7
                else product.bankruptcy_wait_months_ch13)
        if record.discharged_on is None:
            out.append(Finding(code="BANKRUPTCY_DATES_INCONSISTENT", severity="REFER",
                               statement="Bankruptcy on file with no discharge or dismissal date",
                               evidence=f"chapter {record.chapter} filed {record.filed_on.isoformat()}, "
                                        "no discharge date"))
            continue
        if record.discharged_on > as_of:
            out.append(Finding(code="BANKRUPTCY_DATES_INCONSISTENT", severity="REFER",
                               statement="Bankruptcy discharge date is in the future",
                               evidence=f"discharged {record.discharged_on.isoformat()} after the file date "
                                        f"{as_of.isoformat()}"))
            continue
        if record.discharged_on < record.filed_on:
            out.append(Finding(code="BANKRUPTCY_DATES_INCONSISTENT", severity="REFER",
                               statement="Bankruptcy discharge date precedes the filing date",
                               evidence=f"filed {record.filed_on.isoformat()}, discharged "
                                        f"{record.discharged_on.isoformat()}"))
            continue
        seasoning = months_between(record.discharged_on, app.received_at.date())
        if seasoning < Decimal(wait):
            out.append(Finding(code="BANKRUPTCY_SEASONING_NOT_MET", severity="DECLINE",
                               statement=f"Chapter {record.chapter} bankruptcy not seasoned for the program",
                               evidence=f"discharged {record.discharged_on.isoformat()}: {seasoning} months "
                                        f"of seasoning against {wait} required"))
        else:
            out.append(Finding(code="BANKRUPTCY_SEASONED", severity="INFO",
                               statement=f"Chapter {record.chapter} bankruptcy seasoned beyond the waiting period",
                               evidence=f"{seasoning} months since discharge against {wait} required"))
    return out


def underwrite(app: Application, policy: Policy, as_of: datetime, duplicate_of: str | None,
               components: IncomeComponents | None, committed: DecisionRecord | None,
               override: UnderwriterOverride | None = None) -> Underwriting:
    product = policy.products[app.product]
    today = as_of.date()
    mortgage = product.secured_by == "PROPERTY"
    income = analyse_income(app, components, today)
    structure = build_structure(app, product, policy, app.requested_amount)
    reserves_required = policy.reserves_required(product, app.occupancy) if mortgage else ZERO
    capacity = capacity_for(app, product, structure, income.qualifying_monthly, reserves_required)
    pricing, qm = pricing_for(app, product, policy, structure)
    findings: list[Finding] = []
    max_ltv = policy.max_ltv(product, app.loan_purpose, app.occupancy)

    # ---- data integrity: a file that cannot be decided goes to an underwriter ----
    if app.credit_score is None:
        findings.append(Finding(code="NO_CREDIT_SCORE", severity="REFER",
                                statement="No credit score on file; the program minimum cannot be tested",
                                evidence="credit_score is null"))
    if app.term_months not in product.allowed_terms_months:
        findings.append(Finding(code="TERM_NOT_ALLOWED", severity="REFER",
                                statement="Requested term is not offered on this program",
                                evidence=f"{app.term_months} months; allowed "
                                         f"{product.allowed_terms_months}"))
    if app.loan_purpose == "PURCHASE" and app.purchase_price is not None:
        implied = app.purchase_price - app.down_payment + app.financed_extras
        if abs(implied - app.requested_amount) > settings.down_payment_tolerance:
            findings.append(Finding(code="DOWN_PAYMENT_MISMATCH", severity="REFER",
                                    statement="Price less down payment does not reconcile to the loan amount",
                                    evidence=f"price {app.purchase_price} - down {app.down_payment} + extras "
                                             f"{app.financed_extras} = {implied} against requested "
                                             f"{app.requested_amount}"))
    if app.purchase_price is not None and app.collateral_value is not None:
        variance = abs(ratio_pct(app.collateral_value - app.purchase_price, app.purchase_price))
        if variance > settings.appraisal_variance_tolerance_pct:
            findings.append(Finding(code="APPRAISAL_VARIANCE", severity="REFER",
                                    statement="Appraised or book value varies from the contract price beyond tolerance",
                                    evidence=f"value {app.collateral_value} against price {app.purchase_price} "
                                             f"= {variance}% variance, tolerance "
                                             f"{settings.appraisal_variance_tolerance_pct}%"))
    if duplicate_of:
        findings.append(Finding(code="DUPLICATE_APPLICATION", severity="REFER",
                                statement="A prior open application from the same applicant on the same program",
                                evidence=f"duplicates {duplicate_of} within "
                                         f"{settings.duplicate_window_days} days"))
    if app.income.verification == "STATED":
        cap_amount = product.stated_income_max_amount
        if product.requires_verified_income:
            findings.append(Finding(code="INCOME_UNVERIFIED", severity="REFER",
                                    statement="Program requires verified income and the income is stated only",
                                    evidence="income.verification=STATED"))
        elif cap_amount is None or app.requested_amount > cap_amount:
            findings.append(Finding(code="INCOME_UNVERIFIED", severity="REFER",
                                    statement="Stated income is not permitted at this loan amount",
                                    evidence=f"requested {app.requested_amount} above the stated-income cap "
                                             f"{cap_amount}"))
        else:
            findings.append(Finding(code="STATED_INCOME_WITHIN_CAP", severity="INFO",
                                    statement="Stated income permitted by the program at this amount",
                                    evidence=f"requested {app.requested_amount} within the stated-income cap "
                                             f"{cap_amount}"))
    findings.extend(bankruptcy_findings(app, product, today))

    # ---- credit and employment eligibility --------------------------------
    if app.credit_score is not None and app.credit_score < product.min_credit_score:
        findings.append(Finding(code="CREDIT_SCORE_BELOW_MINIMUM", severity="DECLINE",
                                statement="Credit score below the program minimum",
                                evidence=f"score {app.credit_score} against minimum {product.min_credit_score}"))
    if app.lates_90d_24m > product.max_lates_90d_24m:
        findings.append(Finding(code="MAJOR_DELINQUENCY", severity="DECLINE",
                                statement="More 90-day delinquencies in 24 months than the program allows",
                                evidence=f"{app.lates_90d_24m} against {product.max_lates_90d_24m} allowed"))
    if app.lates_30d_12m > product.max_lates_30d_12m:
        findings.append(Finding(code="DELINQUENCY_ABOVE_TOLERANCE", severity="DECLINE",
                                statement="More 30-day delinquencies in 12 months than the program allows",
                                evidence=f"{app.lates_30d_12m} against {product.max_lates_30d_12m} allowed"))
    elif (app.lates_30d_12m > 0 or app.lates_90d_24m > 0) and app.lates_90d_24m <= product.max_lates_90d_24m:
        findings.append(Finding(code="MINOR_DELINQUENCY", severity="CONDITION",
                                statement="Letter of explanation for the delinquency within tolerance",
                                evidence=f"{app.lates_30d_12m} x 30-day in 12 months, {app.lates_90d_24m} x 90-day "
                                         f"in 24 months, tolerance {product.max_lates_30d_12m}/"
                                         f"{product.max_lates_90d_24m}"))
    if app.income.type == "SELF_EMPLOYED":
        if app.employment_months < product.min_self_employed_months:
            findings.append(Finding(code="SELF_EMPLOYMENT_HISTORY_SHORT", severity="DECLINE",
                                    statement="Self-employment history shorter than the program requires",
                                    evidence=f"{app.employment_months} months against "
                                             f"{product.min_self_employed_months} required"))
        else:
            findings.append(Finding(code="SELF_EMPLOYED_DOCUMENTATION", severity="CONDITION",
                                    statement="Two years of signed returns and a year-to-date profit and loss "
                                              "statement for the self-employed income",
                                    evidence=f"{app.employment_months} months of self-employment"))
    elif app.income.type != "RETIREMENT_FIXED" and app.employment_months < product.min_employment_months:
        findings.append(Finding(code="SHORT_EMPLOYMENT_HISTORY", severity="CONDITION",
                                statement="Written verification of employment and an explanation of the short tenure",
                                evidence=f"{app.employment_months} months against "
                                         f"{product.min_employment_months} expected"))
    if app.income.type == "HOURLY_VARIABLE":
        findings.append(Finding(code="VARIABLE_INCOME_AVERAGING", severity="INFO",
                                statement=f"Variable wage income qualified on the "
                                          f"{settings.variable_income_months_required}-month documented average on "
                                          f"file; re-average if a later paystub changes the trend",
                                evidence=f"income.type=HOURLY_VARIABLE, qualifying "
                                         f"{income.qualifying_monthly} a month"))
    if income.documentation_age_days is None and app.income.verification == "VERIFIED":
        findings.append(Finding(code="STALE_VERIFICATION", severity="CONDITION",
                                statement="Verification date missing; re-verify income before closing",
                                evidence="income.verified_on is null"))
    elif income.documentation_age_days is not None and income.documentation_age_days > settings.document_validity_days:
        findings.append(Finding(code="STALE_VERIFICATION", severity="CONDITION",
                                statement="Income documentation older than the validity window; re-verify",
                                evidence=f"verified {app.income.verified_on} is {income.documentation_age_days} "
                                         f"days old against {settings.document_validity_days} allowed"))
    bureau = app.monthly_debts_bureau
    if bureau is not None:
        delta = bureau - app.monthly_debts_stated
        floor = max(settings.undisclosed_debt_min_delta,
                    money(app.monthly_debts_stated * settings.undisclosed_debt_delta_pct / HUNDRED))
        if delta > floor:
            findings.append(Finding(code="UNDISCLOSED_DEBT", severity="CONDITION",
                                    statement="Credit report shows obligations the applicant did not disclose",
                                    evidence=f"bureau {bureau} against stated {app.monthly_debts_stated} "
                                             f"(+{money(delta)}, threshold {floor})"))

    # ---- collateral, capacity and program limits --------------------------
    if app.requested_amount > product.max_amount:
        findings.append(Finding(code="AMOUNT_ABOVE_PROGRAM_MAXIMUM", severity="LIMIT",
                                statement="Requested amount above the program maximum",
                                evidence=f"requested {app.requested_amount} against maximum {product.max_amount}"))
    if app.requested_amount < product.min_amount:
        findings.append(Finding(code="AMOUNT_BELOW_PROGRAM_MINIMUM", severity="DECLINE",
                                statement="Requested amount below the program minimum",
                                evidence=f"requested {app.requested_amount} against minimum {product.min_amount}"))
    if max_ltv is not None and structure.ltv_pct is not None and structure.ltv_pct > max_ltv:
        findings.append(Finding(code="LTV_ABOVE_PROGRAM_MAXIMUM", severity="LIMIT",
                                statement="Loan-to-value above the maximum for this purpose and occupancy",
                                evidence=f"LTV {structure.ltv_pct}% against maximum {max_ltv}% "
                                         f"({app.loan_purpose}, {app.occupancy or 'n/a'})"))
    if (product.max_cltv_pct is not None and structure.cltv_pct is not None
            and structure.cltv_pct > product.max_cltv_pct):
        findings.append(Finding(code="CLTV_ABOVE_PROGRAM_MAXIMUM", severity="LIMIT",
                                statement="Combined loan-to-value above the program maximum",
                                evidence=f"CLTV {structure.cltv_pct}% against maximum {product.max_cltv_pct}%"))
    if capacity.back_end_dti_pct > product.max_back_dti_pct:
        findings.append(Finding(code="BACK_END_DTI_ABOVE_MAXIMUM", severity="LIMIT",
                                statement="Total obligations to income above the program maximum",
                                evidence=f"back-end DTI {capacity.back_end_dti_pct}% against maximum "
                                         f"{product.max_back_dti_pct}%"))
    if (product.max_front_dti_pct is not None and capacity.front_end_dti_pct is not None
            and capacity.front_end_dti_pct > product.max_front_dti_pct):
        findings.append(Finding(code="FRONT_END_DTI_ABOVE_MAXIMUM", severity="LIMIT",
                                statement="Housing expense to income above the program maximum",
                                evidence=f"front-end DTI {capacity.front_end_dti_pct}% against maximum "
                                         f"{product.max_front_dti_pct}%"))
    if mortgage and structure.mi_annual_pct > 0:
        findings.append(Finding(code="MORTGAGE_INSURANCE_REQUIRED", severity="CONDITION",
                                statement="Borrower-paid mortgage insurance required above the LTV threshold",
                                evidence=f"LTV {structure.ltv_pct}% above "
                                         f"{policy.assumptions.pmi_threshold_ltv_pct}%: coverage "
                                         f"{structure.mi_coverage_pct}% at {structure.mi_annual_pct}% a year "
                                         f"= {structure.mi_monthly} a month"))
    if mortgage and capacity.reserves_months is not None and capacity.reserves_months < reserves_required:
        findings.append(Finding(code="RESERVES_BELOW_REQUIREMENT", severity="EXCEPTION",
                                statement="Reserves below the program requirement; document additional assets",
                                evidence=f"{capacity.reserves_months} months of PITIA against "
                                         f"{reserves_required} required"))
    if capacity.payment_shock_ratio is not None and capacity.payment_shock_ratio >= settings.payment_shock_ratio:
        findings.append(Finding(code="PAYMENT_SHOCK", severity="EXCEPTION",
                                statement="New housing payment is a large multiple of the current payment",
                                evidence=f"PITIA {structure.pitia} against current housing "
                                         f"{app.current_housing_payment} = {capacity.payment_shock_ratio}x, "
                                         f"threshold {settings.payment_shock_ratio}x"))
    if capacity.reserves_after_closing < 0:
        findings.append(Finding(code="INSUFFICIENT_FUNDS_TO_CLOSE", severity="CONDITION",
                                statement="Verified assets do not cover the down payment and closing costs",
                                evidence=f"assets {app.liquid_assets} against down payment {app.down_payment} "
                                         f"plus closing costs {app.estimated_closing_costs}"))
    if capacity.residual_income_monthly < settings.residual_income_floor:
        findings.append(Finding(code="RESIDUAL_INCOME_BELOW_FLOOR", severity="EXCEPTION",
                                statement="Residual income after tax, debt and upkeep below the policy floor",
                                evidence=f"residual {capacity.residual_income_monthly} against floor "
                                         f"{settings.residual_income_floor}"))
    if (product.secured_by == "VEHICLE" and structure.ltv_pct is not None
            and structure.ltv_pct > settings.vehicle_gap_ltv_pct):
        findings.append(Finding(code="VEHICLE_NEGATIVE_EQUITY", severity="CONDITION",
                                statement="Guaranteed asset protection cover required on a loan above the "
                                          "collateral value",
                                evidence=f"LTV {structure.ltv_pct}% above {settings.vehicle_gap_ltv_pct}%"))
    if qm.covered_transaction and qm.price_test_passed is False:
        findings.append(Finding(code="QM_PRICE_THRESHOLD_EXCEEDED", severity="EXCEPTION",
                                statement="APR/APOR spread at or above the General QM threshold: full ability-to-repay "
                                          "documentation and higher-priced-loan handling required",
                                evidence=f"APR {pricing.apr_pct}% less APOR {pricing.apor_pct}% = "
                                         f"{pricing.apr_apor_spread_pct} against threshold "
                                         f"{qm.price_threshold_pct} (12 CFR 1026.43(e)(2)(vi))"))
    if qm.covered_transaction and qm.points_and_fees_test_passed is False:
        findings.append(Finding(code="POINTS_AND_FEES_ABOVE_QM_CAP", severity="EXCEPTION",
                                statement="Points and fees above the General QM cap; restructure the fees or "
                                          "originate outside QM",
                                evidence=f"points and fees {qm.points_and_fees} against cap "
                                         f"{qm.points_and_fees_cap} (12 CFR 1026.43(e)(3))"))
    if mortgage and app.subordinate_liens > 0:
        findings.append(Finding(code="SUBORDINATE_LIEN_ON_FILE", severity="INFO",
                                statement="Subordinate financing on file; a subordination agreement is needed at "
                                          "closing and the CLTV is tested",
                                evidence=f"liens {app.subordinate_liens}, CLTV {structure.cltv_pct}%"))

    # ---- counteroffer: the largest amount that fits every policy limit ----
    limit_breaches = [f for f in findings if f.severity == "LIMIT"]
    counter_amount: Decimal | None = None
    counter_structure: Structure | None = None
    if limit_breaches:
        counter_amount, counter_structure = largest_qualifying_amount(app, product, policy,
                                                                     income.qualifying_monthly)
    floor_amount = max(product.min_amount, money(app.requested_amount * settings.counteroffer_min_fraction))
    qualifies = counter_amount is not None and counter_amount >= floor_amount

    # ---- decision ladder --------------------------------------------------
    refer = [f for f in findings if f.severity == "REFER"]
    declines = [f for f in findings if f.severity == "DECLINE"]
    conditions = [f for f in findings if f.severity in ("CONDITION", "EXCEPTION")]
    exceptions = [f for f in findings if f.severity == "EXCEPTION"]
    if refer:
        decision = Decision.REFER
    elif declines:
        decision = Decision.DECLINE
    elif limit_breaches:
        decision = Decision.COUNTER_OFFER if qualifies else Decision.DECLINE
    elif conditions:
        decision = Decision.APPROVE_WITH_CONDITIONS
    else:
        decision = Decision.APPROVE
    offered = qualifies and decision is Decision.COUNTER_OFFER

    if counter_amount is not None and counter_structure is not None:
        counter_capacity = capacity_for(app, product, counter_structure, income.qualifying_monthly, reserves_required)
        extra_cash = money(app.requested_amount - counter_amount)
        needed = money(app.down_payment + extra_cash + app.estimated_closing_costs)
        counteroffer = Counteroffer(
            offered=offered, max_qualifying_amount=counter_amount, requested_amount=app.requested_amount,
            fraction_of_request=(counter_amount / app.requested_amount).quantize(Decimal("0.0001"),
                                                                                 rounding=ROUND_HALF_UP),
            note_rate_pct=counter_structure.note_rate_pct, housing_payment_pitia=counter_structure.pitia,
            back_end_dti_pct=counter_capacity.back_end_dti_pct, ltv_pct=counter_structure.ltv_pct,
            additional_cash_required=extra_cash, cash_sufficient=app.liquid_assets >= needed,
            reason=("largest amount inside every DTI, LTV and amount limit" if offered else
                    f"qualifying amount {counter_amount} below the counteroffer floor {floor_amount}"
                    if not qualifies else
                    "a qualifying amount exists but the file cannot be counter-offered on its present facts"))
    else:
        counteroffer = Counteroffer(offered=False, max_qualifying_amount=None,
                                    requested_amount=app.requested_amount, fraction_of_request=None,
                                    note_rate_pct=None, housing_payment_pitia=None, back_end_dti_pct=None,
                                    ltv_pct=None, additional_cash_required=None, cash_sufficient=None,
                                    reason=("no reduced amount satisfies the policy limits" if limit_breaches
                                            else "no policy limit is exceeded at the requested amount"))

    reason_codes = [ReasonCode(code=code, statement=ECOA_REASONS[code])
                    for code in principal_reasons(decision, findings, counteroffer)]
    age = (Decimal((as_of - app.received_at).total_seconds()) / Decimal(86400)).quantize(BPS,
                                                                                         rounding=ROUND_HALF_UP)
    turn = None
    if app.decisioned_at is not None:
        turn = (Decimal((app.decisioned_at - app.received_at).total_seconds())
                / Decimal(86400)).quantize(BPS, rounding=ROUND_HALF_UP)
    adverse = decision in (Decision.DECLINE, Decision.COUNTER_OFFER, Decision.REFER)
    fair_lending = FairLending(
        protected_attributes_considered=[],
        attributes_evaluated=["credit_score", "delinquency_history", "bankruptcy_seasoning", "qualifying_income",
                              "monthly_obligations", "employment_or_self_employment_months", "liquid_assets",
                              "collateral_value", "loan_amount", "term_months", "loan_purpose", "occupancy"],
        adverse_action_required=adverse,
        adverse_action_due_by=(app.received_at.date() + timedelta(days=settings.adverse_action_days)
                               if adverse else None),
        notice_basis=("12 CFR 1002.9(c) incomplete-application notice" if decision is Decision.REFER
                      else "12 CFR 1002.9(a)(1) adverse action notice" if adverse else "no notice required"),
        statement=("No protected-class attribute (race, colour, religion, national origin, sex, marital status, "
                   "age, receipt of public assistance or exercise of a Consumer Credit Protection Act right) is "
                   "held on file, read or inferred by this engine; a counteroffer is adverse action under "
                   "Regulation B unless the applicant accepts it."))
    atr = {
        "current_or_expected_income_or_assets": app.income.verification == "VERIFIED",
        "current_employment_status": app.employment_months > 0 or app.income.type == "RETIREMENT_FIXED",
        "monthly_payment_on_covered_transaction": structure.principal_and_interest > 0,
        "monthly_payment_on_simultaneous_loans": app.subordinate_liens == 0,
        "monthly_payment_for_mortgage_related_obligations": not mortgage or structure.property_tax_monthly > 0,
        "current_debt_alimony_child_support": app.monthly_debts_bureau is not None,
        "monthly_debt_to_income_or_residual_income": capacity.back_end_dti_pct > 0,
        "credit_history": app.credit_score is not None,
    }
    if override is not None:
        decision = override.decision
    return Underwriting(
        application_id=app.application_id, applicant_ref=app.applicant_ref, product=app.product,
        product_description=product.description, loan_purpose=app.loan_purpose, occupancy=app.occupancy,
        status=app.status, received_at=app.received_at, decisioned_at=app.decisioned_at, age_days=age,
        turn_time_days=turn, aged_over_alert=app.status == "PENDING" and age > Decimal(settings.aging_alert_days),
        requested_amount=money(app.requested_amount), term_months=app.term_months, credit_score=app.credit_score,
        score_band=structure.score_band, decision=decision, income=income, capacity=capacity,
        collateral=Collateral(
            secured_by=product.secured_by, purchase_price=app.purchase_price, appraised_value=app.collateral_value,
            value_used=structure.value_used, ltv_pct=structure.ltv_pct, cltv_pct=structure.cltv_pct,
            hcltv_pct=structure.hcltv_pct, max_ltv_pct=max_ltv, max_cltv_pct=product.max_cltv_pct,
            mortgage_insurance_required=structure.mi_annual_pct > 0, mi_coverage_pct=structure.mi_coverage_pct,
            mi_annual_premium_pct=structure.mi_annual_pct if structure.mi_annual_pct > 0 else None,
            cash_to_close=money(app.down_payment + app.estimated_closing_costs)),
        pricing=pricing, qm=qm, atr=atr, findings=findings,
        data_issues=[f.code for f in refer], conditions=[f.code for f in conditions],
        exceptions=[f.code for f in exceptions], reason_codes=reason_codes, counteroffer=counteroffer,
        fair_lending=fair_lending,
        conditions_outstanding=bool(conditions) and app.status != "FUNDED",
        committed_decision=committed)


def principal_reasons(decision: Decision, findings: list[Finding], counteroffer: Counteroffer) -> list[str]:
    """Map the engine's findings to the specific principal reasons Regulation B requires
    on an adverse action notice (12 CFR 1002.9(a)(2) and (b)(2))."""
    mapping = {
        "CREDIT_SCORE_BELOW_MINIMUM": "CREDIT_SCORE_BELOW_MINIMUM",
        "MAJOR_DELINQUENCY": "DELINQUENT_PAST_OR_PRESENT_CREDIT_OBLIGATIONS",
        "DELINQUENCY_ABOVE_TOLERANCE": "DELINQUENT_PAST_OR_PRESENT_CREDIT_OBLIGATIONS",
        "BANKRUPTCY_SEASONING_NOT_MET": "BANKRUPTCY",
        "BANKRUPTCY_DATES_INCONSISTENT": "CREDIT_APPLICATION_INCOMPLETE",
        "SELF_EMPLOYMENT_HISTORY_SHORT": "INSUFFICIENT_LENGTH_OF_EMPLOYMENT",
        "BACK_END_DTI_ABOVE_MAXIMUM": "EXCESSIVE_OBLIGATIONS_IN_RELATION_TO_INCOME",
        "FRONT_END_DTI_ABOVE_MAXIMUM": "EXCESSIVE_OBLIGATIONS_IN_RELATION_TO_INCOME",
        "LTV_ABOVE_PROGRAM_MAXIMUM": "VALUE_OR_TYPE_OF_COLLATERAL_NOT_SUFFICIENT",
        "CLTV_ABOVE_PROGRAM_MAXIMUM": "VALUE_OR_TYPE_OF_COLLATERAL_NOT_SUFFICIENT",
        "AMOUNT_ABOVE_PROGRAM_MAXIMUM": "LOAN_AMOUNT_OUTSIDE_PROGRAM_LIMITS",
        "AMOUNT_BELOW_PROGRAM_MINIMUM": "LOAN_AMOUNT_OUTSIDE_PROGRAM_LIMITS",
        "INCOME_UNVERIFIED": "UNABLE_TO_VERIFY_INCOME",
        "NO_CREDIT_SCORE": "NO_CREDIT_FILE",
        "DUPLICATE_APPLICATION": "CREDIT_APPLICATION_INCOMPLETE",
        "TERM_NOT_ALLOWED": "CREDIT_APPLICATION_INCOMPLETE",
        "DOWN_PAYMENT_MISMATCH": "CREDIT_APPLICATION_INCOMPLETE",
        "APPRAISAL_VARIANCE": "CREDIT_APPLICATION_INCOMPLETE",
        "INSUFFICIENT_FUNDS_TO_CLOSE": "INSUFFICIENT_CASH_FOR_DOWN_PAYMENT_AND_CLOSING",
    }
    if decision in (Decision.APPROVE, Decision.APPROVE_WITH_CONDITIONS):
        return []
    codes: list[str] = []
    severities = ("REFER",) if decision is Decision.REFER else ("DECLINE", "LIMIT", "REFER")
    for finding in findings:
        if finding.severity not in severities:
            continue
        reason = mapping.get(finding.code)
        if reason and reason not in codes:
            codes.append(reason)
    if decision is Decision.DECLINE and counteroffer.max_qualifying_amount is not None \
            and "INSUFFICIENT_INCOME_FOR_AMOUNT_OF_CREDIT_REQUESTED" not in codes \
            and "EXCESSIVE_OBLIGATIONS_IN_RELATION_TO_INCOME" in codes:
        codes.append("INSUFFICIENT_INCOME_FOR_AMOUNT_OF_CREDIT_REQUESTED")
    return codes


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, policy: Policy, applications: list[Application], metadata: dict[str, Any]) -> None:
        self.policy = policy
        self.metadata = metadata
        self.lock = threading.RLock()
        self.applications: dict[str, Application] = {}
        for record in applications:
            if record.application_id in self.applications:
                raise ValueError(f"duplicate application id {record.application_id}")
            if record.product not in policy.products:
                raise ValueError(f"{record.application_id}: unknown product {record.product}")
            self.applications[record.application_id] = record
        anchor = metadata.get("anchor_utc")
        self.as_of = (datetime.fromisoformat(str(anchor).replace("Z", "+00:00")) if anchor
                      else utcnow()).astimezone(timezone.utc)
        self.duplicate_of = self._find_duplicates()
        self.decisions: dict[str, DecisionRecord] = {}
        self.views: dict[str, Underwriting] = {}
        for app_id in self.applications:
            self.views[app_id] = self._build(app_id)

    def _find_duplicates(self) -> dict[str, str]:
        """A later application from the same applicant on the same program, inside the window,
        is the duplicate; the earlier file keeps its place in the queue."""
        by_ref: dict[tuple[str, str], list[Application]] = defaultdict(list)
        for record in self.applications.values():
            by_ref[(record.applicant_ref, record.product)].append(record)
        out: dict[str, str] = {}
        window = timedelta(days=settings.duplicate_window_days)
        for group in by_ref.values():
            group.sort(key=lambda a: (a.received_at, a.application_id))
            for index in range(1, len(group)):
                for earlier in group[:index]:
                    if group[index].received_at - earlier.received_at <= window:
                        out[group[index].application_id] = earlier.application_id
                        break
        return out

    def _build(self, app_id: str) -> Underwriting:
        record = self.applications[app_id]
        return underwrite(record, self.policy, self.as_of, self.duplicate_of.get(app_id), None,
                          self.decisions.get(app_id))

    def view(self, app_id: str) -> Underwriting:
        return self.views[app_id]

    def refresh(self, app_id: str) -> Underwriting:
        self.views[app_id] = self._build(app_id)
        return self.views[app_id]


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
    policy = Policy(parse_rows(Product, raw, "products"), RateSheet.model_validate(raw["rate_sheet"]),
                    Assumptions.model_validate(raw["assumptions"]))
    state.engine = Engine(policy, parse_rows(Application, raw, "applications"), raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d applications across %d programs, as_of %s", len(state.engine.applications),
                len(policy.products), state.engine.as_of.isoformat())
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    age = (utcnow() - state.engine.as_of).total_seconds()
    return {"status": "ok", "version": settings.app_version, "applications": len(state.engine.applications),
            "programs": sorted(state.engine.policy.products), "as_of": state.engine.as_of.isoformat(),
            "dataset_age_seconds": int(age), "committed_decisions": len(state.engine.decisions),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# =========================================================================== #
# GET /api/v1/applications/pipeline                                           #
# =========================================================================== #
SORT_KEYS: dict[str, Any] = {
    "received_at": lambda v: (v.received_at, v.application_id),
    "age": lambda v: (-v.age_days, v.application_id),
    "amount": lambda v: (-v.requested_amount, v.application_id),
    "back_dti": lambda v: (-v.capacity.back_end_dti_pct, v.application_id),
    "ltv": lambda v: (-(v.collateral.ltv_pct if v.collateral.ltv_pct is not None else ZERO), v.application_id),
    "credit_score": lambda v: (-(v.credit_score or 0), v.application_id),
    "turn_time": lambda v: (-(v.turn_time_days if v.turn_time_days is not None else Decimal("-1")),
                            v.application_id),
    "note_rate": lambda v: (-v.pricing.note_rate_pct, v.application_id),
    "decision": lambda v: (v.decision.value, v.application_id),
}


def _range_check(label: str, low: Any, high: Any) -> None:
    if low is not None and high is not None and low > high:
        raise api_error(422, "INVALID_RANGE", f"{label} minimum is above its maximum.",
                        {"min": str(low), "max": str(high)})


@app.get("/api/v1/applications/pipeline", response_model=PipelinePage, tags=["pipeline"])
def pipeline(
    _: Annotated[str, Depends(require_api_key)],
    status: Annotated[list[Literal["PENDING", "DECISIONED", "FUNDED", "WITHDRAWN"]] | None, Query()] = None,
    product: Annotated[list[str] | None, Query(max_length=20)] = None,
    loan_purpose: Annotated[list[Literal["PURCHASE", "RATE_TERM_REFI", "CASH_OUT_REFI", "DEBT_CONSOLIDATION",
                                         "OTHER"]] | None, Query()] = None,
    occupancy: Annotated[list[Literal["PRIMARY", "SECOND_HOME", "INVESTMENT"]] | None, Query()] = None,
    decision: Annotated[list[Decision] | None, Query()] = None,
    score_band: Annotated[str | None, Query(max_length=12)] = None,
    min_credit_score: Annotated[int | None, Query(ge=300, le=850)] = None,
    max_credit_score: Annotated[int | None, Query(ge=300, le=850)] = None,
    min_ltv_pct: Annotated[Decimal | None, Query(ge=0, le=300)] = None,
    max_ltv_pct: Annotated[Decimal | None, Query(ge=0, le=300)] = None,
    min_back_dti_pct: Annotated[Decimal | None, Query(ge=0, le=200)] = None,
    max_back_dti_pct: Annotated[Decimal | None, Query(ge=0, le=200)] = None,
    min_age_days: Annotated[Decimal | None, Query(ge=0, le=3650)] = None,
    max_age_days: Annotated[Decimal | None, Query(ge=0, le=3650)] = None,
    max_turn_time_days: Annotated[Decimal | None, Query(ge=0, le=3650)] = None,
    conditions_outstanding: Annotated[bool | None, Query()] = None,
    has_exception: Annotated[bool | None, Query()] = None,
    mortgage_insurance_required: Annotated[bool | None, Query()] = None,
    data_issue: Annotated[str | None, Query(max_length=48)] = None,
    reason_code: Annotated[str | None, Query(max_length=64)] = None,
    qm_status: Annotated[Literal["SAFE_HARBOR", "NON_QM", "NOT_APPLICABLE"] | None, Query()] = None,
    committed_only: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[Literal["received_at", "age", "amount", "back_dti", "ltv", "credit_score", "turn_time",
                               "note_rate", "decision"], Query()] = "age",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PipelinePage:
    _range_check("credit_score", min_credit_score, max_credit_score)
    _range_check("ltv_pct", min_ltv_pct, max_ltv_pct)
    _range_check("back_dti_pct", min_back_dti_pct, max_back_dti_pct)
    _range_check("age_days", min_age_days, max_age_days)
    products = {p.upper() for p in product} if product else None
    if products:
        unknown = sorted(products - set(state.engine.policy.products))
        if unknown:
            raise api_error(404, "PRODUCT_NOT_FOUND", "Unknown product code.",
                            {"unknown": unknown, "allowed": sorted(state.engine.policy.products)})
    statuses = set(status) if status else None
    purposes = set(loan_purpose) if loan_purpose else None
    occupancies = set(occupancy) if occupancy else None
    decisions = {d.value for d in decision} if decision else None
    issue = data_issue.upper() if data_issue else None
    reason = reason_code.upper() if reason_code else None
    rows: list[Underwriting] = []
    with state.engine.lock:
        for view in state.engine.views.values():
            if statuses and view.status not in statuses:
                continue
            if products and view.product not in products:
                continue
            if purposes and view.loan_purpose not in purposes:
                continue
            if occupancies and (view.occupancy is None or view.occupancy not in occupancies):
                continue
            if decisions and view.decision.value not in decisions:
                continue
            if score_band and view.score_band != score_band:
                continue
            if min_credit_score is not None and (view.credit_score is None or view.credit_score < min_credit_score):
                continue
            if max_credit_score is not None and (view.credit_score is None or view.credit_score > max_credit_score):
                continue
            ltv = view.collateral.ltv_pct
            if min_ltv_pct is not None and (ltv is None or ltv < min_ltv_pct):
                continue
            if max_ltv_pct is not None and (ltv is None or ltv > max_ltv_pct):
                continue
            if min_back_dti_pct is not None and view.capacity.back_end_dti_pct < min_back_dti_pct:
                continue
            if max_back_dti_pct is not None and view.capacity.back_end_dti_pct > max_back_dti_pct:
                continue
            if min_age_days is not None and view.age_days < min_age_days:
                continue
            if max_age_days is not None and view.age_days > max_age_days:
                continue
            if max_turn_time_days is not None and (view.turn_time_days is None
                                                   or view.turn_time_days > max_turn_time_days):
                continue
            if conditions_outstanding is not None and view.conditions_outstanding != conditions_outstanding:
                continue
            if has_exception is not None and bool(view.exceptions) != has_exception:
                continue
            if (mortgage_insurance_required is not None
                    and view.collateral.mortgage_insurance_required != mortgage_insurance_required):
                continue
            if issue and issue not in view.data_issues and issue not in view.conditions:
                continue
            if reason and reason not in {r.code for r in view.reason_codes}:
                continue
            if qm_status and view.qm.status != qm_status:
                continue
            if committed_only is not None and (view.committed_decision is not None) != committed_only:
                continue
            rows.append(view)
    rows.sort(key=SORT_KEYS[sort_by])
    window, meta = paginate(rows, page, page_size)
    return PipelinePage(as_of=state.engine.as_of, data=window, pagination=meta, summary=summarize(rows))


def summarize(rows: list[Underwriting]) -> dict[str, Any]:
    total = len(rows)
    by_decision: dict[str, int] = defaultdict(int)
    by_status: dict[str, int] = defaultdict(int)
    by_product: dict[str, int] = defaultdict(int)
    reasons: dict[str, int] = defaultdict(int)
    conditions: dict[str, int] = defaultdict(int)
    issues: dict[str, int] = defaultdict(int)
    qm_counts: dict[str, int] = defaultdict(int)
    turns: list[Decimal] = []
    dtis: list[Decimal] = []
    ltvs: list[Decimal] = []
    scores: list[int] = []
    requested = ZERO
    approved = ZERO
    exceptions = 0
    aged = 0
    for view in rows:
        by_decision[view.decision.value] += 1
        by_status[view.status] += 1
        by_product[view.product] += 1
        qm_counts[view.qm.status] += 1
        for code in view.reason_codes:
            reasons[code.code] += 1
        for code in view.conditions:
            conditions[code] += 1
        for code in view.data_issues:
            issues[code] += 1
        if view.turn_time_days is not None:
            turns.append(view.turn_time_days)
        dtis.append(view.capacity.back_end_dti_pct)
        if view.collateral.ltv_pct is not None:
            ltvs.append(view.collateral.ltv_pct)
        if view.credit_score is not None:
            scores.append(view.credit_score)
        requested += view.requested_amount
        if view.decision in (Decision.APPROVE, Decision.APPROVE_WITH_CONDITIONS):
            approved += view.requested_amount
        elif view.decision is Decision.COUNTER_OFFER and view.counteroffer.max_qualifying_amount is not None:
            approved += view.counteroffer.max_qualifying_amount
        exceptions += bool(view.exceptions)
        aged += view.aged_over_alert

    def mean(values: list[Decimal]) -> Decimal | None:
        return q2(sum(values, ZERO) / Decimal(len(values))) if values else None

    funded = by_status.get("FUNDED", 0)
    decisioned = funded + by_status.get("DECISIONED", 0)
    return {
        "applications_total": total,
        "by_decision": dict(sorted(by_decision.items())),
        "by_status": dict(sorted(by_status.items())),
        "by_product": dict(sorted(by_product.items())),
        "by_qm_status": dict(sorted(qm_counts.items())),
        "decline_and_counter_reason_counts": dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        "condition_counts": dict(sorted(conditions.items(), key=lambda kv: (-kv[1], kv[0]))),
        "data_issue_counts": dict(sorted(issues.items(), key=lambda kv: (-kv[1], kv[0]))),
        "approval_rate_pct": str(ratio_pct(Decimal(by_decision.get("APPROVE", 0)
                                                   + by_decision.get("APPROVE_WITH_CONDITIONS", 0)),
                                           Decimal(total))) if total else None,
        "counteroffer_count": by_decision.get("COUNTER_OFFER", 0),
        "pull_through_pct": str(ratio_pct(Decimal(funded), Decimal(total))) if total else None,
        "decision_to_funding_pct": str(ratio_pct(Decimal(funded), Decimal(decisioned))) if decisioned else None,
        "average_turn_time_days": str(mean(turns)) if turns else None,
        "exception_rate_pct": str(ratio_pct(Decimal(exceptions), Decimal(total))) if total else None,
        "conditions_outstanding": sum(1 for v in rows if v.conditions_outstanding),
        "aged_over_alert": aged,
        "average_back_end_dti_pct": str(mean(dtis)) if dtis else None,
        "average_ltv_pct": str(mean(ltvs)) if ltvs else None,
        "average_credit_score": round(statistics.fmean(scores), 1) if scores else None,
        "requested_amount_total": str(money(requested)),
        "approvable_amount_total": str(money(approved)),
        "committed_decisions": sum(1 for v in rows if v.committed_decision is not None),
    }


# =========================================================================== #
# POST /api/v1/underwriting/decision                                          #
# =========================================================================== #
NON_WAIVABLE_DECLINES = ("CREDIT_SCORE_BELOW_MINIMUM", "MAJOR_DELINQUENCY", "DELINQUENCY_ABOVE_TOLERANCE",
                         "BANKRUPTCY_SEASONING_NOT_MET")


def payload_fingerprint(req: DecisionRequest) -> str:
    body = req.model_dump(mode="json", exclude={"request_id"})
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@app.post("/api/v1/underwriting/decision", response_model=DecisionResponse, tags=["underwriting"])
def underwriting_decision(req: DecisionRequest, actor: Annotated[str, Depends(require_api_key)]) -> DecisionResponse:
    key = str(req.request_id)
    fingerprint = payload_fingerprint(req)
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used for a different payload.",
                            {"request_id": key})
        stored: DecisionResponse = cached["response"]
        return stored.model_copy(update={"idempotent_replay": True})
    engine = state.engine
    with engine.lock:
        record = engine.applications.get(req.application_id)
        if record is None:
            raise api_error(404, "APPLICATION_NOT_FOUND", "Unknown application id.",
                            {"application_id": req.application_id})
        committing = req.mode == "COMMIT"
        if committing and req.application_id in engine.decisions:
            raise api_error(409, "APPLICATION_ALREADY_DECISIONED",
                            "A decision has already been committed for this application.",
                            {"application_id": req.application_id,
                             "decision": engine.decisions[req.application_id].decision.value})
        if committing and record.status != "PENDING":
            raise api_error(409, "APPLICATION_NOT_PENDING",
                            "Only a pending application can be decisioned.",
                            {"application_id": req.application_id, "status": record.status})
        engine_view = underwrite(record, engine.policy, engine.as_of, engine.duplicate_of.get(req.application_id),
                                 req.income_components, engine.decisions.get(req.application_id))
        if req.override is not None:
            if req.override.decision in (Decision.APPROVE, Decision.APPROVE_WITH_CONDITIONS):
                blocked = [f.code for f in engine_view.findings
                           if f.severity == "DECLINE" and f.code in NON_WAIVABLE_DECLINES]
                if blocked:
                    raise api_error(422, "OVERRIDE_NOT_PERMITTED",
                                    "An approval cannot be overridden over a non-waivable credit decline.",
                                    {"findings": blocked, "allowed": [Decision.REFER.value,
                                                                      Decision.COUNTER_OFFER.value,
                                                                      Decision.DECLINE.value]})
            if req.override.decision is engine_view.decision:
                raise api_error(422, "OVERRIDE_REDUNDANT",
                                "The override repeats the engine decision.",
                                {"decision": engine_view.decision.value})
        if committing and req.override is None and engine_view.decision is Decision.REFER:
            raise api_error(422, "DECISION_NOT_COMMITTABLE",
                            "The file cannot be decisioned until the referral conditions are cleared.",
                            {"data_issues": engine_view.data_issues})
        result = underwrite(record, engine.policy, engine.as_of, engine.duplicate_of.get(req.application_id),
                            req.income_components, engine.decisions.get(req.application_id), req.override) \
            if req.override is not None else engine_view
        committed = False
        if committing:
            now = utcnow()
            approved: Decimal | None = None
            if result.decision in (Decision.APPROVE, Decision.APPROVE_WITH_CONDITIONS):
                approved = result.requested_amount
            elif result.decision is Decision.COUNTER_OFFER:
                approved = result.counteroffer.max_qualifying_amount
            decision_record = DecisionRecord(
                decision=result.decision, committed_at=now, committed_by=actor, request_id=req.request_id,
                approved_amount=approved,
                note_rate_pct=(result.counteroffer.note_rate_pct if result.decision is Decision.COUNTER_OFFER
                               and result.counteroffer.note_rate_pct is not None else result.pricing.note_rate_pct)
                if approved is not None else None,
                reason_codes=[r.code for r in result.reason_codes], conditions=list(result.conditions),
                overridden=req.override is not None, note=req.note or (req.override.justification
                                                                       if req.override else None))
            engine.applications[req.application_id] = record.model_copy(
                update={"status": "DECISIONED", "decisioned_at": now, "status_changed_at": now})
            engine.decisions[req.application_id] = decision_record
            result = result.model_copy(update={"committed_decision": decision_record})
            engine.refresh(req.application_id)
            committed = True
    response = DecisionResponse(request_id=req.request_id, idempotent_replay=False, committed=committed,
                                mode=req.mode, as_of=engine.as_of, result=result,
                                overridden=req.override is not None, engine_decision=engine_view.decision,
                                note=req.note)
    state.idempotency.put(key, {"fingerprint": fingerprint, "response": response})
    logger.info("underwrite %s %s mode=%s decision=%s engine=%s back_dti=%s ltv=%s rate=%s committed=%s actor=%s",
                req.request_id, req.application_id, req.mode, result.decision.value, engine_view.decision.value,
                result.capacity.back_end_dti_pct, result.collateral.ltv_pct, result.pricing.note_rate_pct,
                committed, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
