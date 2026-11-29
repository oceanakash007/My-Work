"""
app.py -- Property Assessment Equity & Appeals
===============================================

FastAPI + Pydantic v2 service for a fictional county assessor's office. It
measures the quality of the assessment roll with a ratio study and it decides
taxpayer appeals on comparable sales.

* **Ratio study.** The assessment ratio is the assessed value over the sale
  price of an arm's-length transfer, time-adjusted to the assessment date with
  the market area's own monthly trend. Following the *IAAO Standard on Ratio
  Studies*, each stratum reports the **median ratio** (the level of assessment),
  the **coefficient of dispersion** (the average absolute deviation from the
  median, as a percentage of the median -- horizontal equity), the
  **price-related differential** (mean ratio over value-weighted mean ratio) and
  the **price-related bias** coefficient from the regression of percentage
  deviation from the median on the base-two logarithm of a value proxy (both
  measures of vertical equity). The acceptance ranges are 0.90 to 1.10 for the
  level, 0.98 to 1.03 for the differential, minus 0.05 to plus 0.05 for the
  bias, and a dispersion range that depends on the class and on whether the
  market area is homogeneous.

* **Sales validation.** Non-arm's-length transfers -- family, foreclosure,
  short sale, estate, quitclaim, related party, partial interest, trade and
  government conveyances -- are excluded before the study runs, and the
  exclusions are reported with their reason. Statistics are published both
  untrimmed and trimmed at an interquartile multiple, so the reader can see
  what the outliers did.

* **Sales chasing.** Reassessing only the parcels that sold produces an
  implausibly tight ratio distribution beside a loose one everywhere else. The
  service compares the sold parcels' ratio dispersion with the unsold parcels'
  dispersion against the independent mass-appraisal model and reports the
  stratum when the two cannot both be true.

* **Three approaches to value.** Sales comparison adjusts each comparable to
  the subject for time, living area, lot area, age, quality, condition,
  bathrooms and garage stalls, rejects any comparable outside the net and gross
  adjustment limits, and reconciles the survivors weighted by the inverse of
  their gross adjustment. The cost approach is replacement cost new less
  physical (age-life), functional and external depreciation, plus land. The
  income approach is net operating income over the capitalisation rate, after
  vacancy, collection loss and operating expenses.

* **The remedy.** A taxpayer is entitled to the **median level of assessment**
  of the parcel's own stratum, not to a perfect value, so the indicated
  assessment is the indicated value at the stratum's median ratio. The tax
  change follows from the mill rate after exemptions and the assessment-increase
  cap.

Endpoints
---------
GET  /api/v1/parcels/equity    Ratio study and equity analysis of the assessment roll.
POST /api/v1/appeals/evaluate  Evaluate an appeal on comparable sales (REVIEW/DECIDE).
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
from datetime import date, datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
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
DEV_API_KEY = "dev-assess-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``ASSESS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="ASSESS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set ASSESS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Property Assessment Equity & Appeals"
    dataset_path: Path = BASE_DIR / "assessment_roll.json"
    chase_max_sold_cod: float = Field(default=4.0, gt=0, le=50)
    chase_min_unsold_cod: float = Field(default=6.0, gt=0, le=50)
    chase_ratio_factor: float = Field(default=0.5, gt=0, le=1)
    chase_min_unsold: int = Field(default=8, ge=2, le=200)
    bootstrap_confidence: float = Field(default=0.95, gt=0.5, lt=1)
    max_comparables: int = Field(default=8, ge=1, le=40)
    max_appeal_rows: int = Field(default=500, ge=1, le=5000)


settings = Settings()
logger = configure_logging("assess")

HUNDRED = Decimal("100")
THOUSAND = Decimal("1000")

FLAGS = {
    "RATIO_HIGH": "The assessment is above the band around the target level, on the evidence of "
                  "this parcel's own arm's-length sale.",
    "RATIO_LOW": "The assessment is below the band around the target level, on the evidence of "
                 "this parcel's own arm's-length sale.",
    "SALE_EXCLUDED_FROM_STUDY": "The transfer is not arm's length and does not enter the ratio study.",
    "CLASS_MISMATCH": "The recorded property class contradicts the parcel's own record.",
    "EXEMPTION_INELIGIBLE": "A claimed exemption does not meet its eligibility rule.",
    "LIVING_AREA_IMPLAUSIBLE": "The recorded living area moved without a permit to explain it.",
    "NO_VALID_SALE": "There is no arm's-length sale in the study period, so no ratio is observable.",
    "ASSESSMENT_CAP_BREACHED": "The taxable value rose faster than the statutory cap allows.",
    "STRATUM_LEVEL_OUT_OF_RANGE": "The parcel's stratum is assessed outside the acceptable level.",
    "STRATUM_HIGH_DISPERSION": "The parcel's stratum fails the coefficient-of-dispersion range.",
    "STRATUM_REGRESSIVE": "The parcel's stratum is vertically inequitable: higher-value parcels "
                          "carry a lower ratio.",
    "STRATUM_PROGRESSIVE": "The parcel's stratum is vertically inequitable: lower-value parcels "
                           "carry a lower ratio.",
    "STRATUM_SALE_CHASING": "The sold parcels in this stratum track their sale prices far more "
                            "closely than the unsold parcels track the model.",
}
PARCEL_FLAGS = frozenset({"RATIO_HIGH", "RATIO_LOW", "SALE_EXCLUDED_FROM_STUDY", "CLASS_MISMATCH",
                          "EXEMPTION_INELIGIBLE", "LIVING_AREA_IMPLAUSIBLE", "NO_VALID_SALE",
                          "ASSESSMENT_CAP_BREACHED"})


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Jurisdiction(StrictModel):
    name: str
    state: str
    assessment_date: date
    tax_year: int = Field(ge=1900, le=2200)
    study_period_months: int = Field(ge=1, le=120)
    target_level_of_assessment: float = Field(gt=0, le=2)
    mill_rate_per_1000: Decimal = Field(gt=0)
    assessment_increase_cap_pct: float = Field(ge=0, le=100)
    appeal_tolerance_pct: float = Field(ge=0, le=100)
    standard: str
    iaao_median_range: list[float] = Field(min_length=2, max_length=2)
    iaao_prd_range: list[float] = Field(min_length=2, max_length=2)
    iaao_prb_range: list[float] = Field(min_length=2, max_length=2)
    minimum_ratio_study_sample: int = Field(ge=2, le=500)
    minimum_prd_sample: int = Field(ge=2, le=500)
    ratio_flag_band: float = Field(gt=0, le=1)
    living_area_change_tolerance: float = Field(gt=0, le=1)
    prb_t_statistic_threshold: float = Field(gt=0, le=10)
    iaao_cod_high_homogeneous_residential: float = Field(gt=0, le=100)
    outlier_trim_iqr_multiple: float = Field(gt=0, le=10)
    notes: str


class Neighbourhood(StrictModel):
    neighbourhood: str = Field(pattern=r"^NBHD-\d{2}$")
    name: str
    homogeneous: bool
    monthly_market_trend: float = Field(ge=-0.1, le=0.1)
    land_rate_per_sf: Decimal = Field(ge=0)
    location_factor: float = Field(gt=0, le=5)
    median_value: Decimal = Field(gt=0)


class PropertyClass(StrictModel):
    property_class: str
    name: str
    kind: Literal["RESIDENTIAL", "INCOME", "LAND"]
    economic_life_years: int = Field(ge=0, le=200)
    replacement_cost_new_per_sf: Decimal = Field(ge=0)
    typical_rent_per_sf_year: Decimal = Field(ge=0)
    typical_expense_ratio_pct: float = Field(ge=0, le=100)
    typical_vacancy_pct: float = Field(ge=0, le=100)
    typical_cap_rate_pct: float = Field(ge=0, le=100)
    iaao_cod_low: float = Field(ge=0, le=100)
    iaao_cod_high: float = Field(gt=0, le=100)


class ValidityCode(StrictModel):
    code: str
    description: str
    arms_length: bool


class ExemptionType(StrictModel):
    code: str
    name: str
    amount: Decimal = Field(ge=0)
    requires_owner_occupied: bool
    requires_residential: bool
    min_age: int | None = Field(default=None, ge=0, le=130)
    income_limit: Decimal | None = Field(default=None, ge=0)
    requires_veteran: bool
    requires_agricultural: bool
    requires_institutional: bool
    note: str


class AdjustmentLimits(StrictModel):
    net_adjustment_limit_pct: float = Field(gt=0, le=100)
    gross_adjustment_limit_pct: float = Field(gt=0, le=200)
    min_comparables: int = Field(ge=1, le=20)
    max_comparables: int = Field(ge=1, le=40)
    max_sale_age_months: int = Field(ge=1, le=120)
    living_area_rate_per_sf: Decimal = Field(ge=0)
    lot_area_rate_per_sf: Decimal = Field(ge=0)
    age_rate_per_year_pct: float = Field(ge=0, le=10)
    quality_rate_per_step_pct: float = Field(ge=0, le=50)
    condition_rate_per_step_pct: float = Field(ge=0, le=50)
    bathroom_rate: Decimal = Field(ge=0)
    garage_stall_rate: Decimal = Field(ge=0)
    note: str


class TrendPoint(StrictModel):
    month: str
    months_before_assessment: int = Field(ge=0)
    index: float = Field(gt=0)


class Sale(StrictModel):
    sale_date: date
    sale_price: Decimal = Field(gt=0)
    validity_code: str
    instrument: str
    months_before_assessment: int = Field(ge=0)
    verified: bool


class IncomeInputs(StrictModel):
    rentable_area_sf: int = Field(ge=0)
    market_rent_per_sf_year: Decimal = Field(ge=0)
    vacancy_and_collection_loss_pct: float = Field(ge=0, le=100)
    operating_expense_ratio_pct: float = Field(ge=0, le=100)
    capitalisation_rate_pct: float = Field(gt=0, le=100)


class CostInputs(StrictModel):
    replacement_cost_new_per_sf: Decimal = Field(ge=0)
    economic_life_years: int = Field(gt=0, le=200)
    effective_age_years: int = Field(ge=0, le=200)
    functional_obsolescence_pct: float = Field(ge=0, le=100)
    external_obsolescence_pct: float = Field(ge=0, le=100)


class Parcel(StrictModel):
    parcel_id: str = Field(pattern=r"^PAR-\d{6}$")
    situs_address: str
    neighbourhood: str
    property_class: str
    owner_name: str
    owner_occupied: bool
    owner_age: int | None = Field(default=None, ge=0, le=130)
    owner_annual_income: Decimal | None = Field(default=None, ge=0)
    veteran_disability_rating_pct: int = Field(ge=0, le=100)
    agricultural_use: bool
    institutional_use: bool
    year_built: int | None = Field(default=None, ge=1600, le=2200)
    living_area_sf: int = Field(ge=0)
    prior_year_living_area_sf: int = Field(ge=0)
    permitted_addition_sf: int = Field(ge=0)
    lot_area_sf: int = Field(ge=0)
    bedrooms: int = Field(ge=0)
    bathrooms: float = Field(ge=0)
    garage_stalls: int = Field(ge=0)
    quality_grade: str
    condition_grade: str
    land_assessed_value: Decimal = Field(ge=0)
    improvement_assessed_value: Decimal = Field(ge=0)
    total_assessed_value: Decimal = Field(gt=0)
    prior_year_assessed_value: Decimal = Field(ge=0)
    prior_year_taxable_value: Decimal = Field(ge=0)
    mass_appraisal_model_value: Decimal = Field(gt=0)
    exemptions_claimed: list[str]
    sale: Sale | None = None
    income: IncomeInputs | None = None
    cost: CostInputs | None = None
    appeal_filed: bool
    synthetic_scenario: str
    synthetic_expected_flags: list[str]
    synthetic_true_market_value: Decimal


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class RatioView(BaseModel):
    observable: bool
    reason: str | None
    sale_date: date | None
    sale_price: Decimal | None
    validity_code: str | None
    arms_length: bool | None
    months_before_assessment: int | None
    time_adjustment_index: float | None
    time_adjusted_price: Decimal | None
    assessment_ratio: float | None
    ratio_band_low: float
    ratio_band_high: float


class ExemptionCheck(BaseModel):
    code: str
    name: str
    eligible: bool
    reason: str
    amount: Decimal


class TaxView(BaseModel):
    assessed_value: Decimal
    exemption_total: Decimal
    taxable_before_cap: Decimal
    cap_limit: Decimal
    taxable_value: Decimal
    cap_applied: bool
    mill_rate_per_1000: Decimal
    tax: Decimal


class StratumRef(BaseModel):
    stratum_key: str
    level: str
    sample_size: int
    median_ratio: float | None
    cod: float | None
    prd: float | None
    prb: float | None
    compliant: bool | None


class ParcelRow(BaseModel):
    parcel_id: str
    situs_address: str
    neighbourhood: str
    neighbourhood_name: str
    property_class: str
    property_class_kind: str
    owner_name: str
    year_built: int | None
    living_area_sf: int
    lot_area_sf: int
    quality_grade: str
    condition_grade: str
    land_assessed_value: Decimal
    improvement_assessed_value: Decimal
    total_assessed_value: Decimal
    mass_appraisal_model_value: Decimal
    model_ratio: float
    ratio: RatioView
    exemptions: list[ExemptionCheck]
    tax: TaxView
    stratum: StratumRef
    appeal_filed: bool
    appeal_decided: bool
    appeal_outcome: str | None
    stipulated_value: Decimal | None
    flags: list[str]
    flag_notes: list[str]


class StratumStats(BaseModel):
    stratum_key: str
    level: str
    property_class: str
    neighbourhood: str | None
    homogeneous: bool | None
    parcels: int
    sales_in_period: int
    excluded_sales: int
    exclusion_reasons: dict[str, int]
    sample_size: int
    sample_adequate: bool
    median_ratio: float | None
    median_confidence_interval: list[float] | None
    mean_ratio: float | None
    weighted_mean_ratio: float | None
    cod: float | None
    cod_trimmed: float | None
    trimmed_sample_size: int
    prd: float | None
    prb: float | None
    prb_t_statistic: float | None
    cod_range: list[float]
    level_verdict: str
    cod_verdict: str
    prd_verdict: str
    prb_verdict: str
    vertical_equity: str
    sale_chasing: str
    sold_model_cod: float | None
    unsold_model_cod: float | None
    compliant: bool
    findings: list[str]


class EquityPage(BaseModel):
    assessment_date: date
    tax_year: int
    standard: str
    target_level_of_assessment: float
    data: list[ParcelRow]
    pagination: PageMeta
    summary: dict[str, Any]


class ComparableInput(StrictModel):
    parcel_id: str = Field(pattern=r"^PAR-\d{6}$")
    note: str | None = Field(default=None, max_length=200)


class AppealRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["REVIEW", "DECIDE"] = "REVIEW"
    parcel_id: str = Field(pattern=r"^PAR-\d{6}$")
    appellant: str = Field(min_length=2, max_length=120)
    basis: Literal["OVERVALUATION", "INEQUITY", "CLASSIFICATION", "EXEMPTION", "DATA_ERROR"]
    comparables: list[ComparableInput] = Field(min_length=1, max_length=40)
    requested_value: Decimal | None = Field(default=None, gt=0, max_digits=14, decimal_places=2)
    corrected_living_area_sf: int | None = Field(default=None, ge=0, le=1_000_000)
    income_override: IncomeInputs | None = None
    decision: Literal["SUSTAIN", "REDUCE", "INCREASE", "STIPULATE"] | None = None
    hearing_date: date | None = None
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "AppealRequest":
        ids = [c.parcel_id for c in self.comparables]
        if len(set(ids)) != len(ids):
            raise ValueError("comparable parcels must be distinct")
        if self.parcel_id in ids:
            raise ValueError("the subject parcel cannot be its own comparable")
        if self.mode == "DECIDE" and self.decision is None:
            raise ValueError("a decision is required when committing an appeal")
        return self


class AdjustmentLine(BaseModel):
    attribute: str
    subject: str
    comparable: str
    amount: Decimal
    basis: str


class ComparableResult(BaseModel):
    parcel_id: str
    situs_address: str
    neighbourhood: str
    sale_date: date | None
    sale_price: Decimal | None
    validity_code: str | None
    months_before_assessment: int | None
    time_adjusted_price: Decimal | None
    adjustments: list[AdjustmentLine]
    net_adjustment: Decimal
    gross_adjustment: Decimal
    net_adjustment_pct: float | None
    gross_adjustment_pct: float | None
    adjusted_value: Decimal | None
    weight: float | None
    accepted: bool
    rejection_reason: str | None


class ApproachResult(BaseModel):
    approach: str
    applicable: bool
    indicated_value: Decimal | None
    weight: float
    workings: dict[str, Any]


class AppealResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    parcel_id: str
    appellant: str
    basis: str
    evaluated_at: datetime
    assessment_date: date
    current_assessed_value: Decimal
    comparables: list[ComparableResult]
    comparables_accepted: int
    approaches: list[ApproachResult]
    reconciled_value: Decimal
    stratum: StratumRef
    equalised_assessment: Decimal
    indicated_change: Decimal
    indicated_change_pct: float
    appeal_tolerance_pct: float
    change_warranted: bool
    burden_of_proof_met: bool
    recommended_action: str
    decision: str | None
    stipulated_value: Decimal | None
    tax_before: TaxView
    tax_after: TaxView
    tax_change: Decimal
    warnings: list[str]


# =========================================================================== #
# Statistics                                                                  #
# =========================================================================== #
def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(len(ordered) - 1, low + 1)
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def coefficient_of_dispersion(ratios: list[float]) -> float | None:
    """IAAO: the average absolute deviation from the median, as a percentage of the median."""
    if len(ratios) < 2:
        return None
    med = median(ratios)
    if med == 0:
        return None
    return round(100.0 * (sum(abs(r - med) for r in ratios) / len(ratios)) / med, 4)


def price_related_differential(pairs: list[tuple[float, float]]) -> float | None:
    """IAAO: the mean ratio over the value-weighted mean ratio. Above 1.03 is regressive."""
    if len(pairs) < 2:
        return None
    total_price = sum(price for _r, price in pairs)
    if total_price <= 0:
        return None
    mean_ratio = statistics.fmean([r for r, _p in pairs])
    weighted = sum(r * p for r, p in pairs) / total_price
    if weighted == 0:
        return None
    return round(mean_ratio / weighted, 6)


def price_related_bias(pairs: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    """IAAO PRB: regress the percentage deviation from the median on log2 of a value proxy.

    The proxy averages the sale price with the assessed value restated at the median level, so
    that measurement error in the sale price does not drive the slope by itself.
    """
    if len(pairs) < 3:
        return None, None
    med = median([r for r, _p in pairs])
    if med <= 0:
        return None, None
    xs: list[float] = []
    ys: list[float] = []
    for ratio, price in pairs:
        proxy = (ratio * price / med + price) / 2.0
        if proxy <= 0:
            continue
        xs.append(math.log(proxy) / math.log(2.0))
        ys.append((ratio - med) / med)
    if len(xs) < 3:
        return None, None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    denominator = sum((x - mean_x) ** 2 for x in xs)
    if denominator <= 0:
        return None, None
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denominator
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    degrees = len(xs) - 2
    if degrees <= 0:
        return round(slope, 6), None
    standard_error = math.sqrt(sum(e * e for e in residuals) / degrees / denominator)
    t_statistic = slope / standard_error if standard_error > 0 else 0.0
    return round(slope, 6), round(t_statistic, 4)


def median_confidence_interval(values: list[float], confidence: float) -> list[float] | None:
    """Distribution-free order-statistic interval for the median (IAAO appendix E)."""
    n = len(values)
    if n < 6:
        return None
    ordered = sorted(values)
    z = 1.959964 if confidence >= 0.95 else 1.644854
    spread = z * math.sqrt(n) / 2.0
    lower = max(0, int(math.floor(n / 2.0 - spread)))
    upper = min(n - 1, int(math.ceil(n / 2.0 + spread)) - 1)
    if lower > upper:
        return None
    return [round(ordered[lower], 6), round(ordered[upper], 6)]


def trim_outliers(ratios: list[float], multiple: float) -> list[float]:
    """Drop ratios beyond the interquartile multiple, and say what is left."""
    if len(ratios) < 4:
        return list(ratios)
    q1 = quantile(ratios, 0.25)
    q3 = quantile(ratios, 0.75)
    span = q3 - q1
    low = q1 - multiple * span
    high = q3 + multiple * span
    return [r for r in ratios if low <= r <= high]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Sample:
    """One arm's-length observation in the ratio study."""

    __slots__ = ("parcel_id", "ratio", "adjusted_price", "assessed")

    def __init__(self, parcel_id: str, ratio: float, adjusted_price: float, assessed: float) -> None:
        self.parcel_id = parcel_id
        self.ratio = ratio
        self.adjusted_price = adjusted_price
        self.assessed = assessed


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.jurisdiction = Jurisdiction.model_validate(raw["jurisdiction"])
        self.neighbourhoods = {n.neighbourhood: n for n in parse_rows(Neighbourhood, raw,
                                                                      "neighbourhoods")}
        self.classes = {c.property_class: c for c in parse_rows(PropertyClass, raw,
                                                                "property_classes")}
        self.validity = {v.code: v for v in parse_rows(ValidityCode, raw, "sale_validity_codes")}
        self.exemptions = {e.code: e for e in parse_rows(ExemptionType, raw, "exemption_types")}
        self.limits = AdjustmentLimits.model_validate(raw["adjustment_limits"])
        self.trend = {t.months_before_assessment: t for t in parse_rows(TrendPoint, raw,
                                                                        "market_trend")}
        self.parcels = {p.parcel_id: p for p in parse_rows(Parcel, raw, "parcels")}
        self.as_of = self.jurisdiction.assessment_date
        self.lock = threading.RLock()
        self.decisions: dict[str, dict[str, Any]] = {}
        self.version = 0
        for parcel in self.parcels.values():
            if parcel.neighbourhood not in self.neighbourhoods:
                raise ValueError(f"{parcel.parcel_id}: unknown neighbourhood")
            if parcel.property_class not in self.classes:
                raise ValueError(f"{parcel.parcel_id}: unknown property class")
            if parcel.sale is not None and parcel.sale.validity_code not in self.validity:
                raise ValueError(f"{parcel.parcel_id}: unknown sale validity code")
        self._rebuild()

    # ------------------------------------------------------------------ #
    def time_adjust(self, parcel: Parcel) -> tuple[float, Decimal] | None:
        """Bring a sale price forward to the assessment date on the market area's own trend."""
        sale = parcel.sale
        if sale is None:
            return None
        trend = self.neighbourhoods[parcel.neighbourhood].monthly_market_trend
        index = round((1.0 + trend) ** sale.months_before_assessment, 6)
        return index, (sale.sale_price * Decimal(str(index))).quantize(CENT, rounding=ROUND_HALF_UP)

    def ratio_view(self, parcel: Parcel) -> RatioView:
        band = self.jurisdiction.ratio_flag_band
        target = self.jurisdiction.target_level_of_assessment
        low = round(target * (1.0 - band), 6)
        high = round(target * (1.0 + band), 6)
        sale = parcel.sale
        if sale is None:
            return RatioView(observable=False, reason="No transfer in the study period.",
                             sale_date=None, sale_price=None, validity_code=None, arms_length=None,
                             months_before_assessment=None, time_adjustment_index=None,
                             time_adjusted_price=None, assessment_ratio=None,
                             ratio_band_low=low, ratio_band_high=high)
        code = self.validity[sale.validity_code]
        index, adjusted = self.time_adjust(parcel)
        if not code.arms_length:
            return RatioView(observable=False, reason=f"{code.description}; excluded from the study.",
                             sale_date=sale.sale_date, sale_price=sale.sale_price,
                             validity_code=sale.validity_code, arms_length=False,
                             months_before_assessment=sale.months_before_assessment,
                             time_adjustment_index=index, time_adjusted_price=adjusted,
                             assessment_ratio=None, ratio_band_low=low, ratio_band_high=high)
        ratio = round(float(parcel.total_assessed_value / adjusted), 6) if adjusted > 0 else None
        return RatioView(observable=True, reason=None, sale_date=sale.sale_date,
                         sale_price=sale.sale_price, validity_code=sale.validity_code,
                         arms_length=True, months_before_assessment=sale.months_before_assessment,
                         time_adjustment_index=index, time_adjusted_price=adjusted,
                         assessment_ratio=ratio, ratio_band_low=low, ratio_band_high=high)

    # ------------------------------------------------------------------ #
    def _rebuild(self) -> None:
        """Build every stratum's ratio study from the current roll."""
        samples: dict[tuple[str, str | None], list[Sample]] = defaultdict(list)
        parcels_in: dict[tuple[str, str | None], int] = defaultdict(int)
        sales_in: dict[tuple[str, str | None], int] = defaultdict(int)
        excluded: dict[tuple[str, str | None], dict[str, int]] = defaultdict(lambda: defaultdict(int))
        unsold_model: dict[tuple[str, str | None], list[float]] = defaultdict(list)
        sold_model: dict[tuple[str, str | None], list[float]] = defaultdict(list)
        for parcel in self.parcels.values():
            assessed = float(self.assessed_value(parcel))
            model_ratio = assessed / float(parcel.mass_appraisal_model_value)
            for key in ((parcel.property_class, parcel.neighbourhood), (parcel.property_class, None)):
                parcels_in[key] += 1
                view = self.ratio_view(parcel)
                if parcel.sale is not None:
                    sales_in[key] += 1
                    if view.observable and view.assessment_ratio is not None:
                        samples[key].append(Sample(parcel.parcel_id, view.assessment_ratio,
                                                   float(view.time_adjusted_price), assessed))
                        sold_model[key].append(model_ratio)
                    else:
                        excluded[key][parcel.sale.validity_code] += 1
                else:
                    unsold_model[key].append(model_ratio)
        self.strata: dict[str, StratumStats] = {}
        for key in sorted(parcels_in, key=lambda k: (k[0], k[1] or "")):
            stats = self._stratum(key, samples[key], parcels_in[key], sales_in[key],
                                  dict(excluded[key]), sold_model[key], unsold_model[key])
            self.strata[stats.stratum_key] = stats
        self._rows: dict[str, ParcelRow] = {}

    def _stratum(self, key: tuple[str, str | None], samples: list[Sample], parcels: int,
                 sales: int, excluded: dict[str, int], sold_model: list[float],
                 unsold_model: list[float]) -> StratumStats:
        cls, nbhd = key
        stratum_key = f"{cls}|{nbhd}" if nbhd else cls
        level = "CLASS_NEIGHBOURHOOD" if nbhd else "CLASS"
        info = self.classes[cls]
        homogeneous = self.neighbourhoods[nbhd].homogeneous if nbhd else None
        cod_low = info.iaao_cod_low
        cod_high = info.iaao_cod_high
        if info.kind == "RESIDENTIAL" and homogeneous:
            # IAAO: newer, homogeneous residential areas are held to the tighter range.
            cod_high = min(cod_high, self.jurisdiction.iaao_cod_high_homogeneous_residential)
        ratios = [s.ratio for s in samples]
        pairs = [(s.ratio, s.adjusted_price) for s in samples]
        n = len(ratios)
        adequate = n >= self.jurisdiction.minimum_ratio_study_sample
        med = round(median(ratios), 6) if n else None
        interval = median_confidence_interval(ratios, settings.bootstrap_confidence) if n else None
        mean_ratio = round(statistics.fmean(ratios), 6) if n else None
        total_price = sum(p for _r, p in pairs)
        weighted = round(sum(r * p for r, p in pairs) / total_price, 6) if total_price > 0 else None
        cod = coefficient_of_dispersion(ratios)
        trimmed = trim_outliers(ratios, self.jurisdiction.outlier_trim_iqr_multiple)
        cod_trim = coefficient_of_dispersion(trimmed)
        prd = price_related_differential(pairs) if n >= self.jurisdiction.minimum_prd_sample else None
        prb, t_statistic = price_related_bias(pairs) if adequate else (None, None)

        findings: list[str] = []
        low_level, high_level = self.jurisdiction.iaao_median_range
        if not adequate:
            level_verdict = cod_verdict = prd_verdict = prb_verdict = "INSUFFICIENT_SAMPLE"
            vertical = "INSUFFICIENT_SAMPLE"
        else:
            if med is not None and low_level <= med <= high_level:
                level_verdict = "IN_RANGE"
            else:
                level_verdict = "OUT_OF_RANGE"
                findings.append(f"The level of assessment is {med}, outside {low_level} to "
                                f"{high_level}.")
            if cod is not None and cod_low <= cod <= cod_high:
                cod_verdict = "IN_RANGE"
            else:
                cod_verdict = "OUT_OF_RANGE"
                findings.append(f"The coefficient of dispersion is {cod}, outside {cod_low} to "
                                f"{cod_high} for this class and market area.")
            if prd is None:
                prd_verdict = "INSUFFICIENT_SAMPLE"
            elif self.jurisdiction.iaao_prd_range[0] <= prd <= self.jurisdiction.iaao_prd_range[1]:
                prd_verdict = "IN_RANGE"
            else:
                prd_verdict = "REGRESSIVE" if prd > self.jurisdiction.iaao_prd_range[1] \
                    else "PROGRESSIVE"
                findings.append(f"The price-related differential is {prd}; the stratum is "
                                f"{prd_verdict.lower()}.")
            significant = t_statistic is not None and \
                abs(t_statistic) >= self.jurisdiction.prb_t_statistic_threshold
            if prb is None:
                prb_verdict = "INSUFFICIENT_SAMPLE"
            elif not significant:
                prb_verdict = "NOT_SIGNIFICANT"
            elif self.jurisdiction.iaao_prb_range[0] <= prb <= self.jurisdiction.iaao_prb_range[1]:
                prb_verdict = "IN_RANGE"
            else:
                prb_verdict = "REGRESSIVE" if prb < self.jurisdiction.iaao_prb_range[0] \
                    else "PROGRESSIVE"
                findings.append(f"The price-related bias is {prb} (t = {t_statistic}); the stratum "
                                f"is {prb_verdict.lower()}.")
            if "REGRESSIVE" in (prd_verdict, prb_verdict):
                vertical = "REGRESSIVE"
            elif "PROGRESSIVE" in (prd_verdict, prb_verdict):
                vertical = "PROGRESSIVE"
            else:
                vertical = "EQUITABLE"

        sold_cod = coefficient_of_dispersion(sold_model)
        unsold_cod = coefficient_of_dispersion(unsold_model)
        chasing = "NOT_TESTED"
        if adequate and len(unsold_model) >= settings.chase_min_unsold and cod is not None \
                and unsold_cod is not None:
            # Assessments cannot track sale prices this closely while being this loose on
            # everything that did not sell; the difference is the signature of sales chasing.
            if cod <= settings.chase_max_sold_cod and unsold_cod >= settings.chase_min_unsold_cod \
                    and cod < unsold_cod * settings.chase_ratio_factor:
                chasing = "SUSPECTED"
                findings.append(f"Sold parcels disperse by {cod} per cent around their sale prices "
                                f"while unsold parcels disperse by {unsold_cod} per cent around the "
                                "model; this is the signature of sales chasing.")
            else:
                chasing = "NOT_INDICATED"
        compliant = adequate and level_verdict == "IN_RANGE" and cod_verdict == "IN_RANGE" \
            and prd_verdict in ("IN_RANGE", "INSUFFICIENT_SAMPLE") \
            and prb_verdict in ("IN_RANGE", "NOT_SIGNIFICANT", "INSUFFICIENT_SAMPLE") \
            and chasing != "SUSPECTED"
        return StratumStats(
            stratum_key=stratum_key, level=level, property_class=cls, neighbourhood=nbhd,
            homogeneous=homogeneous, parcels=parcels, sales_in_period=sales,
            excluded_sales=sum(excluded.values()), exclusion_reasons=dict(sorted(excluded.items())),
            sample_size=n, sample_adequate=adequate, median_ratio=med,
            median_confidence_interval=interval, mean_ratio=mean_ratio, weighted_mean_ratio=weighted,
            cod=cod, cod_trimmed=cod_trim, trimmed_sample_size=len(trimmed), prd=prd, prb=prb,
            prb_t_statistic=t_statistic, cod_range=[cod_low, cod_high], level_verdict=level_verdict,
            cod_verdict=cod_verdict, prd_verdict=prd_verdict, prb_verdict=prb_verdict,
            vertical_equity=vertical, sale_chasing=chasing, sold_model_cod=sold_cod,
            unsold_model_cod=unsold_cod, compliant=compliant, findings=findings)

    # ------------------------------------------------------------------ #
    def assessed_value(self, parcel: Parcel) -> Decimal:
        """The assessment on the roll, or the stipulated value where an appeal changed it."""
        decided = self.decisions.get(parcel.parcel_id)
        if decided is not None and decided.get("stipulated_value") is not None:
            return Decimal(decided["stipulated_value"])
        return parcel.total_assessed_value

    def stratum_for(self, parcel: Parcel) -> StratumStats:
        """The narrowest stratum with an adequate sample: class and market area, else class."""
        narrow = self.strata.get(f"{parcel.property_class}|{parcel.neighbourhood}")
        if narrow is not None and narrow.sample_adequate:
            return narrow
        return self.strata[parcel.property_class]

    def exemption_checks(self, parcel: Parcel) -> list[ExemptionCheck]:
        info = self.classes[parcel.property_class]
        out: list[ExemptionCheck] = []
        for code in parcel.exemptions_claimed:
            rule = self.exemptions[code]
            reasons: list[str] = []
            if rule.requires_owner_occupied and not parcel.owner_occupied:
                reasons.append("the parcel is not owner-occupied")
            if rule.requires_residential and info.kind != "RESIDENTIAL":
                reasons.append(f"the class {parcel.property_class} is not residential")
            if rule.min_age is not None and (parcel.owner_age is None or parcel.owner_age < rule.min_age):
                reasons.append(f"the owner is under {rule.min_age}")
            if rule.income_limit is not None and (parcel.owner_annual_income is None
                                                  or parcel.owner_annual_income > rule.income_limit):
                reasons.append(f"income is above the {rule.income_limit} limit")
            if rule.requires_veteran and parcel.veteran_disability_rating_pct <= 0:
                reasons.append("there is no service-connected disability rating")
            if rule.requires_agricultural and not parcel.agricultural_use:
                reasons.append("the parcel is not in agricultural use")
            if rule.requires_institutional and not parcel.institutional_use:
                reasons.append("the parcel is not in institutional use")
            out.append(ExemptionCheck(code=code, name=rule.name, eligible=not reasons,
                                      reason="Eligibility rules met." if not reasons
                                      else "Ineligible because " + ", and ".join(reasons) + ".",
                                      amount=rule.amount if not reasons else Decimal("0.00")))
        return out

    def tax_view(self, parcel: Parcel, assessed: Decimal,
                 checks: list[ExemptionCheck]) -> tuple[TaxView, bool]:
        exemption_total = money(sum((c.amount for c in checks), Decimal("0")))
        before_cap = money(max(Decimal("0"), assessed - exemption_total))
        cap_pct = Decimal(str(self.jurisdiction.assessment_increase_cap_pct))
        capped = any(c.code == "HOMESTEAD" and c.eligible for c in checks)
        limit = money(parcel.prior_year_taxable_value * (Decimal("1") + cap_pct / HUNDRED)) \
            if capped and parcel.prior_year_taxable_value > 0 else before_cap
        taxable = money(min(before_cap, limit)) if capped else before_cap
        breached = capped and before_cap > limit
        tax = money(taxable / THOUSAND * self.jurisdiction.mill_rate_per_1000)
        return TaxView(assessed_value=money(assessed), exemption_total=exemption_total,
                       taxable_before_cap=before_cap, cap_limit=money(limit), taxable_value=taxable,
                       cap_applied=capped and taxable < before_cap,
                       mill_rate_per_1000=self.jurisdiction.mill_rate_per_1000, tax=tax), breached

    # ------------------------------------------------------------------ #
    def row(self, parcel: Parcel) -> ParcelRow:
        with self.lock:
            cached = self._rows.get(parcel.parcel_id)
            if cached is None:
                cached = self._build_row(parcel)
                self._rows[parcel.parcel_id] = cached
            return cached

    def _build_row(self, parcel: Parcel) -> ParcelRow:
        info = self.classes[parcel.property_class]
        nbhd = self.neighbourhoods[parcel.neighbourhood]
        assessed = self.assessed_value(parcel)
        view = self.ratio_view(parcel)
        checks = self.exemption_checks(parcel)
        tax, breached = self.tax_view(parcel, assessed, checks)
        stratum = self.stratum_for(parcel)
        flags: list[str] = []
        notes: list[str] = []

        def flag(code: str, note: str) -> None:
            if code not in flags:
                flags.append(code)
                notes.append(f"{code}: {note}")

        if view.observable and view.assessment_ratio is not None:
            if view.assessment_ratio > view.ratio_band_high:
                flag("RATIO_HIGH", f"the ratio is {view.assessment_ratio} against a band topping out "
                                   f"at {view.ratio_band_high}")
            elif view.assessment_ratio < view.ratio_band_low:
                flag("RATIO_LOW", f"the ratio is {view.assessment_ratio} against a band starting at "
                                  f"{view.ratio_band_low}")
        elif parcel.sale is not None:
            flag("SALE_EXCLUDED_FROM_STUDY", view.reason or "the transfer is not arm's length")
        else:
            flag("NO_VALID_SALE", "there is no transfer in the study period")

        # The recorded class has to agree with the rest of the parcel's own record.
        if info.kind == "LAND" and (parcel.living_area_sf > 0 or parcel.cost is not None):
            flag("CLASS_MISMATCH", f"the class {parcel.property_class} is vacant land but the parcel "
                                   f"carries {parcel.living_area_sf} sf of building")
        if info.kind == "INCOME" and parcel.income is None:
            flag("CLASS_MISMATCH", f"the class {parcel.property_class} is income-producing but the "
                                   "parcel has no income record")
        if info.kind == "RESIDENTIAL" and parcel.income is not None:
            flag("CLASS_MISMATCH", f"the class {parcel.property_class} is residential but the parcel "
                                   "carries an income record")
        if info.kind != "LAND" and parcel.cost is None:
            flag("CLASS_MISMATCH", f"the class {parcel.property_class} has a building but the parcel "
                                   "has no cost record")

        for check in checks:
            if not check.eligible:
                flag("EXEMPTION_INELIGIBLE", f"{check.code} -- {check.reason}")

        expected_area = parcel.prior_year_living_area_sf + parcel.permitted_addition_sf
        if parcel.living_area_sf != expected_area:
            tolerance = self.jurisdiction.living_area_change_tolerance
            drift = abs(parcel.living_area_sf - expected_area) / max(1, expected_area)
            if drift > tolerance:
                flag("LIVING_AREA_IMPLAUSIBLE",
                     f"the record shows {parcel.living_area_sf} sf against last year's "
                     f"{parcel.prior_year_living_area_sf} sf plus {parcel.permitted_addition_sf} sf "
                     f"of permitted addition, a change of {drift * 100:.1f} per cent")
        if breached:
            flag("ASSESSMENT_CAP_BREACHED",
                 f"the taxable value would be {tax.taxable_before_cap} against a cap limit of "
                 f"{tax.cap_limit}")

        if stratum.sample_adequate:
            if stratum.level_verdict == "OUT_OF_RANGE":
                flag("STRATUM_LEVEL_OUT_OF_RANGE", f"stratum {stratum.stratum_key} is assessed at "
                                                   f"{stratum.median_ratio}")
            if stratum.cod_verdict == "OUT_OF_RANGE":
                flag("STRATUM_HIGH_DISPERSION", f"stratum {stratum.stratum_key} has a coefficient of "
                                                f"dispersion of {stratum.cod}")
            if stratum.vertical_equity == "REGRESSIVE":
                flag("STRATUM_REGRESSIVE", f"stratum {stratum.stratum_key} has a differential of "
                                           f"{stratum.prd} and a bias of {stratum.prb}")
            elif stratum.vertical_equity == "PROGRESSIVE":
                flag("STRATUM_PROGRESSIVE", f"stratum {stratum.stratum_key} has a differential of "
                                            f"{stratum.prd} and a bias of {stratum.prb}")
            if stratum.sale_chasing == "SUSPECTED":
                flag("STRATUM_SALE_CHASING", f"stratum {stratum.stratum_key} shows the sold-versus-"
                                             "unsold signature of sales chasing")
        decided = self.decisions.get(parcel.parcel_id)
        return ParcelRow(
            parcel_id=parcel.parcel_id, situs_address=parcel.situs_address,
            neighbourhood=parcel.neighbourhood, neighbourhood_name=nbhd.name,
            property_class=parcel.property_class, property_class_kind=info.kind,
            owner_name=parcel.owner_name, year_built=parcel.year_built,
            living_area_sf=parcel.living_area_sf, lot_area_sf=parcel.lot_area_sf,
            quality_grade=parcel.quality_grade, condition_grade=parcel.condition_grade,
            land_assessed_value=parcel.land_assessed_value,
            improvement_assessed_value=parcel.improvement_assessed_value,
            total_assessed_value=money(assessed),
            mass_appraisal_model_value=parcel.mass_appraisal_model_value,
            model_ratio=round(float(assessed / parcel.mass_appraisal_model_value), 6),
            ratio=view, exemptions=checks, tax=tax,
            stratum=StratumRef(stratum_key=stratum.stratum_key, level=stratum.level,
                               sample_size=stratum.sample_size, median_ratio=stratum.median_ratio,
                               cod=stratum.cod, prd=stratum.prd, prb=stratum.prb,
                               compliant=stratum.compliant if stratum.sample_adequate else None),
            appeal_filed=parcel.appeal_filed, appeal_decided=decided is not None,
            appeal_outcome=None if decided is None else decided["decision"],
            stipulated_value=None if decided is None or decided.get("stipulated_value") is None
            else Decimal(decided["stipulated_value"]),
            flags=flags, flag_notes=notes)


# =========================================================================== #
# Valuation                                                                   #
# =========================================================================== #
QUALITY_ORDER = ["LOW", "FAIR", "AVERAGE", "GOOD", "VERY_GOOD", "EXCELLENT"]
CONDITION_ORDER = ["POOR", "FAIR", "AVERAGE", "GOOD", "VERY_GOOD", "EXCELLENT"]


def grade_step(order: list[str], subject: str, comparable: str) -> int:
    return order.index(subject) - order.index(comparable)


def adjust_comparable(engine: Engine, subject: Parcel, comp: Parcel,
                      subject_area: int) -> ComparableResult:
    """Adjust the comparable's sale to what it would have sold for as the subject."""
    limits = engine.limits
    sale = comp.sale
    if sale is None:
        return ComparableResult(parcel_id=comp.parcel_id, situs_address=comp.situs_address,
                                neighbourhood=comp.neighbourhood, sale_date=None, sale_price=None,
                                validity_code=None, months_before_assessment=None,
                                time_adjusted_price=None, adjustments=[],
                                net_adjustment=Decimal("0.00"), gross_adjustment=Decimal("0.00"),
                                net_adjustment_pct=None, gross_adjustment_pct=None,
                                adjusted_value=None, weight=None, accepted=False,
                                rejection_reason="The comparable has no sale in the study period.")
    code = engine.validity[sale.validity_code]
    index, adjusted_price = engine.time_adjust(comp)
    lines: list[AdjustmentLine] = []
    reason: str | None = None
    if not code.arms_length:
        reason = f"The transfer is {sale.validity_code}: {code.description}."
    elif sale.months_before_assessment > limits.max_sale_age_months:
        reason = (f"The sale is {sale.months_before_assessment} months old, beyond the "
                  f"{limits.max_sale_age_months} month limit.")
    elif comp.property_class != subject.property_class:
        reason = (f"The comparable is class {comp.property_class} and the subject is "
                  f"{subject.property_class}.")
    if reason is not None:
        return ComparableResult(parcel_id=comp.parcel_id, situs_address=comp.situs_address,
                                neighbourhood=comp.neighbourhood, sale_date=sale.sale_date,
                                sale_price=sale.sale_price, validity_code=sale.validity_code,
                                months_before_assessment=sale.months_before_assessment,
                                time_adjusted_price=adjusted_price, adjustments=[],
                                net_adjustment=Decimal("0.00"), gross_adjustment=Decimal("0.00"),
                                net_adjustment_pct=None, gross_adjustment_pct=None,
                                adjusted_value=None, weight=None, accepted=False,
                                rejection_reason=reason)

    time_amount = money(adjusted_price - sale.sale_price)
    lines.append(AdjustmentLine(attribute="TIME", subject=engine.as_of.isoformat(),
                                comparable=sale.sale_date.isoformat(), amount=time_amount,
                                basis=f"market trend index {index} over "
                                      f"{sale.months_before_assessment} months"))
    area_delta = subject_area - comp.living_area_sf
    lines.append(AdjustmentLine(attribute="LIVING_AREA", subject=f"{subject_area} sf",
                                comparable=f"{comp.living_area_sf} sf",
                                amount=money(Decimal(area_delta) * limits.living_area_rate_per_sf),
                                basis=f"{limits.living_area_rate_per_sf} per square foot"))
    lot_delta = subject.lot_area_sf - comp.lot_area_sf
    lines.append(AdjustmentLine(attribute="LOT_AREA", subject=f"{subject.lot_area_sf} sf",
                                comparable=f"{comp.lot_area_sf} sf",
                                amount=money(Decimal(lot_delta) * limits.lot_area_rate_per_sf),
                                basis=f"{limits.lot_area_rate_per_sf} per square foot"))
    subject_age = 0 if subject.year_built is None else engine.as_of.year - subject.year_built
    comp_age = 0 if comp.year_built is None else engine.as_of.year - comp.year_built
    age_delta = comp_age - subject_age
    lines.append(AdjustmentLine(attribute="AGE", subject=f"{subject_age} years",
                                comparable=f"{comp_age} years",
                                amount=money(adjusted_price * Decimal(str(age_delta))
                                             * Decimal(str(limits.age_rate_per_year_pct)) / HUNDRED),
                                basis=f"{limits.age_rate_per_year_pct} per cent of value per year"))
    quality_delta = grade_step(QUALITY_ORDER, subject.quality_grade, comp.quality_grade)
    lines.append(AdjustmentLine(attribute="QUALITY", subject=subject.quality_grade,
                                comparable=comp.quality_grade,
                                amount=money(adjusted_price * Decimal(str(quality_delta))
                                             * Decimal(str(limits.quality_rate_per_step_pct))
                                             / HUNDRED),
                                basis=f"{limits.quality_rate_per_step_pct} per cent per grade"))
    condition_delta = grade_step(CONDITION_ORDER, subject.condition_grade, comp.condition_grade)
    lines.append(AdjustmentLine(attribute="CONDITION", subject=subject.condition_grade,
                                comparable=comp.condition_grade,
                                amount=money(adjusted_price * Decimal(str(condition_delta))
                                             * Decimal(str(limits.condition_rate_per_step_pct))
                                             / HUNDRED),
                                basis=f"{limits.condition_rate_per_step_pct} per cent per grade"))
    bath_delta = Decimal(str(subject.bathrooms - comp.bathrooms))
    lines.append(AdjustmentLine(attribute="BATHROOMS", subject=f"{subject.bathrooms}",
                                comparable=f"{comp.bathrooms}",
                                amount=money(bath_delta * limits.bathroom_rate),
                                basis=f"{limits.bathroom_rate} per bathroom"))
    garage_delta = subject.garage_stalls - comp.garage_stalls
    lines.append(AdjustmentLine(attribute="GARAGE", subject=f"{subject.garage_stalls}",
                                comparable=f"{comp.garage_stalls}",
                                amount=money(Decimal(garage_delta) * limits.garage_stall_rate),
                                basis=f"{limits.garage_stall_rate} per stall"))
    location_delta = engine.neighbourhoods[subject.neighbourhood].location_factor \
        / engine.neighbourhoods[comp.neighbourhood].location_factor - 1.0
    lines.append(AdjustmentLine(attribute="LOCATION", subject=subject.neighbourhood,
                                comparable=comp.neighbourhood,
                                amount=money(adjusted_price * Decimal(str(round(location_delta, 6)))),
                                basis="ratio of the market areas' location factors"))

    # The time adjustment is already in the adjusted price; the rest are applied to it.
    applied = [line for line in lines if line.attribute != "TIME"]
    net = money(sum((line.amount for line in applied), Decimal("0")))
    gross = money(sum((abs(line.amount) for line in applied), Decimal("0")))
    net_pct = round(float(net / adjusted_price * HUNDRED), 4) if adjusted_price > 0 else None
    gross_pct = round(float(gross / adjusted_price * HUNDRED), 4) if adjusted_price > 0 else None
    value = money(adjusted_price + net)
    if value <= 0:
        return ComparableResult(parcel_id=comp.parcel_id, situs_address=comp.situs_address,
                                neighbourhood=comp.neighbourhood, sale_date=sale.sale_date,
                                sale_price=sale.sale_price, validity_code=sale.validity_code,
                                months_before_assessment=sale.months_before_assessment,
                                time_adjusted_price=adjusted_price, adjustments=lines,
                                net_adjustment=net, gross_adjustment=gross,
                                net_adjustment_pct=net_pct, gross_adjustment_pct=gross_pct,
                                adjusted_value=None, weight=None, accepted=False,
                                rejection_reason="The adjustments take the indicated value to zero.")
    accepted = True
    if net_pct is not None and abs(net_pct) > limits.net_adjustment_limit_pct:
        accepted = False
        reason = (f"The net adjustment is {abs(net_pct):.1f} per cent, beyond the "
                  f"{limits.net_adjustment_limit_pct} per cent limit.")
    elif gross_pct is not None and gross_pct > limits.gross_adjustment_limit_pct:
        accepted = False
        reason = (f"The gross adjustment is {gross_pct:.1f} per cent, beyond the "
                  f"{limits.gross_adjustment_limit_pct} per cent limit.")
    return ComparableResult(parcel_id=comp.parcel_id, situs_address=comp.situs_address,
                            neighbourhood=comp.neighbourhood, sale_date=sale.sale_date,
                            sale_price=sale.sale_price, validity_code=sale.validity_code,
                            months_before_assessment=sale.months_before_assessment,
                            time_adjusted_price=adjusted_price, adjustments=lines,
                            net_adjustment=net, gross_adjustment=gross, net_adjustment_pct=net_pct,
                            gross_adjustment_pct=gross_pct, adjusted_value=value, weight=None,
                            accepted=accepted, rejection_reason=None if accepted else reason)


def cost_approach(engine: Engine, parcel: Parcel, area: int) -> ApproachResult:
    cost = parcel.cost
    if cost is None:
        return ApproachResult(approach="COST", applicable=False, indicated_value=None, weight=0.0,
                              workings={"reason": "The parcel carries no building to cost."})
    physical = min(1.0, cost.effective_age_years / cost.economic_life_years)
    functional = cost.functional_obsolescence_pct / 100.0
    external = cost.external_obsolescence_pct / 100.0
    remaining = max(0.0, (1.0 - physical) * (1.0 - functional) * (1.0 - external))
    rcn = money(Decimal(area) * cost.replacement_cost_new_per_sf)
    depreciated = money(rcn * Decimal(str(round(remaining, 6))))
    land = money(Decimal(parcel.lot_area_sf)
                 * engine.neighbourhoods[parcel.neighbourhood].land_rate_per_sf
                 * Decimal(str(engine.neighbourhoods[parcel.neighbourhood].location_factor)))
    value = money(depreciated + land)
    return ApproachResult(approach="COST", applicable=value > 0, indicated_value=value, weight=0.0,
                          workings={"replacement_cost_new": str(rcn),
                                    "physical_depreciation_pct": round(physical * 100, 4),
                                    "functional_obsolescence_pct": cost.functional_obsolescence_pct,
                                    "external_obsolescence_pct": cost.external_obsolescence_pct,
                                    "remaining_value_factor": round(remaining, 6),
                                    "depreciated_improvement": str(depreciated),
                                    "land_value": str(land),
                                    "formula": "RCN x (1 - physical) x (1 - functional) "
                                               "x (1 - external) + land"})


def income_approach(parcel: Parcel, override: IncomeInputs | None) -> ApproachResult:
    income = override or parcel.income
    if income is None:
        return ApproachResult(approach="INCOME", applicable=False, indicated_value=None, weight=0.0,
                              workings={"reason": "The parcel is not income-producing."})
    pgi = money(Decimal(income.rentable_area_sf) * income.market_rent_per_sf_year)
    vacancy = money(pgi * Decimal(str(income.vacancy_and_collection_loss_pct)) / HUNDRED)
    egi = money(pgi - vacancy)
    expenses = money(egi * Decimal(str(income.operating_expense_ratio_pct)) / HUNDRED)
    noi = money(egi - expenses)
    rate = Decimal(str(income.capitalisation_rate_pct)) / HUNDRED
    value = money(noi / rate) if rate > 0 else None
    return ApproachResult(approach="INCOME", applicable=value is not None and value > 0,
                          indicated_value=value, weight=0.0,
                          workings={"potential_gross_income": str(pgi),
                                    "vacancy_and_collection_loss": str(vacancy),
                                    "effective_gross_income": str(egi),
                                    "operating_expenses": str(expenses),
                                    "net_operating_income": str(noi),
                                    "capitalisation_rate_pct": income.capitalisation_rate_pct,
                                    "formula": "value = net operating income / capitalisation rate"})


def reconcile(kind: str, sales: ApproachResult, cost: ApproachResult,
              income: ApproachResult) -> tuple[Decimal, list[ApproachResult]]:
    """Weight the approaches by what the class is actually bought and sold on."""
    if kind == "INCOME":
        weights = {"SALES_COMPARISON": 0.30, "INCOME": 0.60, "COST": 0.10}
    elif kind == "LAND":
        weights = {"SALES_COMPARISON": 1.00, "INCOME": 0.0, "COST": 0.0}
    else:
        weights = {"SALES_COMPARISON": 0.80, "INCOME": 0.0, "COST": 0.20}
    results = [sales, cost, income]
    usable = [r for r in results if r.applicable and r.indicated_value is not None
              and weights[r.approach] > 0]
    total = sum(weights[r.approach] for r in usable)
    if total <= 0:
        for result in results:
            result.weight = 0.0
        return Decimal("0.00"), results
    value = Decimal("0")
    for result in results:
        result.weight = round(weights[result.approach] / total, 6) if result in usable else 0.0
        if result in usable:
            value += result.indicated_value * Decimal(str(result.weight))
    return money(value), results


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
    logger.info("Loaded %d parcels in %d strata", len(state.engine.parcels), len(state.engine.strata))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "parcels": len(engine.parcels),
            "neighbourhoods": len(engine.neighbourhoods), "property_classes": len(engine.classes),
            "strata": len(engine.strata), "assessment_date": engine.as_of.isoformat(),
            "tax_year": engine.jurisdiction.tax_year,
            "appeals_decided": len(engine.decisions),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/parcels/equity", response_model=EquityPage, tags=["equity"])
def parcels_equity(
    _: Annotated[str, Depends(require_api_key)],
    neighbourhood: Annotated[list[str] | None, Query(max_length=12)] = None,
    property_class: Annotated[list[str] | None, Query(max_length=12)] = None,
    flag: Annotated[list[str] | None, Query(max_length=16)] = None,
    validity_code: Annotated[list[str] | None, Query(max_length=12)] = None,
    sale_status: Annotated[Literal["VALID_SALE", "EXCLUDED_SALE", "NO_SALE"] | None, Query()] = None,
    stratum_verdict: Annotated[Literal["COMPLIANT", "NON_COMPLIANT", "INSUFFICIENT_SAMPLE"] | None,
                               Query()] = None,
    appeal_filed: Annotated[bool | None, Query()] = None,
    appeal_decided: Annotated[bool | None, Query()] = None,
    year_built_from: Annotated[int | None, Query(ge=1600, le=2200)] = None,
    year_built_to: Annotated[int | None, Query(ge=1600, le=2200)] = None,
    min_assessed_value: Annotated[float | None, Query(ge=0)] = None,
    max_assessed_value: Annotated[float | None, Query(ge=0)] = None,
    min_ratio: Annotated[float | None, Query(ge=0, le=10)] = None,
    max_ratio: Annotated[float | None, Query(ge=0, le=10)] = None,
    sort_by: Annotated[Literal["ratio", "assessed_value", "tax", "flags", "model_ratio",
                               "parcel_id"], Query()] = "ratio",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> EquityPage:
    engine = state.engine
    if neighbourhood:
        unknown = sorted(set(neighbourhood) - set(engine.neighbourhoods))
        if unknown:
            raise api_error(404, "NEIGHBOURHOOD_NOT_FOUND", "Unknown market area.",
                            {"unknown": unknown, "known": sorted(engine.neighbourhoods)})
    if property_class:
        unknown_class = sorted(set(property_class) - set(engine.classes))
        if unknown_class:
            raise api_error(404, "PROPERTY_CLASS_NOT_FOUND", "Unknown property class.",
                            {"unknown": unknown_class, "known": sorted(engine.classes)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    if validity_code:
        unknown_code = sorted(set(validity_code) - set(engine.validity))
        if unknown_code:
            raise api_error(404, "VALIDITY_CODE_NOT_FOUND", "Unknown sale validity code.",
                            {"unknown": unknown_code, "known": sorted(engine.validity)})
    if year_built_from and year_built_to and year_built_from > year_built_to:
        raise api_error(422, "INVALID_YEAR_RANGE", "year_built_from must not exceed year_built_to.")
    if min_assessed_value is not None and max_assessed_value is not None \
            and min_assessed_value > max_assessed_value:
        raise api_error(422, "INVALID_VALUE_RANGE", "min_assessed_value must not exceed the maximum.")
    if min_ratio is not None and max_ratio is not None and min_ratio > max_ratio:
        raise api_error(422, "INVALID_RATIO_RANGE", "min_ratio must not exceed max_ratio.")

    rows = [engine.row(p) for p in engine.parcels.values()]
    all_rows = list(rows)
    if neighbourhood:
        rows = [r for r in rows if r.neighbourhood in set(neighbourhood)]
    if property_class:
        rows = [r for r in rows if r.property_class in set(property_class)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if validity_code:
        rows = [r for r in rows if r.ratio.validity_code in set(validity_code)]
    if sale_status == "VALID_SALE":
        rows = [r for r in rows if r.ratio.observable]
    elif sale_status == "EXCLUDED_SALE":
        rows = [r for r in rows if r.ratio.validity_code is not None and not r.ratio.observable]
    elif sale_status == "NO_SALE":
        rows = [r for r in rows if r.ratio.validity_code is None]
    if stratum_verdict == "COMPLIANT":
        rows = [r for r in rows if r.stratum.compliant is True]
    elif stratum_verdict == "NON_COMPLIANT":
        rows = [r for r in rows if r.stratum.compliant is False]
    elif stratum_verdict == "INSUFFICIENT_SAMPLE":
        rows = [r for r in rows if r.stratum.compliant is None]
    if appeal_filed is not None:
        rows = [r for r in rows if r.appeal_filed is appeal_filed]
    if appeal_decided is not None:
        rows = [r for r in rows if r.appeal_decided is appeal_decided]
    if year_built_from is not None:
        rows = [r for r in rows if r.year_built is not None and r.year_built >= year_built_from]
    if year_built_to is not None:
        rows = [r for r in rows if r.year_built is not None and r.year_built <= year_built_to]
    if min_assessed_value is not None:
        rows = [r for r in rows if float(r.total_assessed_value) >= min_assessed_value]
    if max_assessed_value is not None:
        rows = [r for r in rows if float(r.total_assessed_value) <= max_assessed_value]
    if min_ratio is not None:
        rows = [r for r in rows if r.ratio.assessment_ratio is not None
                and r.ratio.assessment_ratio >= min_ratio]
    if max_ratio is not None:
        rows = [r for r in rows if r.ratio.assessment_ratio is not None
                and r.ratio.assessment_ratio <= max_ratio]

    keys = {
        "ratio": lambda r: (r.ratio.assessment_ratio if r.ratio.assessment_ratio is not None else -1.0,),
        "assessed_value": lambda r: (float(r.total_assessed_value),),
        "tax": lambda r: (float(r.tax.tax),),
        "flags": lambda r: (len(r.flags),),
        "model_ratio": lambda r: (r.model_ratio,),
        "parcel_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.parcel_id)
    if sort_by != "parcel_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return EquityPage(assessment_date=engine.as_of, tax_year=engine.jurisdiction.tax_year,
                      standard=engine.jurisdiction.standard,
                      target_level_of_assessment=engine.jurisdiction.target_level_of_assessment,
                      data=window, pagination=meta, summary=build_summary(engine, rows, all_rows))


def build_summary(engine: Engine, rows: list[ParcelRow], all_rows: list[ParcelRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    class_counts: dict[str, int] = defaultdict(int)
    roll = Decimal("0")
    taxable = Decimal("0")
    levy = Decimal("0")
    ratios: list[float] = []
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        class_counts[row.property_class] += 1
        roll += row.total_assessed_value
        taxable += row.tax.taxable_value
        levy += row.tax.tax
        if row.ratio.assessment_ratio is not None:
            ratios.append(row.ratio.assessment_ratio)
    overall_pairs = [(r.ratio.assessment_ratio, float(r.ratio.time_adjusted_price))
                     for r in rows if r.ratio.assessment_ratio is not None
                     and r.ratio.time_adjusted_price is not None]
    prb, t_statistic = price_related_bias(overall_pairs)
    by_level: dict[str, list[StratumStats]] = defaultdict(list)
    for stratum in engine.strata.values():
        by_level[stratum.level].append(stratum)
    non_compliant = [s for s in engine.strata.values() if s.sample_adequate and not s.compliant]
    return {
        "parcels": len(rows),
        "parcels_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "parcels_flagged": sum(1 for r in rows if r.flags),
        "parcels_clean": sum(1 for r in rows if not r.flags),
        "by_property_class": dict(sorted(class_counts.items())),
        "roll_assessed_value": str(money(roll)),
        "roll_taxable_value": str(money(taxable)),
        "levy": str(money(levy)),
        "ratio_study": {
            "observations": len(ratios),
            "median_ratio": round(median(ratios), 6) if ratios else None,
            "cod": coefficient_of_dispersion(ratios),
            "prd": price_related_differential(overall_pairs),
            "prb": prb,
            "prb_t_statistic": t_statistic,
            "acceptance": {"median": engine.jurisdiction.iaao_median_range,
                           "prd": engine.jurisdiction.iaao_prd_range,
                           "prb": engine.jurisdiction.iaao_prb_range},
        },
        "strata": {level: [s.model_dump(mode="json") for s in sorted(items,
                                                                     key=lambda s: s.stratum_key)]
                   for level, items in sorted(by_level.items())},
        "non_compliant_strata": sorted(s.stratum_key for s in non_compliant),
        "strata_counts": {"total": len(engine.strata),
                          "adequate_sample": sum(1 for s in engine.strata.values()
                                                 if s.sample_adequate),
                          "compliant": sum(1 for s in engine.strata.values()
                                           if s.sample_adequate and s.compliant),
                          "regressive": sum(1 for s in engine.strata.values()
                                            if s.vertical_equity == "REGRESSIVE"),
                          "progressive": sum(1 for s in engine.strata.values()
                                             if s.vertical_equity == "PROGRESSIVE"),
                          "sale_chasing_suspected": sum(1 for s in engine.strata.values()
                                                        if s.sale_chasing == "SUSPECTED")},
        "appeals_decided": len(engine.decisions),
        "flag_catalogue": dict(sorted(FLAGS.items())),
    }


@app.post("/api/v1/appeals/evaluate", response_model=AppealResponse, tags=["appeals"])
def appeals_evaluate(req: AppealRequest,
                     actor: Annotated[str, Depends(require_api_key)]) -> AppealResponse:
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.", {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    subject = engine.parcels.get(req.parcel_id)
    if subject is None:
        raise api_error(404, "PARCEL_NOT_FOUND", "Unknown parcel_id.", {"parcel_id": req.parcel_id})
    unknown = sorted({c.parcel_id for c in req.comparables} - set(engine.parcels))
    if unknown:
        raise api_error(404, "COMPARABLE_NOT_FOUND", "Unknown comparable parcel.",
                        {"unknown": unknown})
    if len(req.comparables) > settings.max_comparables:
        raise api_error(413, "TOO_MANY_COMPARABLES",
                        f"At most {settings.max_comparables} comparables per appeal.",
                        {"submitted": len(req.comparables)})

    with engine.lock:
        if req.mode == "DECIDE" and req.parcel_id in engine.decisions:
            previous = engine.decisions[req.parcel_id]
            raise api_error(409, "APPEAL_ALREADY_DECIDED",
                            "An appeal has already been decided for this parcel and tax year.",
                            {"parcel_id": req.parcel_id, "decision": previous["decision"],
                             "decided_at": previous["decided_at"]})
        warnings: list[str] = []
        area = req.corrected_living_area_sf if req.corrected_living_area_sf is not None \
            else subject.living_area_sf
        if req.corrected_living_area_sf is not None:
            warnings.append(f"The subject was valued on a corrected living area of {area} sf "
                            f"against the {subject.living_area_sf} sf on the roll.")
        results = [adjust_comparable(engine, subject, engine.parcels[c.parcel_id], area)
                   for c in req.comparables]
        accepted = [r for r in results if r.accepted and r.adjusted_value is not None]
        if len(accepted) < engine.limits.min_comparables:
            raise api_error(422, "INSUFFICIENT_COMPARABLES",
                            f"{len(accepted)} comparables survive the adjustment limits; "
                            f"{engine.limits.min_comparables} are required.",
                            {"accepted": [r.parcel_id for r in accepted],
                             "rejected": [{"parcel_id": r.parcel_id, "reason": r.rejection_reason}
                                          for r in results if not r.accepted]})
        # The least-adjusted comparable is the most persuasive, so weight by the inverse
        # of the gross adjustment.
        weights = [1.0 / (float(r.gross_adjustment) + 1.0) for r in accepted]
        total_weight = sum(weights)
        sales_value = Decimal("0")
        for result, weight in zip(accepted, weights):
            share = weight / total_weight
            result.weight = round(share, 6)
            sales_value += result.adjusted_value * Decimal(str(round(share, 9)))
        sales_result = ApproachResult(
            approach="SALES_COMPARISON", applicable=True, indicated_value=money(sales_value),
            weight=0.0,
            workings={"accepted": len(accepted), "rejected": len(results) - len(accepted),
                      "net_adjustment_limit_pct": engine.limits.net_adjustment_limit_pct,
                      "gross_adjustment_limit_pct": engine.limits.gross_adjustment_limit_pct,
                      "weighting": "inverse of the gross adjustment, normalised"})
        cost_result = cost_approach(engine, subject, area)
        income_result = income_approach(subject, req.income_override)
        kind = engine.classes[subject.property_class].kind
        reconciled, approaches = reconcile(kind, sales_result, cost_result, income_result)

        stratum = engine.stratum_for(subject)
        level = stratum.median_ratio if stratum.median_ratio is not None \
            else engine.jurisdiction.target_level_of_assessment
        if stratum.median_ratio is None:
            warnings.append("The stratum has too small a sample for a median level, so the target "
                            "level of assessment was applied instead.")
        # A taxpayer is entitled to the stratum's median level, not to a perfect value.
        equalised = money(reconciled * Decimal(str(level)))
        current = engine.assessed_value(subject)
        change = money(equalised - current)
        change_pct = round(float(change / current * HUNDRED), 4) if current > 0 else 0.0
        tolerance = engine.jurisdiction.appeal_tolerance_pct
        warranted = abs(change_pct) >= tolerance
        burden = warranted and len(accepted) >= engine.limits.min_comparables
        if req.requested_value is not None and req.requested_value < equalised:
            warnings.append(f"The appellant asked for {req.requested_value}; the evidence supports "
                            f"{equalised}.")
        if change_pct > 0:
            action = "INCREASE" if warranted else "SUSTAIN"
        elif warranted:
            action = "REDUCE"
        else:
            action = "SUSTAIN"
        if stratum.vertical_equity == "REGRESSIVE" and float(current) > float(reconciled):
            warnings.append(f"Stratum {stratum.stratum_key} is regressive; an equity claim may "
                            "succeed independently of value.")

        decision = req.decision
        stipulated: Decimal | None = None
        if decision in ("REDUCE", "STIPULATE"):
            stipulated = money(req.requested_value) if decision == "STIPULATE" \
                and req.requested_value is not None else equalised
        elif decision == "INCREASE":
            stipulated = equalised
        if decision in ("REDUCE", "INCREASE") and not warranted:
            raise api_error(422, "CHANGE_NOT_SUPPORTED",
                            "The indicated change is inside the appeal tolerance, so the record "
                            "does not support a change.",
                            {"indicated_change_pct": change_pct, "tolerance_pct": tolerance})
        if decision == "REDUCE" and change >= 0:
            raise api_error(422, "REDUCTION_NOT_SUPPORTED",
                            "The evidence indicates a value at or above the current assessment.",
                            {"current_assessed_value": str(current), "equalised": str(equalised)})
        if decision == "INCREASE" and change <= 0:
            raise api_error(422, "INCREASE_NOT_SUPPORTED",
                            "The evidence indicates a value at or below the current assessment.",
                            {"current_assessed_value": str(current), "equalised": str(equalised)})

        checks = engine.exemption_checks(subject)
        tax_before, _ = engine.tax_view(subject, current, checks)
        tax_after, _ = engine.tax_view(subject, stipulated if stipulated is not None else current,
                                       checks)
        committed = req.mode == "DECIDE"
        response = AppealResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
            parcel_id=req.parcel_id, appellant=req.appellant, basis=req.basis,
            evaluated_at=utcnow(), assessment_date=engine.as_of, current_assessed_value=current,
            comparables=results, comparables_accepted=len(accepted), approaches=approaches,
            reconciled_value=reconciled,
            stratum=StratumRef(stratum_key=stratum.stratum_key, level=stratum.level,
                               sample_size=stratum.sample_size, median_ratio=stratum.median_ratio,
                               cod=stratum.cod, prd=stratum.prd, prb=stratum.prb,
                               compliant=stratum.compliant if stratum.sample_adequate else None),
            equalised_assessment=equalised, indicated_change=change, indicated_change_pct=change_pct,
            appeal_tolerance_pct=tolerance, change_warranted=warranted, burden_of_proof_met=burden,
            recommended_action=action, decision=decision, stipulated_value=stipulated,
            tax_before=tax_before, tax_after=tax_after,
            tax_change=money(tax_after.tax - tax_before.tax), warnings=warnings)
        if committed:
            engine.decisions[req.parcel_id] = {
                "parcel_id": req.parcel_id, "decision": decision, "appellant": req.appellant,
                "stipulated_value": None if stipulated is None else str(stipulated),
                "decided_at": utcnow().isoformat(), "request_id": key, "actor": actor,
                "comparables": [r.parcel_id for r in accepted]}
            engine.version += 1
            engine._rebuild()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("appeal %s parcel=%s mode=%s decision=%s comps=%d change=%s actor=%s",
                key, req.parcel_id, req.mode, decision, len(accepted), change, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
