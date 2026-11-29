"""
app.py -- Corporate GHG Accounting & Target Tracking
====================================================

FastAPI + Pydantic v2 greenhouse-gas inventory and science-based-target engine
for a multinational with sites in eight countries.

* **Standards.** The inventory follows the *GHG Protocol Corporate Accounting
  and Reporting Standard* (revised edition) for the organisational boundary
  (equity share, financial control or operational control) and the base-year
  recalculation policy of its chapter 5; the *GHG Protocol Scope 2 Guidance*
  (2015) for dual location-based and market-based reporting and the quality
  criteria and market-boundary rules for contractual instruments; and the
  *Corporate Value Chain (Scope 3) Accounting and Reporting Standard* for the
  fifteen Scope 3 categories, the minimum-boundary rules and the relevance
  justification of excluded categories. Targets follow the Science Based
  Targets initiative near-term criteria and Corporate Net-Zero Standard.

* **Arithmetic.** Every line is ``activity x unit conversion x emission
  factor x global warming potential``, summed over gases and carried to the
  gram (six decimal places of a tonne) in :class:`decimal.Decimal`. Global
  warming potentials are the IPCC **Sixth Assessment Report** 100-year values
  (the AR5 set is kept so that the AR5-compiled base year can be restated and
  the methodology change quantified). Biogenic CO2 is reported outside the
  scopes.

* **Scope 2 dual reporting.** Location-based uses the grid-average factor of
  the site's grid region. Market-based applies the Scope 2 hierarchy in order:
  contractual instruments conveying energy attributes (bundled PPAs first,
  then unbundled certificates, then green tariffs), then a supplier-specific
  rate, then the market residual mix, then the grid average when no residual
  mix is published. Each instrument is checked for vintage (same reporting
  year), market boundary (same country as the consuming site) and volume; a
  megawatt-hour is never claimed twice because allocation runs once across
  the whole inventory in activity-id order.

* **Data issues.** Eleven rules run over every line: missing activity data
  (gap-filled from the prior period), stale factors, unit-dimension
  mismatches, Scope 3 double counting against Scope 1, spend-based screening
  estimates, instrument vintage / market / volume failures, joint-venture
  boundary ambiguity, robust (median-absolute-deviation) intensity outliers
  and structural changes that trigger a base-year recalculation.

* **Targets.** The POST projects emissions year by year against the target's
  linear annual reduction pathway, builds a marginal abatement cost curve
  from the annualised capital charge (capital recovery factor) plus operating
  cost per tonne abated, reports the gap in the target year, the residual
  that would need permanent removals at net zero, whether the market-based
  Scope 2 claim still holds, and the base-year recalculation the plan would
  trigger against the 5 % significance threshold.

Every emission factor in the bundled dataset is illustrative and must be
replaced with the published factor set for the reporting year before any
figure leaves the building.

Endpoints
---------
GET  /api/v1/emissions/inventory   Line-level inventory with dual Scope 2, issues and a summary.
POST /api/v1/targets/evaluate      Evaluate a decarbonisation plan against the science-based pathway.
GET  /health                       Liveness and readiness.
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
DEV_API_KEY = "dev-ghg-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``GHG_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="GHG_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set GHG_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Corporate GHG Accounting & Target Tracking"
    dataset_path: Path = BASE_DIR / "emissions_activity.json"
    stale_factor_years: int = Field(default=3, ge=1, le=20)
    outlier_min_group: int = Field(default=8, ge=4, le=200)
    outlier_mad_z: float = Field(default=4.0, gt=1.0, le=20.0)
    data_quality_high_max: float = Field(default=2.0, gt=1.0, le=5.0)
    data_quality_medium_max: float = Field(default=3.0, gt=1.0, le=5.0)
    max_interventions: int = Field(default=200, ge=1, le=400)
    max_trajectory_years: int = Field(default=40, ge=1, le=80)


settings = Settings()
logger = configure_logging("ghg")

TONNE = Decimal("0.000001")          # one gram, expressed in tonnes
HUNDRED = Decimal("100")
THOUSAND = Decimal("1000")
ESTIMATION_METHODS = {"SPEND_BASED", "AVERAGE_DATA", "SCREENING_CHARGE_LEAK"}
ESTIMATED_BASES = {"ESTIMATED", "PROXY"}
# Scope 2 Guidance market-based hierarchy: attribute-conveying contracts first, then certificates,
# then supplier rates, then residual mix, then grid average.
INSTRUMENT_RANK = {"BUNDLED_PPA": 1, "UNBUNDLED_REC": 2, "UNBUNDLED_GO": 2, "UNBUNDLED_IREC": 2,
                   "GREEN_TARIFF": 3}


def tonnes(value: Decimal) -> Decimal:
    """Round half-up to the gram (six decimal places of a tonne of CO2e)."""
    return value.quantize(TONNE, rounding=ROUND_HALF_UP)


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Amount(StrictModel):
    amount: Decimal = Field(ge=0)
    currency: str | None = None
    unit: str | None = None


class StructuralChange(StrictModel):
    change_type: Literal["ACQUISITION", "DIVESTMENT", "OUTSOURCING", "INSOURCING"]
    effective_date: date
    counterparty: str | None = None


class Site(StrictModel):
    site_id: str = Field(pattern=r"^SITE-\d{2}$")
    name: str
    country: str = Field(min_length=2, max_length=2)
    grid_region: str
    site_type: Literal["MANUFACTURING", "ASSEMBLY", "DISTRIBUTION_CENTRE", "OFFICE"]
    equity_share_pct: int = Field(ge=0, le=100)
    operational_control: bool
    financial_control: bool
    joint_venture: bool
    annual_throughput_tonnes: int = Field(gt=0)
    floor_area_m2: int = Field(gt=0)
    structural_change: StructuralChange | None = None


class EmissionFactor(StrictModel):
    factor_id: str
    name: str
    dimension: Literal["ENERGY", "VOLUME", "MASS", "FREIGHT", "PASSENGER", "SPEND"]
    denominator_unit: str
    gas_factors: dict[str, Decimal]
    source: str
    publication_year: int = Field(ge=1990, le=2100)
    region: str | None = None
    uncertainty_pct: float = Field(ge=0, le=300)
    superseded_by: str | None = None
    note: str | None = None


class MarketInstrument(StrictModel):
    instrument_id: str
    instrument_type: Literal["BUNDLED_PPA", "UNBUNDLED_REC", "UNBUNDLED_GO", "UNBUNDLED_IREC", "GREEN_TARIFF"]
    market: str = Field(min_length=2, max_length=2)
    vintage_year: int = Field(ge=1990, le=2100)
    volume_mwh: int = Field(ge=0)
    factor_kg_co2e_per_kwh: Decimal = Field(ge=0)
    name: str
    registry: str


class SupplierFactor(StrictModel):
    factor_id: str
    market: str = Field(min_length=2, max_length=2)
    factor_kg_co2e_per_kwh: Decimal = Field(ge=0)
    name: str
    source: str
    publication_year: int = Field(ge=1990, le=2100)
    quality_criteria_met: bool


class Scope3Category(StrictModel):
    category_number: int = Field(ge=1, le=15)
    category: str
    relevant: bool
    exclusion_justification: str | None = None


class AbatementOption(StrictModel):
    option_id: str
    name: str
    scope: Literal[1, 2, 3]
    category: str
    typical_cost_per_tonne: Decimal
    typical_lifetime_years: int = Field(ge=1, le=60)


class Target(StrictModel):
    target_id: str
    name: str
    target_type: Literal["ABSOLUTE", "INTENSITY", "NET_ZERO"]
    scopes: list[Literal[1, 2, 3]] = Field(min_length=1, max_length=3)
    scope2_basis: Literal["MARKET_BASED", "LOCATION_BASED"] | None = None
    base_year: int = Field(ge=1990, le=2100)
    target_year: int = Field(ge=1990, le=2100)
    annual_linear_reduction_rate: Decimal = Field(ge=0, le=1)
    ambition: str
    base_year_tco2e: Decimal = Field(ge=0)
    validation: str
    intensity_metric: str | None = None
    base_year_denominator: Decimal | None = Field(default=None, gt=0)
    residual_limit_pct: Decimal | None = Field(default=None, ge=0, le=100)


class DataQuality(StrictModel):
    temporal: int = Field(ge=1, le=5)
    geographical: int = Field(ge=1, le=5)
    technology: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    reliability: int = Field(ge=1, le=5)


class Refrigerant(StrictModel):
    gas: str
    charge_kg: Decimal = Field(ge=0)
    leak_rate_pct: Decimal = Field(ge=0, le=100)
    derivation: str


class FreightDetail(StrictModel):
    mode: str
    carrier_is_own_fleet: bool


class TravelDetail(StrictModel):
    haul_band: Literal["DOMESTIC", "SHORT_HAUL", "LONG_HAUL"]
    cabin_class: Literal["ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST"]


class Scope2Detail(StrictModel):
    energy_carrier: Literal["ELECTRICITY", "STEAM", "HEATING", "COOLING"]
    grid_region: str
    residual_mix_factor_id: str | None = None
    supplier_specific_factor_id: str | None = None
    instrument_ids: list[str] = Field(default_factory=list, max_length=12)


class FeraDetail(StrictModel):
    linked_fuel: str
    linked_scope1_category: str
    includes_combustion_emissions: bool


class Activity(StrictModel):
    activity_id: str = Field(pattern=r"^ACT-\d{5}$")
    reporting_year: int = Field(ge=1990, le=2100)
    period: str
    site_id: str
    scope: Literal[1, 2, 3]
    category: str
    scope3_category_number: int | None = Field(default=None, ge=1, le=15)
    description: str
    fuel_or_material: str | None = None
    vehicle_class: str | None = None
    activity_amount: Decimal | None = Field(default=None, ge=0)
    activity_unit: str
    prior_period_amount: Decimal | None = Field(default=None, ge=0)
    currency: str | None = None
    factor_id: str
    method: Literal["FUEL_BASED", "METERED_ENERGY", "AVERAGE_DATA", "SPEND_BASED", "DISTANCE_BASED",
                    "SUPPLIER_SPECIFIC", "SCREENING_CHARGE_LEAK", "MATERIAL_BALANCE", "WASTE_TYPE_SPECIFIC"]
    measurement_basis: Literal["METERED", "INVOICED", "CALCULATED", "ESTIMATED", "PROXY"]
    activity_uncertainty_pct: float = Field(ge=0, le=300)
    data_quality: DataQuality
    boundary_basis: Literal["OPERATIONAL_CONTROL", "EQUITY_SHARE", "FINANCIAL_CONTROL"]
    refrigerant: Refrigerant | None = None
    freight: FreightDetail | None = None
    travel: TravelDetail | None = None
    scope2: Scope2Detail | None = None
    fera: FeraDetail | None = None
    base_year_tco2e: Decimal = Field(ge=0)
    synthetic_scenario: str
    synthetic_expected_issues: list[str] = Field(default_factory=list)


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class IssueCode(str, Enum):
    MISSING_ACTIVITY_DATA = "MISSING_ACTIVITY_DATA"
    STALE_FACTOR = "STALE_FACTOR"
    UNIT_MISMATCH = "UNIT_MISMATCH"
    DOUBLE_COUNT_RISK = "DOUBLE_COUNT_RISK"
    ESTIMATED_SPEND_BASED = "ESTIMATED_SPEND_BASED"
    REC_VINTAGE_MISMATCH = "REC_VINTAGE_MISMATCH"
    MARKET_BOUNDARY_MISMATCH = "MARKET_BOUNDARY_MISMATCH"
    INSTRUMENT_OVER_ALLOCATED = "INSTRUMENT_OVER_ALLOCATED"
    BOUNDARY_AMBIGUOUS = "BOUNDARY_AMBIGUOUS"
    OUTLIER_INTENSITY = "OUTLIER_INTENSITY"
    ACQUISITION_RECALC_NEEDED = "ACQUISITION_RECALC_NEEDED"


class QualityBand(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class GasLine(BaseModel):
    gas: str
    gwp: Decimal
    kg_gas: Decimal
    tco2e: Decimal


class InstrumentApplication(BaseModel):
    instrument_id: str
    instrument_type: str
    rank: int
    market: str
    vintage_year: int
    applied_mwh: Decimal
    factor_kg_co2e_per_kwh: Decimal
    tco2e: Decimal
    accepted: bool
    rejection_reason: str | None = None


class InventoryLine(BaseModel):
    activity_id: str
    period: str
    site_id: str
    site_name: str
    country: str
    site_type: str
    scope: int
    category: str
    scope3_category_number: int | None
    description: str
    method: str
    measurement_basis: str
    activity_amount: Decimal | None
    activity_unit: str
    gap_filled: bool
    converted_amount: Decimal | None
    converted_unit: str
    factor_id: str
    factor_source: str
    factor_publication_year: int
    gas_breakdown: list[GasLine]
    biogenic_co2_tonnes: Decimal
    location_based_tco2e: Decimal
    market_based_tco2e: Decimal
    instruments_applied: list[InstrumentApplication]
    market_based_notes: list[str]
    residual_mwh: Decimal | None
    consolidation_share: Decimal
    included_in_consolidation: bool
    consolidated_location_based_tco2e: Decimal
    consolidated_market_based_tco2e: Decimal
    data_quality_score: float
    data_quality_band: QualityBand
    uncertainty_pct: float
    estimated: bool
    supplier_specific: bool
    base_year_tco2e: Decimal
    consolidated_base_year_tco2e: Decimal
    movement_tco2e: Decimal
    like_for_like: bool
    computable: bool
    double_count_counterparts: list[str]
    issues: list[IssueCode]


class InventoryPage(BaseModel):
    reporting_year: int
    consolidation_approach: str
    gwp_set: str
    gwp_source: str
    scope2_reporting: str
    data: list[InventoryLine]
    pagination: PageMeta
    summary: dict[str, Any]


class InterventionInput(StrictModel):
    intervention_id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9_-]{2,31}$")
    name: str = Field(min_length=3, max_length=120)
    scope: Literal[1, 2, 3]
    category: str = Field(min_length=3, max_length=64)
    site_id: str | None = Field(default=None, pattern=r"^SITE-\d{2}$")
    annual_abatement_tco2e: Decimal = Field(gt=0, max_digits=14, decimal_places=3)
    capex: Decimal = Field(default=Decimal("0"), ge=0, max_digits=16, decimal_places=2)
    opex_per_year: Decimal = Field(default=Decimal("0"), ge=0, max_digits=16, decimal_places=2)
    start_date: date
    lifetime_years: int = Field(ge=1, le=40)
    ramp_years: int = Field(default=1, ge=1, le=15)
    market_instrument_id: str | None = Field(default=None, max_length=40)
    instrument_volume_mwh: Decimal | None = Field(default=None, gt=0, max_digits=12, decimal_places=3)

    @model_validator(mode="after")
    def _coherent(self) -> "InterventionInput":
        if self.ramp_years > self.lifetime_years:
            raise ValueError("ramp_years cannot exceed lifetime_years")
        if self.market_instrument_id and self.instrument_volume_mwh is None:
            raise ValueError("instrument_volume_mwh is required when market_instrument_id is set")
        if self.instrument_volume_mwh is not None and not self.market_instrument_id:
            raise ValueError("instrument_volume_mwh requires market_instrument_id")
        return self


class StructuralChangeInput(StrictModel):
    change_type: Literal["ACQUISITION", "DIVESTMENT", "OUTSOURCING", "INSOURCING", "METHODOLOGY_CHANGE"]
    description: str = Field(min_length=3, max_length=200)
    site_id: str | None = Field(default=None, pattern=r"^SITE-\d{2}$")
    tco2e_impact: Decimal = Field(max_digits=16, decimal_places=3)
    effective_date: date


class TargetEvaluateRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    target_id: str = Field(pattern=r"^TGT-[A-Z0-9-]{2,28}$")
    plan_name: str = Field(min_length=3, max_length=120)
    interventions: list[InterventionInput] = Field(min_length=1, max_length=400)
    structural_changes: list[StructuralChangeInput] = Field(default_factory=list, max_length=40)
    include_gwp_methodology_change: bool = False
    discount_rate: Decimal = Field(default=Decimal("0.08"), ge=0, le=Decimal("0.3"),
                                   max_digits=5, decimal_places=4)
    consolidation: Literal["OPERATIONAL_CONTROL", "FINANCIAL_CONTROL", "EQUITY_SHARE"] | None = None
    gwp_set: Literal["AR6", "AR5"] | None = None
    notes: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _unique_ids(self) -> "TargetEvaluateRequest":
        ids = [i.intervention_id for i in self.interventions]
        if len(set(ids)) != len(ids):
            raise ValueError("intervention_id values must be unique")
        return self


class TrajectoryRow(BaseModel):
    year: int
    target_allowed_tco2e: Decimal
    projected_before_plan_tco2e: Decimal
    plan_abatement_tco2e: Decimal
    projected_after_plan_tco2e: Decimal
    gap_tco2e: Decimal
    on_track: bool
    target_allowed_intensity: Decimal | None = None
    projected_intensity: Decimal | None = None


class AbatementCurveRow(BaseModel):
    rank: int
    intervention_id: str
    name: str
    scope: int
    category: str
    annual_abatement_tco2e: Decimal
    capex: Decimal
    capital_recovery_factor: Decimal
    annualised_capex: Decimal
    opex_per_year: Decimal
    annual_cost: Decimal
    cost_per_tonne: Decimal
    cumulative_abatement_tco2e: Decimal
    cumulative_annual_cost: Decimal


class InstrumentCheck(BaseModel):
    intervention_id: str
    instrument_id: str
    requested_mwh: Decimal
    available_mwh: Decimal
    vintage_ok: bool
    market_ok: bool
    volume_ok: bool
    message: str


class RecalculationDriver(BaseModel):
    source: str
    change_type: str
    site_id: str | None
    description: str
    tco2e_impact: Decimal


class TargetEvaluateResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    plan_id: str
    committed: bool
    evaluated_at: datetime
    reporting_year: int
    consolidation_approach: str
    gwp_set: str
    target: dict[str, Any]
    current_tco2e: Decimal
    base_year: dict[str, Any]
    recalculation_drivers: list[RecalculationDriver]
    trajectory: list[TrajectoryRow]
    abatement_curve: list[AbatementCurveRow]
    target_year_outcome: dict[str, Any]
    net_zero_outcome: dict[str, Any]
    scope2_market_claim: dict[str, Any]
    instrument_checks: list[InstrumentCheck]
    totals: dict[str, Any]
    warnings: list[str]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Inventory:
    """A fully built inventory for one GWP set and one consolidation approach."""

    def __init__(self, lines: list[InventoryLine], gwp_set: str, consolidation: str) -> None:
        self.lines = lines
        self.gwp_set = gwp_set
        self.consolidation = consolidation
        self.by_id = {line.activity_id: line for line in lines}

    def total(self, basis: str, scopes: set[int] | None = None) -> Decimal:
        out = Decimal("0")
        for line in self.lines:
            if scopes is not None and line.scope not in scopes:
                continue
            out += line.consolidated_market_based_tco2e if basis == "MARKET_BASED" \
                else line.consolidated_location_based_tco2e
        return tonnes(out)


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.organization = raw["organization"]
        self.sites = {s.site_id: s for s in parse_rows(Site, raw, "sites")}
        self.factors = {f.factor_id: f for f in parse_rows(EmissionFactor, raw, "emission_factors")}
        self.instruments = {i.instrument_id: i for i in parse_rows(MarketInstrument, raw, "market_instruments")}
        self.supplier_factors = {s.factor_id: s
                                 for s in parse_rows(SupplierFactor, raw, "supplier_specific_factors")}
        self.scope3_categories = parse_rows(Scope3Category, raw, "scope3_categories")
        self.targets = {t.target_id: t for t in parse_rows(Target, raw, "targets")}
        self.catalogue = parse_rows(AbatementOption, raw, "abatement_option_catalogue")
        self.activities = parse_rows(Activity, raw, "activities")
        self.units: dict[str, dict[str, Any]] = raw["unit_conversions"]
        self.gwp_sets: dict[str, dict[str, Any]] = raw["gwp_sets"]
        self.base_year_section: dict[str, Any] = raw["base_year"]
        self.reporting_year = int(self.organization["reporting_year"])
        self.base_year = int(self.base_year_section["base_year"])
        self.significance_threshold_pct = Decimal(str(self.base_year_section["significance_threshold_pct"]))
        self.default_consolidation = str(self.organization["consolidation_approach"])
        self.default_gwp_set = str(self.organization["gwp_set"])
        self.revenue = Decimal(str(self.organization["revenue"]["amount"]))
        self.production = Decimal(str(self.organization["production_volume"]["amount"]))
        self.growth_rate = Decimal(str(self.organization["business_as_usual_growth_rate"]))
        self.lock = threading.RLock()
        self.version = 0
        self.adopted_plan: dict[str, Any] | None = None
        self.recalculated_base: dict[str, Any] | None = None
        self._cache: dict[tuple[str, str, int], Inventory] = {}
        for act in self.activities:
            if act.site_id not in self.sites:
                raise ValueError(f"{act.activity_id}: unknown site {act.site_id}")
            if act.factor_id not in self.factors:
                raise ValueError(f"{act.activity_id}: unknown factor {act.factor_id}")
        # Scope 1 counterparts used as evidence for double-counting findings.
        self.scope1_index: dict[tuple[str, str], list[str]] = defaultdict(list)
        for act in self.activities:
            if act.scope == 1:
                self.scope1_index[(act.site_id, act.period)].append(act.activity_id)

    # ------------------------------------------------------------------ #
    # Units and gas arithmetic                                           #
    # ------------------------------------------------------------------ #
    def convert(self, amount: Decimal, unit: str, dimension: str) -> Decimal | None:
        table = self.units[dimension]["units"]
        if unit not in table:
            return None
        return amount * Decimal(str(table[unit]))

    def gwp_values(self, gwp_set: str) -> dict[str, Decimal]:
        return {g: Decimal(str(v)) for g, v in self.gwp_sets[gwp_set]["values"].items()}

    def gases(self, canonical: Decimal, factor: EmissionFactor,
              gwp: dict[str, Decimal]) -> tuple[list[GasLine], Decimal, Decimal]:
        rows: list[GasLine] = []
        total = Decimal("0")
        biogenic = Decimal("0")
        for gas, value in factor.gas_factors.items():
            if gas not in gwp:
                raise api_error(422, "UNKNOWN_GAS", f"No global warming potential for {gas}.", {"gas": gas})
            kg_gas = canonical * value
            tco2e = tonnes(kg_gas * gwp[gas] / THOUSAND)
            rows.append(GasLine(gas=gas, gwp=gwp[gas], kg_gas=kg_gas.quantize(Decimal("0.000001"),
                                                                              rounding=ROUND_HALF_UP),
                                tco2e=tco2e))
            total += tco2e
            if gas == "CO2_BIOGENIC":
                biogenic += tonnes(kg_gas / THOUSAND)
        return rows, tonnes(total), biogenic

    def consolidation_share(self, site: Site, approach: str) -> Decimal:
        if approach == "OPERATIONAL_CONTROL":
            return Decimal("1") if site.operational_control else Decimal("0")
        if approach == "FINANCIAL_CONTROL":
            return Decimal("1") if site.financial_control else Decimal("0")
        return Decimal(site.equity_share_pct) / HUNDRED

    # ------------------------------------------------------------------ #
    # Inventory build                                                    #
    # ------------------------------------------------------------------ #
    def inventory(self, gwp_set: str, consolidation: str) -> Inventory:
        with self.lock:
            key = (gwp_set, consolidation, self.version)
            cached = self._cache.get(key)
            if cached is None:
                cached = self._build(gwp_set, consolidation)
                if len(self._cache) > 12:
                    self._cache.clear()
                self._cache[key] = cached
            return cached

    def _build(self, gwp_set: str, consolidation: str) -> Inventory:
        gwp = self.gwp_values(gwp_set)
        remaining_kwh = {i.instrument_id: Decimal(i.volume_mwh) * THOUSAND for i in self.instruments.values()}
        lines: list[InventoryLine] = []
        for act in sorted(self.activities, key=lambda a: a.activity_id):
            lines.append(self._line(act, gwp, gwp_set, consolidation, remaining_kwh))
        self._flag_outliers(lines)
        return Inventory(lines, gwp_set, consolidation)

    def _line(self, act: Activity, gwp: dict[str, Decimal], gwp_set: str, consolidation: str,
              remaining_kwh: dict[str, Decimal]) -> InventoryLine:
        site = self.sites[act.site_id]
        factor = self.factors[act.factor_id]
        issues: set[IssueCode] = set()
        notes: list[str] = []

        amount = act.activity_amount
        gap_filled = False
        if amount is None:
            issues.add(IssueCode.MISSING_ACTIVITY_DATA)
            if act.prior_period_amount is not None:
                amount = act.prior_period_amount
                gap_filled = True
                notes.append("Activity data gap-filled by extrapolating the prior period.")
            else:
                notes.append("No activity data and no prior period to extrapolate from; line unquantified.")
        canonical = None if amount is None else self.convert(amount, act.activity_unit, factor.dimension)
        if amount is not None and canonical is None:
            issues.add(IssueCode.UNIT_MISMATCH)
            notes.append(f"Activity unit '{act.activity_unit}' is not a {factor.dimension.lower()} unit; "
                         f"factor '{factor.factor_id}' is per {factor.denominator_unit}.")
        computable = canonical is not None

        if factor.publication_year < act.reporting_year - settings.stale_factor_years:
            issues.add(IssueCode.STALE_FACTOR)
        if act.method == "SPEND_BASED":
            issues.add(IssueCode.ESTIMATED_SPEND_BASED)
        counterparts: list[str] = []
        if (act.fera is not None and act.fera.includes_combustion_emissions) or \
                (act.freight is not None and act.freight.carrier_is_own_fleet):
            issues.add(IssueCode.DOUBLE_COUNT_RISK)
            counterparts = list(self.scope1_index.get((act.site_id, act.period), []))
        if site.joint_venture and act.boundary_basis != self.default_consolidation:
            issues.add(IssueCode.BOUNDARY_AMBIGUOUS)
        if site.structural_change is not None:
            issues.add(IssueCode.ACQUISITION_RECALC_NEEDED)

        gas_rows: list[GasLine] = []
        location = Decimal("0.000000")
        biogenic = Decimal("0.000000")
        if canonical is not None:
            gas_rows, location, biogenic = self.gases(canonical, factor, gwp)

        market = location
        applications: list[InstrumentApplication] = []
        residual_mwh: Decimal | None = None
        supplier_specific = act.method == "SUPPLIER_SPECIFIC"
        if act.scope == 2 and canonical is not None:
            market, applications, residual_mwh, supplier_used, extra_issues, extra_notes = \
                self._market_based(act, site, canonical, gwp, remaining_kwh)
            supplier_specific = supplier_specific or supplier_used
            issues.update(extra_issues)
            notes.extend(extra_notes)

        share = self.consolidation_share(site, consolidation)
        score = round((act.data_quality.temporal + act.data_quality.geographical + act.data_quality.technology
                       + act.data_quality.completeness + act.data_quality.reliability) / 5, 2)
        band = QualityBand.HIGH if score <= settings.data_quality_high_max else (
            QualityBand.MEDIUM if score <= settings.data_quality_medium_max else QualityBand.LOW)
        uncertainty = round(math.sqrt(act.activity_uncertainty_pct ** 2 + factor.uncertainty_pct ** 2), 2)
        estimated = (act.method in ESTIMATION_METHODS or act.measurement_basis in ESTIMATED_BASES
                     or gap_filled or not computable)
        consolidated_location = tonnes(location * share)
        consolidated_market = tonnes(market * share)
        consolidated_base = tonnes(act.base_year_tco2e * share)
        basis_value = consolidated_market if act.scope == 2 else consolidated_location
        return InventoryLine(
            activity_id=act.activity_id, period=act.period, site_id=act.site_id, site_name=site.name,
            country=site.country, site_type=site.site_type, scope=act.scope, category=act.category,
            scope3_category_number=act.scope3_category_number, description=act.description, method=act.method,
            measurement_basis=act.measurement_basis, activity_amount=act.activity_amount,
            activity_unit=act.activity_unit, gap_filled=gap_filled, converted_amount=canonical,
            converted_unit=factor.denominator_unit, factor_id=act.factor_id, factor_source=factor.source,
            factor_publication_year=factor.publication_year, gas_breakdown=gas_rows,
            biogenic_co2_tonnes=biogenic, location_based_tco2e=location, market_based_tco2e=market,
            instruments_applied=applications, market_based_notes=notes, residual_mwh=residual_mwh,
            consolidation_share=share, included_in_consolidation=share > 0,
            consolidated_location_based_tco2e=consolidated_location,
            consolidated_market_based_tco2e=consolidated_market, data_quality_score=score,
            data_quality_band=band, uncertainty_pct=uncertainty, estimated=estimated,
            supplier_specific=supplier_specific, base_year_tco2e=act.base_year_tco2e,
            consolidated_base_year_tco2e=consolidated_base,
            movement_tco2e=tonnes(basis_value - consolidated_base),
            like_for_like=site.structural_change is None, computable=computable,
            double_count_counterparts=counterparts, issues=sorted(issues, key=lambda i: i.value))

    def _market_based(self, act: Activity, site: Site, canonical: Decimal, gwp: dict[str, Decimal],
                      remaining_kwh: dict[str, Decimal]) -> tuple[Decimal, list[InstrumentApplication],
                                                                  Decimal, bool, set[IssueCode], list[str]]:
        """Scope 2 Guidance market-based hierarchy, applied once across the whole inventory."""
        detail = act.scope2
        issues: set[IssueCode] = set()
        notes: list[str] = []
        applications: list[InstrumentApplication] = []
        total = Decimal("0")
        left = canonical
        volume_limited = False
        if detail is None:
            return tonnes(total), applications, Decimal("0"), False, issues, notes
        ordered = sorted((self.instruments[i] for i in detail.instrument_ids if i in self.instruments),
                         key=lambda i: (INSTRUMENT_RANK.get(i.instrument_type, 9), i.instrument_id))
        for inst in ordered:
            rank = INSTRUMENT_RANK.get(inst.instrument_type, 9)
            reason = None
            if inst.vintage_year != act.reporting_year:
                reason = (f"vintage {inst.vintage_year} is not the reporting year {act.reporting_year}; "
                          "the Scope 2 Guidance requires instruments from the same reporting period")
                issues.add(IssueCode.REC_VINTAGE_MISMATCH)
            elif inst.market != site.country:
                reason = (f"market {inst.market} is outside the market boundary of the consuming site "
                          f"({site.country})")
                issues.add(IssueCode.MARKET_BOUNDARY_MISMATCH)
            if reason is not None:
                applications.append(InstrumentApplication(
                    instrument_id=inst.instrument_id, instrument_type=inst.instrument_type, rank=rank,
                    market=inst.market, vintage_year=inst.vintage_year, applied_mwh=Decimal("0.000000"),
                    factor_kg_co2e_per_kwh=inst.factor_kg_co2e_per_kwh, tco2e=Decimal("0.000000"),
                    accepted=False, rejection_reason=reason))
                continue
            available = remaining_kwh.get(inst.instrument_id, Decimal("0"))
            applied = min(left, available)
            if applied < left:
                volume_limited = True
            remaining_kwh[inst.instrument_id] = available - applied
            left -= applied
            segment = tonnes(applied * inst.factor_kg_co2e_per_kwh / THOUSAND)
            total += segment
            applications.append(InstrumentApplication(
                instrument_id=inst.instrument_id, instrument_type=inst.instrument_type, rank=rank,
                market=inst.market, vintage_year=inst.vintage_year,
                applied_mwh=(applied / THOUSAND).quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
                factor_kg_co2e_per_kwh=inst.factor_kg_co2e_per_kwh, tco2e=segment, accepted=True))
            if left <= 0:
                break
        if left > 0 and volume_limited:
            issues.add(IssueCode.INSTRUMENT_OVER_ALLOCATED)
            notes.append("A contractual instrument was exhausted before this line was covered; the claimed "
                         "volume exceeds the retired volume, so the shortfall falls to the residual mix.")
        supplier_used = False
        if left > 0:
            supplier = self.supplier_factors.get(detail.supplier_specific_factor_id or "")
            if supplier is not None and supplier.market == site.country:
                total += tonnes(left * supplier.factor_kg_co2e_per_kwh / THOUSAND)
                supplier_used = True
                notes.append(f"Residual {left / THOUSAND:.3f} MWh priced at the supplier-specific rate "
                             f"{supplier.factor_id}.")
            else:
                if supplier is not None:
                    notes.append(f"Supplier-specific rate {supplier.factor_id} is published for market "
                                 f"{supplier.market}, not {site.country}; it was not applied.")
                residual = self.factors.get(detail.residual_mix_factor_id or "")
                if residual is not None:
                    _, residual_total, _ = self.gases(left, residual, gwp)
                    total += residual_total
                    notes.append(f"Residual {left / THOUSAND:.3f} MWh priced at the {residual.factor_id} "
                                 "residual mix.")
                else:
                    fallback = self.factors[act.factor_id]
                    _, fallback_total, _ = self.gases(left, fallback, gwp)
                    total += fallback_total
                    notes.append("No residual mix is published for this market or carrier; the Scope 2 "
                                 "Guidance fallback to the grid-average factor was used.")
        return (tonnes(total), applications, (left / THOUSAND).quantize(Decimal("0.000001"),
                                                                        rounding=ROUND_HALF_UP),
                supplier_used, issues, notes)

    def _flag_outliers(self, lines: list[InventoryLine]) -> None:
        """Robust outlier on log emission intensity per tonne of site throughput within a peer group."""
        groups: dict[tuple[str, str, str, str], list[tuple[InventoryLine, float]]] = defaultdict(list)
        for line in lines:
            if not line.computable or line.location_based_tco2e <= 0:
                continue
            throughput = self.sites[line.site_id].annual_throughput_tonnes
            intensity = float(line.location_based_tco2e) / throughput
            if intensity <= 0:
                continue
            groups[(str(line.scope), line.category, line.factor_id, line.site_type)].append(
                (line, math.log(intensity)))
        for members in groups.values():
            if len(members) < settings.outlier_min_group:
                continue
            values = [v for _, v in members]
            median = statistics.median(values)
            mad = statistics.median([abs(v - median) for v in values])
            sigma = 1.4826 * mad
            if sigma <= 0:
                continue
            for line, value in members:
                if abs(value - median) / sigma > settings.outlier_mad_z:
                    line.issues = sorted(set(line.issues) | {IssueCode.OUTLIER_INTENSITY},
                                         key=lambda i: i.value)

    # ------------------------------------------------------------------ #
    # Aggregates                                                         #
    # ------------------------------------------------------------------ #
    def structural_impacts(self, inv: Inventory) -> list[RecalculationDriver]:
        """Base-year recalculation drivers that come from the inventory itself."""
        drivers: list[RecalculationDriver] = []
        for site in sorted(self.sites.values(), key=lambda s: s.site_id):
            change = site.structural_change
            if change is None:
                continue
            current = tonnes(sum((line.consolidated_market_based_tco2e if line.scope == 2
                                  else line.consolidated_location_based_tco2e)
                                 for line in inv.lines if line.site_id == site.site_id))
            base = tonnes(sum(line.consolidated_base_year_tco2e for line in inv.lines
                              if line.site_id == site.site_id))
            impact = current if change.change_type in ("ACQUISITION", "INSOURCING") else -base
            drivers.append(RecalculationDriver(
                source="INVENTORY", change_type=change.change_type, site_id=site.site_id,
                description=f"{change.change_type.title()} of {site.name} effective "
                            f"{change.effective_date.isoformat()}",
                tco2e_impact=tonnes(impact)))
        return drivers


# =========================================================================== #
# Target maths                                                                #
# =========================================================================== #
def capital_recovery_factor(rate: Decimal, years: int) -> Decimal:
    """CRF = r(1+r)^n / ((1+r)^n - 1); with a zero discount rate it degrades to 1/n."""
    if rate == 0:
        return (Decimal("1") / Decimal(years)).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)
    growth = (Decimal("1") + rate) ** years
    return (rate * growth / (growth - Decimal("1"))).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)


def abatement_in_year(iv: InterventionInput, year: int) -> Decimal:
    start = iv.start_date.year
    if year < start or year >= start + iv.lifetime_years:
        return Decimal("0.000000")
    ramped = min(Decimal(year - start + 1) / Decimal(iv.ramp_years), Decimal("1"))
    return tonnes(iv.annual_abatement_tco2e * ramped)


def allowed_in_year(base_total: Decimal, rate: Decimal, base_year: int, year: int) -> Decimal:
    factor = Decimal("1") - rate * Decimal(year - base_year)
    if factor < 0:
        factor = Decimal("0")
    return tonnes(base_total * factor)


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
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d activity records across %d sites for reporting year %d",
                len(state.engine.activities), len(state.engine.sites), state.engine.reporting_year)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version, "activities": len(engine.activities),
            "sites": len(engine.sites), "emission_factors": len(engine.factors),
            "reporting_year": engine.reporting_year, "base_year": engine.base_year,
            "consolidation_approach": engine.default_consolidation, "gwp_set": engine.default_gwp_set,
            "committed_plan": None if engine.adopted_plan is None else engine.adopted_plan["plan_id"],
            "dataset_anchor_utc": engine.metadata.get("anchor_utc"),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/emissions/inventory", response_model=InventoryPage, tags=["inventory"])
def emissions_inventory(
    _: Annotated[str, Depends(require_api_key)],
    scope: Annotated[list[Annotated[int, Field(ge=1, le=3)]] | None, Query()] = None,
    category: Annotated[list[str] | None, Query()] = None,
    scope3_category_number: Annotated[int | None, Query(ge=1, le=15)] = None,
    site_id: Annotated[str | None, Query(max_length=16)] = None,
    country: Annotated[str | None, Query(min_length=2, max_length=2)] = None,
    gas: Annotated[str | None, Query(max_length=20)] = None,
    method: Annotated[list[str] | None, Query()] = None,
    data_quality_band: Annotated[list[QualityBand] | None, Query()] = None,
    issue: Annotated[list[IssueCode] | None, Query()] = None,
    period: Annotated[str | None, Query(max_length=12)] = None,
    min_tco2e: Annotated[float | None, Query(ge=0)] = None,
    estimated_only: Annotated[bool | None, Query()] = None,
    consolidation: Annotated[Literal["OPERATIONAL_CONTROL", "FINANCIAL_CONTROL", "EQUITY_SHARE"] | None,
                             Query()] = None,
    gwp_set: Annotated[Literal["AR6", "AR5"] | None, Query()] = None,
    sort_by: Annotated[Literal["tco2e", "activity_id", "data_quality", "uncertainty", "movement",
                               "site", "category"], Query()] = "tco2e",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> InventoryPage:
    engine = state.engine
    approach = consolidation or engine.default_consolidation
    gwp_key = gwp_set or engine.default_gwp_set
    inv = engine.inventory(gwp_key, approach)
    scopes = set(scope) if scope else None
    cats = {c.upper() for c in category} if category else None
    methods = {m.upper() for m in method} if method else None
    bands = set(data_quality_band) if data_quality_band else None
    wanted = set(issue) if issue else None
    rows: list[InventoryLine] = []
    for line in inv.lines:
        if scopes and line.scope not in scopes:
            continue
        if cats and line.category not in cats:
            continue
        if scope3_category_number is not None and line.scope3_category_number != scope3_category_number:
            continue
        if site_id and line.site_id != site_id:
            continue
        if country and line.country != country.upper():
            continue
        if gas and not any(g.gas.upper() == gas.upper() for g in line.gas_breakdown):
            continue
        if methods and line.method not in methods:
            continue
        if bands and line.data_quality_band not in bands:
            continue
        if wanted and not wanted.intersection(line.issues):
            continue
        if period and line.period != period:
            continue
        if min_tco2e is not None and float(line.consolidated_location_based_tco2e) < min_tco2e:
            continue
        if estimated_only is not None and line.estimated != estimated_only:
            continue
        rows.append(line)
    keys = {
        "tco2e": lambda l: (-l.consolidated_location_based_tco2e, l.activity_id),
        "activity_id": lambda l: (l.activity_id,),
        "data_quality": lambda l: (-l.data_quality_score, l.activity_id),
        "uncertainty": lambda l: (-l.uncertainty_pct, l.activity_id),
        "movement": lambda l: (-abs(l.movement_tco2e), l.activity_id),
        "site": lambda l: (l.site_id, l.activity_id),
        "category": lambda l: (l.scope, l.category, l.activity_id),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    return InventoryPage(
        reporting_year=engine.reporting_year, consolidation_approach=approach, gwp_set=gwp_key,
        gwp_source=engine.gwp_sets[gwp_key]["assessment_report"],
        scope2_reporting="Dual reporting: location-based and market-based (GHG Protocol Scope 2 Guidance)",
        data=window, pagination=meta, summary=build_summary(engine, inv, rows, approach, gwp_key))


def build_summary(engine: Engine, inv: Inventory, rows: list[InventoryLine], approach: str,
                  gwp_key: str) -> dict[str, Any]:
    zero = Decimal("0")
    scope_loc: dict[int, Decimal] = {1: zero, 2: zero, 3: zero}
    scope_mkt: dict[int, Decimal] = {1: zero, 2: zero, 3: zero}
    by_category: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    by_site: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    by_country: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    by_gas: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    issue_counts: dict[str, int] = defaultdict(int)
    band_counts: dict[str, int] = defaultdict(int)
    biogenic = zero
    base_total = zero
    lfl_base = zero
    lfl_current = zero
    estimated_s3 = zero
    total_s3 = zero
    supplier_specific = zero
    unquantified = 0
    weighted_quality = 0.0
    weighted_denominator = 0.0
    variance = Decimal("0")
    for line in rows:
        basis = line.consolidated_market_based_tco2e if line.scope == 2 \
            else line.consolidated_location_based_tco2e
        scope_loc[line.scope] += line.consolidated_location_based_tco2e
        scope_mkt[line.scope] += line.consolidated_market_based_tco2e
        by_category[line.category] += basis
        by_site[line.site_id] += basis
        by_country[line.country] += basis
        for gl in line.gas_breakdown:
            by_gas[gl.gas] += tonnes(gl.tco2e * line.consolidation_share)
        for code in line.issues:
            issue_counts[code.value] += 1
        band_counts[line.data_quality_band.value] += 1
        biogenic += tonnes(line.biogenic_co2_tonnes * line.consolidation_share)
        base_total += line.consolidated_base_year_tco2e
        if line.like_for_like:
            lfl_base += line.consolidated_base_year_tco2e
            lfl_current += basis
        if line.scope == 3:
            total_s3 += basis
            if line.estimated:
                estimated_s3 += basis
        if line.supplier_specific:
            supplier_specific += basis
        if not line.computable:
            unquantified += 1
        weighted_quality += line.data_quality_score * float(basis)
        weighted_denominator += float(basis)
        variance += (basis * Decimal(str(line.uncertainty_pct)) / HUNDRED) ** 2
    total_loc = tonnes(sum(scope_loc.values(), zero))
    total_mkt = tonnes(sum(scope_mkt.values(), zero))
    headline = tonnes(scope_loc[1] + scope_mkt[2] + scope_loc[3])
    drivers = engine.structural_impacts(inv)
    structural = tonnes(sum((abs(d.tco2e_impact) for d in drivers), zero))
    dataset_base = Decimal(str(engine.base_year_section["total_tco2e"]))
    reference_base = dataset_base if engine.recalculated_base is None \
        else Decimal(str(engine.recalculated_base["recalculated_total_tco2e"]))
    significance = (structural / reference_base * HUNDRED).quantize(Decimal("0.0001"),
                                                                    rounding=ROUND_HALF_UP) \
        if reference_base > 0 else Decimal("0")
    alt_set = "AR5" if gwp_key == "AR6" else "AR6"
    alt_total = engine.inventory(alt_set, approach).total("MARKET_BASED")
    top5 = sorted(by_category.items(), key=lambda kv: -kv[1])[:5]
    revenue_millions = engine.revenue / Decimal("1000000")
    uncertainty_total = (Decimal(str(math.sqrt(float(variance)))) / headline * HUNDRED).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP) if headline > 0 else Decimal("0")
    return {
        "lines": len(rows),
        "unquantified_lines": unquantified,
        "totals_tco2e": {
            "scope_1": str(tonnes(scope_loc[1])),
            "scope_2_location_based": str(tonnes(scope_loc[2])),
            "scope_2_market_based": str(tonnes(scope_mkt[2])),
            "scope_3": str(tonnes(scope_loc[3])),
            "total_location_based": str(total_loc),
            "total_market_based": str(total_mkt),
            "headline_total_market_based_scope_2": str(headline),
        },
        "biogenic_co2_tonnes_outside_scopes": str(tonnes(biogenic)),
        "by_category": {k: str(tonnes(v)) for k, v in sorted(by_category.items())},
        "by_site": {k: str(tonnes(v)) for k, v in sorted(by_site.items())},
        "by_country": {k: str(tonnes(v)) for k, v in sorted(by_country.items())},
        "by_gas": {k: str(tonnes(v)) for k, v in sorted(by_gas.items())},
        "top_5_categories": [{"category": k, "tco2e": str(tonnes(v)),
                              "share_pct": str((v / headline * HUNDRED).quantize(Decimal("0.01"),
                                                                                 rounding=ROUND_HALF_UP))
                              if headline > 0 else "0.00"} for k, v in top5],
        "intensity": {
            "tco2e_per_million_revenue": str((headline / revenue_millions).quantize(Decimal("0.0001"),
                                                                                    rounding=ROUND_HALF_UP))
            if revenue_millions > 0 else "0.0000",
            "tco2e_per_tonne_product": str((headline / engine.production).quantize(Decimal("0.000001"),
                                                                                   rounding=ROUND_HALF_UP))
            if engine.production > 0 else "0.000000",
            "revenue": str(engine.revenue), "revenue_currency": engine.organization["revenue"]["currency"],
            "production_tonnes": str(engine.production),
        },
        "scope_3_estimated_share_pct": str((estimated_s3 / total_s3 * HUNDRED).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP)) if total_s3 > 0 else "0.00",
        "supplier_specific_share_pct": str((supplier_specific / headline * HUNDRED).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP)) if headline > 0 else "0.00",
        "data_quality": {"weighted_score": round(weighted_quality / weighted_denominator, 3)
                         if weighted_denominator > 0 else None,
                         "bands": {k: band_counts.get(k, 0) for k in ("HIGH", "MEDIUM", "LOW")}},
        "uncertainty_pct_total": str(uncertainty_total),
        "base_year": {
            "year": engine.base_year,
            "gwp_set": engine.base_year_section["gwp_set"],
            "filtered_base_tco2e": str(tonnes(base_total)),
            "dataset_base_total_tco2e": str(dataset_base),
            "movement_tco2e": str(tonnes(headline - base_total)),
            "movement_pct": str(((headline - base_total) / base_total * HUNDRED).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP)) if base_total > 0 else "0.00",
            "like_for_like_base_tco2e": str(tonnes(lfl_base)),
            "like_for_like_current_tco2e": str(tonnes(lfl_current)),
            "like_for_like_movement_tco2e": str(tonnes(lfl_current - lfl_base)),
            "like_for_like_movement_pct": str(((lfl_current - lfl_base) / lfl_base * HUNDRED).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP)) if lfl_base > 0 else "0.00",
            "recalculated": engine.recalculated_base is not None,
            "recalculated_total_tco2e": None if engine.recalculated_base is None
            else engine.recalculated_base["recalculated_total_tco2e"],
        },
        "recalculation": {
            "significance_threshold_pct": str(engine.significance_threshold_pct),
            "structural_change_tco2e": str(structural),
            "structural_change_pct_of_base_year": str(significance),
            "trigger_status": "RECALCULATION_REQUIRED" if significance >= engine.significance_threshold_pct
            else "BELOW_THRESHOLD",
            "drivers": [d.model_dump(mode="json") for d in drivers],
            "gwp_methodology_change_tco2e": str(tonnes(inv.total("MARKET_BASED") - alt_total)),
            "gwp_methodology_comparison": f"{gwp_key} versus {alt_set}",
            "policy": engine.base_year_section["recalculation_policy"],
        },
        "issues": dict(sorted(issue_counts.items())),
        "adopted_plan": None if engine.adopted_plan is None else {
            "plan_id": engine.adopted_plan["plan_id"], "plan_name": engine.adopted_plan["plan_name"],
            "target_id": engine.adopted_plan["target_id"],
            "interventions": engine.adopted_plan["interventions"],
            "annual_abatement_tco2e": engine.adopted_plan["annual_abatement_tco2e"],
            "committed_at": engine.adopted_plan["committed_at"]},
        "factor_disclaimer": "Every emission factor in this dataset is illustrative and must be replaced "
                             "with the published factor set for the reporting year.",
    }


@app.post("/api/v1/targets/evaluate", response_model=TargetEvaluateResponse, tags=["targets"])
def targets_evaluate(req: TargetEvaluateRequest,
                     actor: Annotated[str, Depends(require_api_key)]) -> TargetEvaluateResponse:
    engine = state.engine
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        if cached["fingerprint"] != _fingerprint(req):
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": str(req.request_id)})
        return cached["response"].model_copy(update={"idempotent_replay": True})
    if len(req.interventions) > settings.max_interventions:
        raise api_error(413, "TOO_MANY_INTERVENTIONS",
                        f"At most {settings.max_interventions} interventions per request.",
                        {"submitted": len(req.interventions)})
    target = engine.targets.get(req.target_id)
    if target is None:
        raise api_error(404, "TARGET_NOT_FOUND", "Unknown target_id.",
                        {"known": sorted(engine.targets)})
    unknown_sites = sorted({i.site_id for i in req.interventions if i.site_id and i.site_id not in engine.sites})
    if unknown_sites:
        raise api_error(404, "SITE_NOT_FOUND", "Unknown site_id on one or more interventions.",
                        {"unknown": unknown_sites})
    unknown_instruments = sorted({i.market_instrument_id for i in req.interventions
                                  if i.market_instrument_id and i.market_instrument_id not in engine.instruments})
    if unknown_instruments:
        raise api_error(404, "INSTRUMENT_NOT_FOUND", "Unknown market_instrument_id.",
                        {"unknown": unknown_instruments, "known": sorted(engine.instruments)})
    approach = req.consolidation or engine.default_consolidation
    gwp_key = req.gwp_set or engine.default_gwp_set
    first_year = engine.reporting_year + 1
    last_year = max(target.target_year, engine.reporting_year + 1)
    for iv in req.interventions:
        if iv.start_date.year < first_year or iv.start_date.year > last_year:
            raise api_error(422, "INTERVENTION_WINDOW",
                            f"start_date must fall between {first_year} and {last_year}.",
                            {"intervention_id": iv.intervention_id,
                             "start_date": iv.start_date.isoformat()})

    with engine.lock:
        if req.mode == "COMMIT" and engine.adopted_plan is not None:
            raise api_error(409, "PLAN_ALREADY_COMMITTED",
                            "A decarbonisation plan is already adopted; supersede it out of band.",
                            {"plan_id": engine.adopted_plan["plan_id"],
                             "committed_at": engine.adopted_plan["committed_at"]})
        inv = engine.inventory(gwp_key, approach)
        scopes = set(target.scopes)
        basis = target.scope2_basis or "LOCATION_BASED"
        current = inv.total(basis, scopes)
        by_scope = {s: inv.total(basis, {s}) for s in (1, 2, 3)}
        over = [{"scope": s, "abatement": str(tonnes(sum((i.annual_abatement_tco2e
                                                          for i in req.interventions if i.scope == s),
                                                         Decimal("0")))),
                 "current_tco2e": str(by_scope[s])}
                for s in (1, 2, 3)
                if sum((i.annual_abatement_tco2e for i in req.interventions if i.scope == s),
                       Decimal("0")) > by_scope[s]]
        if over:
            raise api_error(422, "ABATEMENT_EXCEEDS_BASELINE",
                            "Planned abatement exceeds the current emissions of that scope.",
                            {"scopes": over})

        # ---- base-year recalculation ------------------------------------
        drivers = engine.structural_impacts(inv)
        for change in req.structural_changes:
            drivers.append(RecalculationDriver(source="PLAN", change_type=change.change_type,
                                               site_id=change.site_id, description=change.description,
                                               tco2e_impact=tonnes(change.tco2e_impact)))
        if req.include_gwp_methodology_change:
            alt = "AR5" if gwp_key == "AR6" else "AR6"
            delta = tonnes(inv.total("MARKET_BASED") - engine.inventory(alt, approach).total("MARKET_BASED"))
            drivers.append(RecalculationDriver(
                source="PLAN", change_type="METHODOLOGY_CHANGE", site_id=None,
                description=f"Restating the base year from {alt} to {gwp_key} global warming potentials",
                tco2e_impact=delta))
        dataset_base = Decimal(str(engine.base_year_section["total_tco2e"]))
        signed = tonnes(sum((d.tco2e_impact for d in drivers), Decimal("0")))
        absolute = tonnes(sum((abs(d.tco2e_impact) for d in drivers), Decimal("0")))
        significance = (absolute / dataset_base * HUNDRED).quantize(Decimal("0.0001"),
                                                                    rounding=ROUND_HALF_UP) \
            if dataset_base > 0 else Decimal("0")
        recalc_required = significance >= engine.significance_threshold_pct
        recalculated_total = tonnes(dataset_base + signed) if recalc_required else dataset_base
        target_base = target.base_year_tco2e
        if recalc_required and dataset_base > 0:
            target_base = tonnes(target.base_year_tco2e * recalculated_total / dataset_base)

        # ---- trajectory ---------------------------------------------------
        warnings: list[str] = []
        years = list(range(engine.reporting_year, target.target_year + 1))
        if len(years) > settings.max_trajectory_years:
            years = years[:settings.max_trajectory_years]
            warnings.append(f"Trajectory truncated to {settings.max_trajectory_years} years.")
        trajectory: list[TrajectoryRow] = []
        for year in years:
            grown = tonnes(current * (Decimal("1") + engine.growth_rate) ** (year - engine.reporting_year))
            abated = tonnes(sum((abatement_in_year(iv, year) for iv in req.interventions
                                 if iv.scope in scopes), Decimal("0")))
            after = tonnes(max(Decimal("0"), grown - abated))
            allowed = allowed_in_year(target_base, target.annual_linear_reduction_rate,
                                      target.base_year, year)
            row = TrajectoryRow(year=year, target_allowed_tco2e=allowed, projected_before_plan_tco2e=grown,
                                plan_abatement_tco2e=abated, projected_after_plan_tco2e=after,
                                gap_tco2e=tonnes(after - allowed), on_track=after <= allowed)
            if target.target_type == "INTENSITY" and target.base_year_denominator:
                production = engine.production * (Decimal("1") + engine.growth_rate) ** (year - engine.reporting_year)
                base_intensity = target_base / target.base_year_denominator
                factor = Decimal("1") - target.annual_linear_reduction_rate * Decimal(year - target.base_year)
                row.target_allowed_intensity = (base_intensity * max(factor, Decimal("0"))).quantize(
                    Decimal("0.000001"), rounding=ROUND_HALF_UP)
                row.projected_intensity = (after / production).quantize(Decimal("0.000001"),
                                                                        rounding=ROUND_HALF_UP)
            trajectory.append(row)

        # ---- marginal abatement cost curve --------------------------------
        curve_rows: list[AbatementCurveRow] = []
        for iv in req.interventions:
            crf = capital_recovery_factor(req.discount_rate, iv.lifetime_years)
            annualised = money(iv.capex * crf)
            annual_cost = money(annualised + iv.opex_per_year)
            cost_per_tonne = (annual_cost / iv.annual_abatement_tco2e).quantize(Decimal("0.01"),
                                                                                rounding=ROUND_HALF_UP)
            curve_rows.append(AbatementCurveRow(
                rank=0, intervention_id=iv.intervention_id, name=iv.name, scope=iv.scope,
                category=iv.category, annual_abatement_tco2e=tonnes(iv.annual_abatement_tco2e),
                capex=money(iv.capex), capital_recovery_factor=crf, annualised_capex=annualised,
                opex_per_year=money(iv.opex_per_year), annual_cost=annual_cost,
                cost_per_tonne=cost_per_tonne, cumulative_abatement_tco2e=Decimal("0.000000"),
                cumulative_annual_cost=Decimal("0.00")))
        curve_rows.sort(key=lambda r: (r.cost_per_tonne, r.intervention_id))
        cumulative_t = Decimal("0")
        cumulative_c = Decimal("0")
        for index, row in enumerate(curve_rows, start=1):
            cumulative_t += row.annual_abatement_tco2e
            cumulative_c += row.annual_cost
            row.rank = index
            row.cumulative_abatement_tco2e = tonnes(cumulative_t)
            row.cumulative_annual_cost = money(cumulative_c)

        # ---- target year and net zero -------------------------------------
        final = trajectory[-1]
        achieved = final.projected_after_plan_tco2e <= final.target_allowed_tco2e
        net_zero = next((t for t in engine.targets.values() if t.target_type == "NET_ZERO"), None)
        nz_year = net_zero.target_year if net_zero else target.target_year
        nz_grown = tonnes(current * (Decimal("1") + engine.growth_rate) ** max(0, nz_year - engine.reporting_year))
        nz_abated = tonnes(sum((abatement_in_year(iv, nz_year) for iv in req.interventions
                                if iv.scope in scopes), Decimal("0")))
        residual = tonnes(max(Decimal("0"), nz_grown - nz_abated))
        limit_pct = net_zero.residual_limit_pct if net_zero and net_zero.residual_limit_pct is not None \
            else Decimal("10")
        residual_limit = tonnes(target_base * limit_pct / HUNDRED)
        if residual > residual_limit:
            warnings.append("Residual emissions at the net-zero year exceed the 10 % limit of the Corporate "
                            "Net-Zero Standard; more abatement is required before neutralisation.")

        # ---- Scope 2 market claim -----------------------------------------
        used_kwh: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
        for line in inv.lines:
            for app_ in line.instruments_applied:
                if app_.accepted:
                    used_kwh[app_.instrument_id] += app_.applied_mwh
        existing = [line.activity_id for line in inv.lines
                    if {IssueCode.REC_VINTAGE_MISMATCH, IssueCode.MARKET_BOUNDARY_MISMATCH,
                        IssueCode.INSTRUMENT_OVER_ALLOCATED}.intersection(line.issues)]
        checks: list[InstrumentCheck] = []
        for iv in req.interventions:
            if not iv.market_instrument_id or iv.instrument_volume_mwh is None:
                continue
            inst = engine.instruments[iv.market_instrument_id]
            available = Decimal(inst.volume_mwh) - used_kwh.get(inst.instrument_id, Decimal("0"))
            site_country = engine.sites[iv.site_id].country if iv.site_id else None
            vintage_ok = inst.vintage_year == iv.start_date.year
            market_ok = site_country is None or inst.market == site_country
            volume_ok = iv.instrument_volume_mwh <= available
            reasons = []
            if not vintage_ok:
                reasons.append(f"vintage {inst.vintage_year} does not match the claim year {iv.start_date.year}")
            if not market_ok:
                reasons.append(f"market {inst.market} is outside the consuming market {site_country}")
            if not volume_ok:
                reasons.append(f"only {available} MWh of this instrument is unallocated")
            checks.append(InstrumentCheck(
                intervention_id=iv.intervention_id, instrument_id=inst.instrument_id,
                requested_mwh=iv.instrument_volume_mwh,
                available_mwh=available.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP),
                vintage_ok=vintage_ok, market_ok=market_ok, volume_ok=volume_ok,
                message="Instrument satisfies the Scope 2 Guidance criteria."
                if not reasons else "; ".join(reasons)))
        claim_valid = not existing and all(c.vintage_ok and c.market_ok and c.volume_ok for c in checks)

        plan_id = f"PLAN-{uuid.uuid5(uuid.NAMESPACE_URL, str(req.request_id)).hex[:10].upper()}"
        total_abatement = tonnes(sum((iv.annual_abatement_tco2e for iv in req.interventions), Decimal("0")))
        response = TargetEvaluateResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode, plan_id=plan_id,
            committed=req.mode == "COMMIT", evaluated_at=utcnow(), reporting_year=engine.reporting_year,
            consolidation_approach=approach, gwp_set=gwp_key,
            target={"target_id": target.target_id, "name": target.name, "target_type": target.target_type,
                    "scopes": target.scopes, "scope2_basis": target.scope2_basis,
                    "base_year": target.base_year, "target_year": target.target_year,
                    "annual_linear_reduction_rate": str(target.annual_linear_reduction_rate),
                    "ambition": target.ambition, "validation": target.validation,
                    "base_year_tco2e": str(target.base_year_tco2e),
                    "applied_base_year_tco2e": str(target_base)},
            current_tco2e=current,
            base_year={"year": target.base_year, "dataset_total_tco2e": str(dataset_base),
                       "signed_impact_tco2e": str(signed), "absolute_impact_tco2e": str(absolute),
                       "significance_pct": str(significance),
                       "significance_threshold_pct": str(engine.significance_threshold_pct),
                       "recalculation_required": recalc_required,
                       "recalculated_total_tco2e": str(recalculated_total),
                       "policy": engine.base_year_section["recalculation_policy"]},
            recalculation_drivers=drivers, trajectory=trajectory, abatement_curve=curve_rows,
            target_year_outcome={"year": final.year, "allowed_tco2e": str(final.target_allowed_tco2e),
                                 "projected_tco2e": str(final.projected_after_plan_tco2e),
                                 "gap_tco2e": str(final.gap_tco2e),
                                 "gap_pct_of_allowed": str((final.gap_tco2e / final.target_allowed_tco2e
                                                            * HUNDRED).quantize(Decimal("0.01"),
                                                                                rounding=ROUND_HALF_UP))
                                 if final.target_allowed_tco2e > 0 else "0.00",
                                 "target_achieved": achieved},
            net_zero_outcome={"year": nz_year, "projected_before_plan_tco2e": str(nz_grown),
                              "plan_abatement_tco2e": str(nz_abated), "residual_tco2e": str(residual),
                              "residual_limit_pct": str(limit_pct),
                              "residual_limit_tco2e": str(residual_limit),
                              "within_residual_limit": residual <= residual_limit,
                              "removals_required_tco2e": str(residual)},
            scope2_market_claim={"valid": claim_valid,
                                 "existing_violation_lines": len(existing),
                                 "existing_violation_examples": existing[:10],
                                 "rule": "GHG Protocol Scope 2 Guidance quality criteria: same reporting "
                                         "period vintage, same market boundary, retired once only."},
            instrument_checks=checks,
            totals={"interventions": len(req.interventions),
                    "total_capex": str(money(sum((iv.capex for iv in req.interventions), Decimal("0")))),
                    "total_opex_per_year": str(money(sum((iv.opex_per_year for iv in req.interventions),
                                                         Decimal("0")))),
                    "total_annual_abatement_tco2e": str(total_abatement),
                    "total_annual_cost": str(money(sum((r.annual_cost for r in curve_rows), Decimal("0")))),
                    "weighted_average_cost_per_tonne":
                        str((sum((r.annual_cost for r in curve_rows), Decimal("0")) / total_abatement)
                            .quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) if total_abatement > 0
                        else "0.00"},
            warnings=warnings)
        if req.mode == "COMMIT":
            engine.adopted_plan = {
                "plan_id": plan_id, "plan_name": req.plan_name, "target_id": target.target_id,
                "interventions": len(req.interventions),
                "annual_abatement_tco2e": str(total_abatement),
                "committed_at": utcnow().isoformat(), "actor": actor, "request_id": str(req.request_id)}
            if recalc_required:
                engine.recalculated_base = {
                    "base_year": target.base_year, "original_total_tco2e": str(dataset_base),
                    "recalculated_total_tco2e": str(recalculated_total),
                    "significance_pct": str(significance),
                    "drivers": [d.model_dump(mode="json") for d in drivers]}
            engine.version += 1
    state.idempotency.put(str(req.request_id), {"fingerprint": _fingerprint(req), "response": response})
    logger.info("target evaluate %s plan=%s target=%s mode=%s interventions=%d abatement=%s gap=%s actor=%s",
                req.request_id, plan_id, target.target_id, req.mode, len(req.interventions),
                total_abatement, final.gap_tco2e, actor)
    return response


def _fingerprint(req: TargetEvaluateRequest) -> str:
    body = req.model_dump(mode="json", exclude={"request_id"})
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
