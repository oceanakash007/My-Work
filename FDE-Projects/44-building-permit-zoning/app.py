"""
app.py -- Building Permit Zoning & Plan Review
==============================================

FastAPI + Pydantic v2 plan-review service for a fictional municipality's building
department. It reviews every permit application in the queue against the zoning
ordinance and the adopted building code, and it records the decision.

* **Zoning envelope.** Minimum lot area and width, front, side, rear and
  street-side setbacks, maximum lot coverage, floor area ratio
  (``FAR = gross floor area / net lot area``), maximum height in feet and in
  stories, and the daylight plane (sky-exposure plane) that buys additional side
  setback for every foot above the plane's start height. Corner lots take a
  street-side setback instead of one interior side, through lots front on both
  streets, and a flag lot's pole area is excluded from the net lot area.

* **Overlays.** Historic, flood, airport-approach and coastal overlays sit on top
  of the base zone; where both speak to a standard the **more restrictive
  governs**. The airport overlay applies the 14 CFR 77.19 approach surface at the
  published slope, and the coastal overlay a shoreline setback.

* **Legal nonconformity.** A structure built before the ordinance may be
  continued even though it no longer meets the standards, but an expansion beyond
  the ordinance's threshold forfeits that protection and the whole structure must
  comply. In the special flood hazard area the **50 per cent rule** of
  44 CFR 59.1 and 60.3 applies: when the cost of the improvement, cumulated with
  improvements over the look-back period, reaches half the market value of the
  structure, the structure must be elevated to the base flood elevation plus the
  local freeboard.

* **Parking and loading.** Stalls per dwelling unit by bedroom count plus guest
  parking, stalls per 1,000 square feet by use, shared parking across uses with
  non-overlapping peaks, a transit-proximity reduction, bicycle spaces and
  loading berths. Accessible stalls follow the 2010 ADA Standards table 208.2
  with the one-in-six van ratio of 208.2.4.

* **Occupancy, egress and fire.** Occupant load from the IBC table 1004.5
  area-per-occupant factors, exits required by IBC 1006.3, egress capacity at the
  IBC 1005.3 factors (0.3 and 0.2 inches per occupant, relaxed to 0.2 and 0.15 in
  a sprinklered building with voice evacuation) against the absolute minimum
  widths, common path of travel, dead-end corridors, and the IBC 903.2 automatic
  sprinkler thresholds.

* **Process.** Required documents and review disciplines are derived from the
  facts of the application, and the statutory review clock is tolled while a
  request for information is outstanding. Fees come from a marginal valuation
  bracket table plus plan review, impact fees and the state surcharge, all in
  ``Decimal``.

Endpoints
---------
GET  /api/v1/permits/review     Zoning and code review of every application, with findings.
POST /api/v1/permits/decision   Issue, condition, deny or refer an application (PREVIEW/ISSUE).
GET  /health                    Liveness and readiness.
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
from datetime import date, datetime, timedelta, timezone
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
DEV_API_KEY = "dev-permit-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``PERMIT_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="PERMIT_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set PERMIT_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Building Permit Zoning & Plan Review"
    dataset_path: Path = BASE_DIR / "permit_applications.json"
    dimension_tolerance_ft: float = Field(default=0.05, gt=0, le=1)
    area_tolerance_sf: float = Field(default=0.5, ge=0, le=50)
    ratio_tolerance: float = Field(default=1e-9, gt=0, le=0.01)
    max_conditions: int = Field(default=40, ge=1, le=200)
    max_waivers: int = Field(default=20, ge=1, le=100)


settings = Settings()
logger = configure_logging("permit")

# --------------------------------------------------------------------------- #
# Finding catalogue                                                           #
# --------------------------------------------------------------------------- #
VIOLATION = "VIOLATION"
CONDITION = "CONDITION"
PROCESS = "PROCESS"

FINDINGS: dict[str, tuple[str, str, str]] = {
    "LOT_AREA_DEFICIENT": (VIOLATION, "Net lot area below the district minimum", "Zoning ordinance, bulk table"),
    "LOT_WIDTH_DEFICIENT": (VIOLATION, "Lot width below the district minimum", "Zoning ordinance, bulk table"),
    "FRONT_SETBACK_ENCROACHMENT": (VIOLATION, "Front setback below the required dimension",
                                   "Zoning ordinance, yard requirements"),
    "SIDE_SETBACK_ENCROACHMENT": (VIOLATION, "Side setback below the required dimension",
                                  "Zoning ordinance, yard requirements"),
    "REAR_SETBACK_ENCROACHMENT": (VIOLATION, "Rear setback below the required dimension",
                                  "Zoning ordinance, yard requirements"),
    "STREET_SIDE_SETBACK_ENCROACHMENT": (VIOLATION, "Street-side setback below the required dimension",
                                         "Zoning ordinance, corner lot yards"),
    "DAYLIGHT_PLANE_ENCROACHMENT": (VIOLATION, "Side wall penetrates the daylight plane",
                                    "Zoning ordinance, daylight plane"),
    "LOT_COVERAGE_EXCEEDED": (VIOLATION, "Building footprint exceeds the maximum lot coverage",
                              "Zoning ordinance, bulk table"),
    "FAR_EXCEEDED": (VIOLATION, "Gross floor area exceeds the maximum floor area ratio",
                     "Zoning ordinance, bulk table"),
    "HEIGHT_EXCEEDED": (VIOLATION, "Building height exceeds the maximum", "Zoning ordinance, bulk table"),
    "STORIES_EXCEEDED": (VIOLATION, "Story count exceeds the maximum", "Zoning ordinance, bulk table"),
    "AIRPORT_HEIGHT_EXCEEDED": (VIOLATION, "Building penetrates the airport approach surface",
                                "14 CFR 77.19 approach surface"),
    "SHORELINE_SETBACK_DEFICIENT": (VIOLATION, "Structure is inside the coastal construction setback",
                                    "Coastal zone management consistency"),
    "USE_PROHIBITED": (VIOLATION, "The proposed use is not allowed in this district",
                       "Zoning ordinance, use table"),
    "CONDITIONAL_USE_REQUIRED": (CONDITION, "The proposed use needs a conditional use permit",
                                 "Zoning ordinance, use table"),
    "NONCONFORMING_EXPANSION_EXCEEDED": (VIOLATION,
                                         "Expansion of a legal nonconforming structure exceeds the threshold",
                                         "Zoning ordinance, nonconformities"),
    "SUBSTANTIAL_IMPROVEMENT_TRIGGERED": (CONDITION, "Work is a substantial improvement in the flood hazard area",
                                          "44 CFR 59.1 and 60.3"),
    "FLOOD_ELEVATION_DEFICIENT": (VIOLATION, "Lowest floor is below base flood elevation plus freeboard",
                                  "44 CFR 60.3 and the local floodplain ordinance"),
    "PARKING_SHORTFALL": (VIOLATION, "Fewer parking stalls than required", "Zoning ordinance, off-street parking"),
    "ACCESSIBLE_PARKING_SHORTFALL": (VIOLATION, "Fewer accessible stalls than required",
                                     "2010 ADA Standards 208.2"),
    "VAN_ACCESSIBLE_SHORTFALL": (VIOLATION, "Fewer van-accessible stalls than required",
                                 "2010 ADA Standards 208.2.4"),
    "BICYCLE_PARKING_SHORTFALL": (VIOLATION, "Fewer bicycle spaces than required",
                                  "Zoning ordinance, bicycle parking"),
    "LOADING_BERTH_SHORTFALL": (VIOLATION, "Fewer loading berths than required",
                                "Zoning ordinance, off-street loading"),
    "EXITS_INSUFFICIENT": (VIOLATION, "Fewer exits than the occupant load requires", "IBC 1006.3"),
    "EGRESS_WIDTH_DEFICIENT": (VIOLATION, "Egress component narrower than the required capacity",
                               "IBC 1005.3 and 1011.2"),
    "COMMON_PATH_EXCEEDED": (VIOLATION, "Common path of egress travel exceeds the limit", "IBC 1006.2.1"),
    "DEAD_END_EXCEEDED": (VIOLATION, "Dead-end corridor exceeds the limit", "IBC 1020.4"),
    "SPRINKLER_REQUIRED": (VIOLATION, "An automatic sprinkler system is required and not proposed",
                           "IBC 903.2"),
    "HISTORIC_REVIEW_REQUIRED": (CONDITION, "A certificate of appropriateness is required",
                                 "Historic preservation ordinance"),
    "APPLICATION_INCOMPLETE": (PROCESS, "Required submittal documents are missing",
                               "Administrative completeness review"),
    "DISCIPLINE_REVIEW_OUTSTANDING": (PROCESS, "A required discipline has not cleared the application",
                                      "Departmental routing"),
    "SHOT_CLOCK_EXPIRED": (PROCESS, "The statutory review period has run out",
                           "State permit processing act"),
}

RECOMMENDATIONS = ("APPROVE", "APPROVE_WITH_CONDITIONS", "REFER_TO_HEARING", "INCOMPLETE",
                   "CORRECTIONS_REQUIRED", "DENY")
# Worst outcome wins; the index is the precedence.
RECOMMENDATION_RANK = {name: index for index, name in enumerate(RECOMMENDATIONS)}
UNWAIVABLE = frozenset({"USE_PROHIBITED"})


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Jurisdiction(StrictModel):
    name: str
    state: str
    ordinance_effective_year: int = Field(ge=1900, le=2100)
    building_code_edition: str
    nonconforming_expansion_threshold_pct: float = Field(gt=0, le=100)
    substantial_improvement_ratio: float = Field(gt=0, le=1)
    flood_freeboard_ft: float = Field(ge=0, le=20)
    statutory_review_days: dict[str, int]
    shot_clock_at_risk_days: int = Field(ge=0, le=90)
    appeal_period_days: int = Field(ge=0, le=365)
    permit_expiration_days: int = Field(ge=1, le=3650)
    structural_review_valuation: Decimal = Field(ge=0)
    impervious_review_threshold_sf: int = Field(ge=0)
    airport_approach_slope_ratio: float = Field(gt=0, le=1000)
    review_disciplines: list[str] = Field(min_length=1)
    as_of_date: date


class ZoningDistrict(StrictModel):
    zone_code: str = Field(pattern=r"^[A-Z]{1,3}-\d$")
    name: str
    min_lot_area_sf: int = Field(ge=0)
    min_lot_width_ft: float = Field(ge=0)
    front_setback_ft: float = Field(ge=0)
    side_setback_ft: float = Field(ge=0)
    rear_setback_ft: float = Field(ge=0)
    street_side_setback_ft: float = Field(ge=0)
    max_lot_coverage_pct: float = Field(gt=0, le=100)
    max_far: float = Field(gt=0, le=30)
    max_height_ft: float = Field(gt=0, le=1000)
    max_stories: int = Field(ge=1, le=100)
    daylight_plane_start_ft: float = Field(ge=0, le=200)
    daylight_plane_slope: float = Field(ge=0, le=5)
    use_table: dict[str, Literal["PERMITTED", "CONDITIONAL", "ACCESSORY"]]


class OverlayDistrict(StrictModel):
    overlay_code: str
    name: str
    authority: str
    max_height_ft: float | None = Field(default=None, gt=0)
    max_stories: int | None = Field(default=None, ge=1)
    max_lot_coverage_pct: float | None = Field(default=None, gt=0, le=100)
    max_far: float | None = Field(default=None, gt=0)
    added_front_setback_ft: float | None = Field(default=None, ge=0)
    min_shoreline_setback_ft: float | None = Field(default=None, ge=0)
    review_work_types: list[str]
    required_documents: list[str]
    discipline: str


class UseClass(StrictModel):
    use_class: str
    name: str
    occupancy_group: str
    occupant_load_factor: float = Field(gt=0)
    occupant_load_basis: Literal["GROSS", "NET"]
    parking_per_1000_sf: float | None = Field(default=None, ge=0)
    shared_parking_group: str
    residential: bool
    accessory_only: bool


class AdaRow(StrictModel):
    up_to_total_stalls: int = Field(gt=0)
    accessible_required: int = Field(ge=0)


class ParkingStandards(StrictModel):
    residential_stalls_by_bedrooms: dict[str, float]
    guest_stalls_per_unit: float = Field(ge=0)
    guest_minimum_units: int = Field(ge=0)
    ada_accessible_table_208_2: list[AdaRow] = Field(min_length=1)
    ada_percentage_above_500: float = Field(gt=0, le=100)
    ada_van_ratio: int = Field(ge=1)
    bicycle_per_dwelling_unit: float = Field(ge=0)
    bicycle_per_1000_sf_nonresidential: float = Field(ge=0)
    bicycle_minimum: int = Field(ge=0)
    loading_thresholds_sf: list[int] = Field(min_length=1)
    transit_proximity_ft: float = Field(ge=0)
    transit_reduction_pct: float = Field(ge=0, le=100)
    shared_parking_periods: list[str] = Field(min_length=1)
    shared_parking_peak_factors: dict[str, dict[str, float]]


class SprinklerRule(StrictModel):
    all: bool
    fire_area_sf: int | None = Field(default=None, gt=0)
    occupant_load: int | None = Field(default=None, gt=0)
    stories_above: int | None = Field(default=None, ge=1)
    combined_area_sf: int | None = Field(default=None, gt=0)


class GroupEgressRule(StrictModel):
    single_exit_max_occupants: int = Field(ge=1)
    common_path_ft: float = Field(gt=0)
    common_path_sprinklered_ft: float = Field(gt=0)
    dead_end_ft: float = Field(gt=0)
    dead_end_sprinklered_ft: float = Field(gt=0)
    sprinkler: SprinklerRule


class EgressStandards(StrictModel):
    net_area_factor: float = Field(gt=0, le=1)
    capacity_factor_stairway_in_per_occupant: float = Field(gt=0)
    capacity_factor_other_in_per_occupant: float = Field(gt=0)
    capacity_factor_stairway_sprinklered_in_per_occupant: float = Field(gt=0)
    capacity_factor_other_sprinklered_in_per_occupant: float = Field(gt=0)
    minimum_component_width_in: float = Field(gt=0)
    minimum_component_width_small_in: float = Field(gt=0)
    small_occupant_load: int = Field(ge=1)
    by_occupancy_group: dict[str, GroupEgressRule]


class FeeBracket(StrictModel):
    lower: Decimal = Field(ge=0)
    upper: Decimal | None = Field(default=None, gt=0)
    base_fee: Decimal = Field(ge=0)
    rate_per_1000: Decimal = Field(ge=0)


class FeeSchedule(StrictModel):
    currency: str
    brackets: list[FeeBracket] = Field(min_length=1)
    plan_review_pct: float = Field(ge=0, le=200)
    impact_fee_per_dwelling_unit: dict[str, Decimal]
    impact_fee_per_1000_sf_nonresidential: dict[str, Decimal]
    state_surcharge_pct: float = Field(ge=0, le=100)
    state_surcharge_minimum: Decimal = Field(ge=0)


class DocumentCatalogEntry(StrictModel):
    document_code: str
    name: str


class SiteInfo(StrictModel):
    lot_area_sf: int = Field(gt=0)
    lot_width_ft: float = Field(gt=0)
    lot_depth_ft: float = Field(gt=0)
    lot_type: Literal["INTERIOR", "CORNER", "THROUGH", "FLAG"]
    flag_pole_area_sf: int = Field(ge=0)
    street_frontage_ft: float = Field(ge=0)
    distance_to_runway_end_ft: int | None = Field(default=None, ge=0)
    distance_to_shoreline_ft: float | None = Field(default=None, ge=0)
    transit_stop_distance_ft: int | None = Field(default=None, ge=0)


class ExistingStructure(StrictModel):
    year_built: int = Field(ge=1700, le=2100)
    gross_floor_area_sf: int = Field(ge=0)
    footprint_sf: int = Field(ge=0)
    height_ft: float = Field(ge=0)
    stories: int = Field(ge=0)
    front_setback_ft: float = Field(ge=0)
    side_setback_ft: float = Field(ge=0)
    rear_setback_ft: float = Field(ge=0)
    street_side_setback_ft: float = Field(ge=0)
    to_be_demolished: bool
    market_value: Decimal = Field(gt=0)
    prior_improvements_5yr_value: Decimal = Field(ge=0)


class DwellingUnitGroup(StrictModel):
    bedrooms: int = Field(ge=0, le=12)
    units: int = Field(gt=0)


class FloorPlan(StrictModel):
    level: int = Field(ge=1)
    use_class: str
    floor_area_sf: int = Field(ge=0)
    exits_provided: int = Field(ge=0)
    stairway_width_inches: float = Field(ge=0)
    other_egress_width_inches: float = Field(ge=0)
    common_path_of_travel_ft: float = Field(ge=0)
    dead_end_corridor_ft: float = Field(ge=0)
    occupant_load_declared: int = Field(ge=0)


class Proposal(StrictModel):
    gross_floor_area_sf: int = Field(ge=0)
    footprint_sf: int = Field(ge=0)
    height_ft: float = Field(ge=0)
    stories: int = Field(ge=0)
    front_setback_ft: float = Field(ge=0)
    side_setback_ft: float = Field(ge=0)
    rear_setback_ft: float = Field(ge=0)
    street_side_setback_ft: float = Field(ge=0)
    impervious_area_sf: int = Field(ge=0)
    impervious_increase_sf: int = Field(ge=0)
    construction_valuation: Decimal = Field(gt=0)
    dwelling_units: list[DwellingUnitGroup]
    floors: list[FloorPlan]
    sprinkler_system_proposed: bool
    fire_alarm_voice_evacuation: bool
    parking_stalls_proposed: int = Field(ge=0)
    accessible_stalls_proposed: int = Field(ge=0)
    van_accessible_stalls_proposed: int = Field(ge=0)
    bicycle_spaces_proposed: int = Field(ge=0)
    loading_berths_proposed: int = Field(ge=0)
    shared_parking_requested: bool


class FloodInfo(StrictModel):
    in_sfha: bool
    flood_zone: str
    base_flood_elevation_ft: float | None = None
    lowest_floor_elevation_proposed_ft: float | None = None
    existing_lowest_floor_elevation_ft: float | None = None


class RequestForInformation(StrictModel):
    rfi_id: str
    issued_date: date
    responded_date: date | None = None
    subject: str


class PermitApplication(StrictModel):
    application_id: str = Field(pattern=r"^APP-\d{4}-\d{5}$")
    parcel_id: str
    site_address: str
    received_date: date
    applicant_type: str
    applicant_name: str
    status: Literal["RECEIVED", "UNDER_REVIEW", "RFI_ISSUED", "RESUBMITTED"]
    work_type: Literal["NEW_CONSTRUCTION", "ADDITION", "ALTERATION", "CHANGE_OF_USE",
                       "DEMOLITION", "ACCESSORY_STRUCTURE"]
    primary_use_class: str
    zone_code: str
    overlays: list[str]
    site: SiteInfo
    existing_structure: ExistingStructure | None = None
    proposal: Proposal
    flood: FloodInfo
    submitted_documents: list[str]
    review_disciplines_cleared: list[str]
    rfi_log: list[RequestForInformation]
    synthetic_scenario: str
    synthetic_expected_findings: list[str]


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class Finding(BaseModel):
    code: str
    severity: str
    title: str
    citation: str
    detail: str
    required: str | None = None
    proposed: str | None = None
    deficiency: str | None = None
    floor_level: int | None = None


class DimensionCheck(BaseModel):
    standard: str
    required: float
    proposed: float
    units: str
    compliant: bool
    governed_by: str


class EnvelopeView(BaseModel):
    net_lot_area_sf: int
    required_setbacks_ft: dict[str, float]
    daylight_plane_required_side_ft: float
    lot_coverage_pct: float
    floor_area_ratio: float
    checks: list[DimensionCheck]


class ParkingView(BaseModel):
    demand_by_group: dict[str, float]
    base_stalls_required: int
    shared_parking_applied: bool
    shared_period_demand: dict[str, float]
    shared_stalls_required: int
    transit_reduction_stalls: int
    stalls_required: int
    stalls_proposed: int
    accessible_required: int
    accessible_proposed: int
    van_accessible_required: int
    van_accessible_proposed: int
    bicycle_required: int
    bicycle_proposed: int
    loading_required: int
    loading_proposed: int


class FloorEgressView(BaseModel):
    level: int
    use_class: str
    occupancy_group: str
    floor_area_sf: int
    occupant_load: int
    occupant_load_declared: int
    exits_required: int
    exits_provided: int
    stairway_width_required_in: float
    stairway_width_proposed_in: float
    other_width_required_in: float
    other_width_proposed_in: float
    common_path_limit_ft: float
    common_path_proposed_ft: float
    dead_end_limit_ft: float
    dead_end_proposed_ft: float


class EgressView(BaseModel):
    building_occupant_load: int
    sprinkler_required: bool
    sprinkler_reasons: list[str]
    sprinkler_proposed: bool
    capacity_factor_stairway_in_per_occupant: float
    capacity_factor_other_in_per_occupant: float
    floors: list[FloorEgressView]


class NonconformityView(BaseModel):
    is_legal_nonconforming: bool
    year_built: int | None
    ordinance_effective_year: int
    nonconforming_dimensions: list[str]
    expansion_pct: float | None
    expansion_threshold_pct: float
    protection_retained: bool


class FloodView(BaseModel):
    in_sfha: bool
    flood_zone: str
    base_flood_elevation_ft: float | None
    freeboard_ft: float
    required_lowest_floor_ft: float | None
    proposed_lowest_floor_ft: float | None
    improvement_cost: Decimal
    market_value: Decimal | None
    improvement_ratio: float | None
    substantial_improvement: bool
    rule: str


class FeeView(BaseModel):
    valuation: Decimal
    bracket_lower: Decimal
    bracket_base_fee: Decimal
    bracket_rate_per_1000: Decimal
    building_permit_fee: Decimal
    plan_review_fee: Decimal
    impact_fees: dict[str, Decimal]
    impact_fee_total: Decimal
    state_surcharge: Decimal
    total_due: Decimal


class ClockView(BaseModel):
    received_date: date
    as_of_date: date
    statutory_days: int
    elapsed_days: int
    tolled_days: int
    net_review_days: int
    days_remaining: int
    open_rfis: int
    status: Literal["ON_TRACK", "AT_RISK", "EXPIRED"]


class CompletenessView(BaseModel):
    required_documents: list[str]
    missing_documents: list[str]
    extra_documents: list[str]
    required_disciplines: list[str]
    outstanding_disciplines: list[str]
    complete: bool


class ReviewRow(BaseModel):
    application_id: str
    parcel_id: str
    site_address: str
    applicant_type: str
    applicant_name: str
    status: str
    work_type: str
    zone_code: str
    zone_name: str
    overlays: list[str]
    primary_use_class: str
    use_permission: str
    recommendation: str
    decided: bool
    decision: str | None
    violation_count: int
    condition_count: int
    process_count: int
    findings: list[Finding]
    envelope: EnvelopeView
    parking: ParkingView
    egress: EgressView
    nonconformity: NonconformityView
    flood: FloodView
    fees: FeeView
    clock: ClockView
    completeness: CompletenessView


class ReviewPage(BaseModel):
    as_of_date: date
    jurisdiction: str
    building_code_edition: str
    data: list[ReviewRow]
    pagination: PageMeta
    summary: dict[str, Any]


class ConditionInput(StrictModel):
    code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{2,39}$")
    text: str = Field(min_length=3, max_length=400)


class WaiverInput(StrictModel):
    finding_code: str = Field(pattern=r"^[A-Z][A-Z0-9_]{2,47}$")
    instrument: Literal["VARIANCE", "ADMINISTRATIVE_ADJUSTMENT", "CONDITIONAL_USE_PERMIT",
                        "CERTIFICATE_OF_APPROPRIATENESS", "ALTERNATIVE_MEANS_AND_METHODS"]
    reference: str = Field(min_length=3, max_length=60)
    granted_date: date
    note: str | None = Field(default=None, max_length=300)


class DecisionRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PREVIEW", "ISSUE"] = "PREVIEW"
    application_id: str = Field(pattern=r"^APP-\d{4}-\d{5}$")
    action: Literal["ISSUE_PERMIT", "ISSUE_WITH_CONDITIONS", "DENY", "REFER_TO_HEARING",
                    "REQUEST_INFORMATION"]
    reviewer: str = Field(min_length=2, max_length=80)
    conditions: list[ConditionInput] = Field(default_factory=list, max_length=200)
    waivers: list[WaiverInput] = Field(default_factory=list, max_length=100)
    rfi_subject: str | None = Field(default=None, max_length=200)
    fee_paid: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=2)
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "DecisionRequest":
        if self.action == "ISSUE_WITH_CONDITIONS" and not self.conditions:
            raise ValueError("ISSUE_WITH_CONDITIONS requires at least one condition")
        if self.action == "REQUEST_INFORMATION" and not self.rfi_subject:
            raise ValueError("REQUEST_INFORMATION requires an rfi_subject")
        codes = [c.code for c in self.conditions]
        if len(set(codes)) != len(codes):
            raise ValueError("condition codes must be unique")
        waived = [w.finding_code for w in self.waivers]
        if len(set(waived)) != len(waived):
            raise ValueError("a finding may be waived only once")
        return self


class WaiverResult(BaseModel):
    finding_code: str
    instrument: str
    reference: str
    accepted: bool
    message: str


class DecisionResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    application_id: str
    action: str
    reviewer: str
    decided_at: datetime
    permit_number: str | None
    recommendation_before_waivers: str
    recommendation_after_waivers: str
    outstanding_violations: list[str]
    waivers: list[WaiverResult]
    conditions: list[ConditionInput]
    standard_conditions: list[ConditionInput]
    fees: FeeView
    fee_paid: Decimal
    fee_balance: Decimal
    expires_on: date | None
    appeal_deadline: date
    clock: ClockView
    warnings: list[str]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
def ceil_round(value: float) -> int:
    """Ceiling with a nudge, so 2.0000000001 from float arithmetic is still 2."""
    return max(0, math.ceil(round(value, 6)))


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.jurisdiction = Jurisdiction.model_validate(raw["jurisdiction"])
        self.zones = {z.zone_code: z for z in parse_rows(ZoningDistrict, raw, "zoning_districts")}
        self.overlays = {o.overlay_code: o for o in parse_rows(OverlayDistrict, raw, "overlay_districts")}
        self.uses = {u.use_class: u for u in parse_rows(UseClass, raw, "use_classes")}
        self.parking = ParkingStandards.model_validate(raw["parking_standards"])
        self.egress = EgressStandards.model_validate(raw["egress_standards"])
        self.fees = FeeSchedule.model_validate(raw["fee_schedule"])
        self.documents = {d.document_code: d for d in parse_rows(DocumentCatalogEntry, raw,
                                                                 "document_catalog")}
        self.applications = {a.application_id: a
                             for a in parse_rows(PermitApplication, raw, "permit_applications")}
        self.as_of = self.jurisdiction.as_of_date
        self.lock = threading.RLock()
        self.decisions: dict[str, dict[str, Any]] = {}
        self.version = 0
        self._cache: dict[tuple[str, int], ReviewRow] = {}
        for app_row in self.applications.values():
            if app_row.zone_code not in self.zones:
                raise ValueError(f"{app_row.application_id}: unknown zone {app_row.zone_code}")
            if app_row.primary_use_class not in self.uses:
                raise ValueError(f"{app_row.application_id}: unknown use {app_row.primary_use_class}")
            for code in app_row.overlays:
                if code not in self.overlays:
                    raise ValueError(f"{app_row.application_id}: unknown overlay {code}")

    # ------------------------------------------------------------------ #
    # Zoning envelope                                                    #
    # ------------------------------------------------------------------ #
    def effective_standards(self, zone: ZoningDistrict, overlays: list[str]) -> dict[str, float]:
        """The more restrictive of the base zone and every overlay governs."""
        eff: dict[str, float] = {
            "max_height_ft": zone.max_height_ft, "max_stories": float(zone.max_stories),
            "max_lot_coverage_pct": zone.max_lot_coverage_pct, "max_far": zone.max_far,
            "front_setback_ft": zone.front_setback_ft, "side_setback_ft": zone.side_setback_ft,
            "rear_setback_ft": zone.rear_setback_ft, "street_side_setback_ft": zone.street_side_setback_ft}
        source = {key: "BASE_ZONE" for key in eff}
        for code in overlays:
            overlay = self.overlays[code]
            for key, value in (("max_height_ft", overlay.max_height_ft),
                               ("max_stories", None if overlay.max_stories is None
                                else float(overlay.max_stories)),
                               ("max_lot_coverage_pct", overlay.max_lot_coverage_pct),
                               ("max_far", overlay.max_far)):
                if value is not None and value < eff[key]:
                    eff[key] = value
                    source[key] = code
            if overlay.added_front_setback_ft:
                eff["front_setback_ft"] += overlay.added_front_setback_ft
                source["front_setback_ft"] = code
        eff["_source"] = source  # type: ignore[assignment]
        return eff

    @staticmethod
    def required_setbacks(eff: dict[str, Any], lot_type: str) -> dict[str, float]:
        """A corner lot takes a street-side yard; a through lot fronts on both streets."""
        front = eff["front_setback_ft"]
        side = eff["side_setback_ft"]
        rear = eff["rear_setback_ft"]
        street_side = eff["street_side_setback_ft"]
        if lot_type == "CORNER":
            return {"front_ft": front, "side_ft": side, "rear_ft": rear,
                    "street_side_ft": max(street_side, side)}
        if lot_type == "THROUGH":
            return {"front_ft": front, "side_ft": side, "rear_ft": front, "street_side_ft": 0.0}
        if lot_type == "FLAG":
            return {"front_ft": side, "side_ft": side, "rear_ft": rear, "street_side_ft": 0.0}
        return {"front_ft": front, "side_ft": side, "rear_ft": rear, "street_side_ft": 0.0}

    @staticmethod
    def daylight_plane(base_side: float, height_ft: float, start_ft: float, slope: float) -> float:
        """Every foot of wall above the plane's start height buys setback at the published slope."""
        return round(base_side + max(0.0, height_ft - start_ft) * slope, 2)

    # ------------------------------------------------------------------ #
    # Parking                                                            #
    # ------------------------------------------------------------------ #
    def ada_accessible_required(self, total_stalls: int) -> int:
        """2010 ADA Standards for Accessible Design, table 208.2."""
        if total_stalls <= 0:
            return 0
        for row in self.parking.ada_accessible_table_208_2:
            if total_stalls <= row.up_to_total_stalls:
                return row.accessible_required
        if total_stalls <= 1000:
            return ceil_round(total_stalls * self.parking.ada_percentage_above_500 / 100.0)
        return 20 + ceil_round((total_stalls - 1000) / 100.0)

    def van_required(self, accessible: int) -> int:
        """ADA 208.2.4: one in every six accessible spaces, or fraction thereof."""
        return ceil_round(accessible / self.parking.ada_van_ratio) if accessible > 0 else 0

    def parking_demand(self, units: list[DwellingUnitGroup],
                       nonres: list[FloorPlan]) -> dict[str, float]:
        groups: dict[str, float] = {}
        residential = 0.0
        total_units = 0
        table = self.parking.residential_stalls_by_bedrooms
        ceiling = max(int(k) for k in table)
        for entry in units:
            bedrooms = min(entry.bedrooms, ceiling)
            residential += entry.units * table[str(bedrooms)]
            total_units += entry.units
        if total_units >= self.parking.guest_minimum_units:
            residential += total_units * self.parking.guest_stalls_per_unit
        if residential > 0:
            groups["RESIDENTIAL"] = residential
        for floor in nonres:
            info = self.uses[floor.use_class]
            ratio = info.parking_per_1000_sf or 0.0
            groups[info.shared_parking_group] = groups.get(info.shared_parking_group, 0.0) \
                + floor.floor_area_sf / 1000.0 * ratio
        return groups

    def parking_required(self, app_row: PermitApplication) -> ParkingView:
        prop = app_row.proposal
        nonres = [f for f in prop.floors if not self.uses[f.use_class].residential]
        nonres_area = float(sum(f.floor_area_sf for f in nonres))
        total_units = sum(u.units for u in prop.dwelling_units)
        groups = self.parking_demand(prop.dwelling_units, nonres)
        base_demand = sum(groups[k] for k in sorted(groups))
        base_total = ceil_round(base_demand)
        shared_applied = False
        shared_total = base_total
        period_demand: dict[str, float] = {}
        peaks = self.parking.shared_parking_peak_factors
        if prop.shared_parking_requested and len([k for k in groups if groups[k] > 0]) >= 2:
            # Shared parking: the site needs only its worst single period, not the sum of peaks.
            for period in self.parking.shared_parking_periods:
                period_demand[period] = round(sum(groups[k] * peaks[k][period] for k in sorted(groups)), 6)
            candidate = ceil_round(max(period_demand.values()))
            if candidate < base_total:
                shared_applied = True
                shared_total = candidate
        reduction = 0
        distance = app_row.site.transit_stop_distance_ft
        if distance is not None and distance <= self.parking.transit_proximity_ft:
            reduction = int(math.floor(round(shared_total * self.parking.transit_reduction_pct / 100.0, 6)))
        required = max(0, shared_total - reduction)
        if base_demand > 0:
            required = max(required, 1)
        ada_applies = any(self.uses[f.use_class].occupancy_group != "R-3" for f in prop.floors)
        accessible_required = self.ada_accessible_required(prop.parking_stalls_proposed) if ada_applies else 0
        bicycle = 0
        if ada_applies or total_units >= 3:
            spaces = total_units * self.parking.bicycle_per_dwelling_unit \
                + nonres_area / 1000.0 * self.parking.bicycle_per_1000_sf_nonresidential
            bicycle = max(self.parking.bicycle_minimum, ceil_round(spaces)) if spaces > 0 else 0
        loading = sum(1 for threshold in self.parking.loading_thresholds_sf if nonres_area >= threshold)
        return ParkingView(
            demand_by_group={k: round(groups[k], 3) for k in sorted(groups)},
            base_stalls_required=base_total, shared_parking_applied=shared_applied,
            shared_period_demand=period_demand, shared_stalls_required=shared_total,
            transit_reduction_stalls=reduction, stalls_required=required,
            stalls_proposed=prop.parking_stalls_proposed,
            accessible_required=accessible_required,
            accessible_proposed=prop.accessible_stalls_proposed,
            van_accessible_required=self.van_required(accessible_required),
            van_accessible_proposed=prop.van_accessible_stalls_proposed,
            bicycle_required=bicycle, bicycle_proposed=prop.bicycle_spaces_proposed,
            loading_required=loading, loading_proposed=prop.loading_berths_proposed)

    # ------------------------------------------------------------------ #
    # Occupancy and egress                                               #
    # ------------------------------------------------------------------ #
    def occupant_load(self, area_sf: float, info: UseClass) -> int:
        """IBC table 1004.5: floor area divided by the occupant-load factor for the use."""
        area = area_sf * self.egress.net_area_factor if info.occupant_load_basis == "NET" else area_sf
        return max(1, ceil_round(area / info.occupant_load_factor))

    @staticmethod
    def exits_required(load: int, single_exit_max: int) -> int:
        """IBC 1006.3 with the single-exit allowance of 1006.3.3."""
        if load <= single_exit_max:
            return 1
        if load <= 500:
            return 2
        if load <= 1000:
            return 3
        return 4

    def width_factors(self, sprinklered: bool, voice_alarm: bool) -> tuple[float, float]:
        """IBC 1005.3.1 and 1005.3.2 capacity factors, in inches per occupant."""
        if sprinklered and voice_alarm:
            return (self.egress.capacity_factor_stairway_sprinklered_in_per_occupant,
                    self.egress.capacity_factor_other_sprinklered_in_per_occupant)
        return (self.egress.capacity_factor_stairway_in_per_occupant,
                self.egress.capacity_factor_other_in_per_occupant)

    def min_component_width(self, load: int) -> float:
        """IBC 1011.2 and 1020.3 absolute minimums, regardless of calculated capacity."""
        return self.egress.minimum_component_width_in if load >= self.egress.small_occupant_load \
            else self.egress.minimum_component_width_small_in

    def sprinkler_assessment(self, app_row: PermitApplication) -> tuple[bool, list[str]]:
        """IBC 903.2 thresholds by occupancy group, plus 903.2.11.3 for tall Group R buildings."""
        prop = app_row.proposal
        areas: dict[str, float] = {}
        loads: dict[str, int] = {}
        for floor in prop.floors:
            info = self.uses[floor.use_class]
            areas[info.occupancy_group] = areas.get(info.occupancy_group, 0.0) + floor.floor_area_sf
            loads[info.occupancy_group] = max(loads.get(info.occupancy_group, 0),
                                              self.occupant_load(floor.floor_area_sf, info))
        reasons: list[str] = []
        for group in sorted(areas):
            rule = self.egress.by_occupancy_group[group].sprinkler
            area = areas[group]
            if rule.all:
                reasons.append(f"IBC 903.2.8: Group {group} requires an automatic sprinkler system throughout")
                continue
            if rule.fire_area_sf is not None and area > rule.fire_area_sf:
                reasons.append(f"IBC 903.2: Group {group} fire area {int(area)} sf exceeds "
                               f"{rule.fire_area_sf} sf")
            if rule.occupant_load is not None and loads.get(group, 0) >= rule.occupant_load:
                reasons.append(f"IBC 903.2: Group {group} occupant load {loads.get(group, 0)} is at or "
                               f"above {rule.occupant_load}")
            if rule.stories_above is not None and prop.stories > rule.stories_above:
                reasons.append(f"IBC 903.2: Group {group} occupies more than {rule.stories_above} stories")
            if rule.combined_area_sf is not None and prop.gross_floor_area_sf > rule.combined_area_sf:
                reasons.append(f"IBC 903.2: combined Group {group} area {prop.gross_floor_area_sf} sf "
                               f"exceeds {rule.combined_area_sf} sf")
        if prop.height_ft > 55 and any(g.startswith("R-") and g != "R-3" for g in areas):
            reasons.append("IBC 903.2.11.3: Group R building over 55 feet in height")
        return bool(reasons), reasons

    # ------------------------------------------------------------------ #
    # Documents, disciplines and the review clock                        #
    # ------------------------------------------------------------------ #
    def required_documents(self, app_row: PermitApplication, sprinkler_needed: bool, max_load: int,
                           parking_need: int) -> list[str]:
        prop = app_row.proposal
        work = app_row.work_type
        docs = {"SITE_PLAN"}
        if work != "DEMOLITION":
            docs.add("FLOOR_PLANS")
        if work in ("NEW_CONSTRUCTION", "ADDITION", "ACCESSORY_STRUCTURE"):
            docs.update({"ELEVATIONS", "FOUNDATION_PLAN", "SURVEY", "ENERGY_COMPLIANCE"})
        if prop.construction_valuation >= self.jurisdiction.structural_review_valuation or prop.stories >= 3:
            docs.update({"STRUCTURAL_CALCULATIONS", "GEOTECHNICAL_REPORT"})
        if sprinkler_needed or prop.sprinkler_system_proposed:
            docs.add("FIRE_SPRINKLER_PLAN")
        if max_load >= self.egress.small_occupant_load:
            docs.add("FIRE_ALARM_PLAN")
        if work == "NEW_CONSTRUCTION" or prop.impervious_increase_sf > self.jurisdiction.impervious_review_threshold_sf:
            docs.update({"GRADING_DRAINAGE_PLAN", "STORMWATER_PLAN"})
        if parking_need > 5:
            docs.add("PARKING_PLAN")
        if parking_need >= 50:
            docs.add("TRAFFIC_IMPACT_STUDY")
        if app_row.flood.in_sfha:
            docs.add("ELEVATION_CERTIFICATE")
        for code in app_row.overlays:
            overlay = self.overlays[code]
            if code == "AIRPORT" and prop.height_ft < 35:
                continue
            docs.update(overlay.required_documents)
        uses = {f.use_class for f in prop.floors} | {app_row.primary_use_class}
        if uses & {"RESTAURANT", "BAR_TAVERN", "DAY_CARE", "SCHOOL"}:
            docs.add("HEALTH_DEPARTMENT_CLEARANCE")
        existing = app_row.existing_structure
        if work == "DEMOLITION" and existing is not None and existing.year_built < 1990:
            docs.add("ASBESTOS_SURVEY")
        return sorted(docs)

    def required_disciplines(self, app_row: PermitApplication, sprinkler_needed: bool,
                             max_load: int) -> list[str]:
        prop = app_row.proposal
        out = {"ZONING"}
        if app_row.work_type in ("NEW_CONSTRUCTION", "ADDITION", "ACCESSORY_STRUCTURE") \
                or prop.construction_valuation >= self.jurisdiction.structural_review_valuation:
            out.add("STRUCTURAL")
        uses = {f.use_class for f in prop.floors}
        if sprinkler_needed or prop.sprinkler_system_proposed \
                or max_load >= self.egress.small_occupant_load \
                or any(not self.uses[u].residential for u in uses):
            out.add("FIRE")
        if app_row.work_type == "NEW_CONSTRUCTION" \
                or prop.impervious_increase_sf > self.jurisdiction.impervious_review_threshold_sf \
                or "COASTAL" in app_row.overlays or app_row.flood.in_sfha:
            out.add("PUBLIC_WORKS")
        if (uses | {app_row.primary_use_class}) & {"RESTAURANT", "BAR_TAVERN", "DAY_CARE", "SCHOOL"}:
            out.add("HEALTH")
        if "HISTORIC" in app_row.overlays:
            out.add("HISTORIC")
        return sorted(out)

    def clock(self, app_row: PermitApplication) -> ClockView:
        """The statutory shot clock, tolled while a request for information is outstanding."""
        statutory = self.jurisdiction.statutory_review_days[app_row.work_type]
        elapsed = (self.as_of - app_row.received_date).days
        tolled = 0
        open_rfis = 0
        for rfi in app_row.rfi_log:
            end = rfi.responded_date or self.as_of
            tolled += max(0, (end - rfi.issued_date).days)
            if rfi.responded_date is None:
                open_rfis += 1
        net = max(0, elapsed - tolled)
        remaining = statutory - net
        if remaining < 0:
            status = "EXPIRED"
        elif remaining <= self.jurisdiction.shot_clock_at_risk_days:
            status = "AT_RISK"
        else:
            status = "ON_TRACK"
        return ClockView(received_date=app_row.received_date, as_of_date=self.as_of,
                         statutory_days=statutory, elapsed_days=elapsed, tolled_days=tolled,
                         net_review_days=net, days_remaining=remaining, open_rfis=open_rfis,
                         status=status)

    # ------------------------------------------------------------------ #
    # Fees                                                               #
    # ------------------------------------------------------------------ #
    def fee_view(self, app_row: PermitApplication) -> FeeView:
        prop = app_row.proposal
        valuation = prop.construction_valuation
        bracket = self.fees.brackets[0]
        for row in self.fees.brackets:
            if valuation >= row.lower and (row.upper is None or valuation < row.upper):
                bracket = row
                break
        permit_fee = money(bracket.base_fee
                           + (valuation - bracket.lower) / Decimal("1000") * bracket.rate_per_1000)
        plan_review = money(permit_fee * Decimal(str(self.fees.plan_review_pct)) / Decimal("100"))
        units = sum(u.units for u in prop.dwelling_units)
        nonres_area = Decimal(sum(f.floor_area_sf for f in prop.floors
                                  if not self.uses[f.use_class].residential))
        impact: dict[str, Decimal] = {}
        for name, rate in sorted(self.fees.impact_fee_per_dwelling_unit.items()):
            if units:
                impact[f"dwelling_{name}"] = money(rate * units)
        for name, rate in sorted(self.fees.impact_fee_per_1000_sf_nonresidential.items()):
            if nonres_area > 0:
                impact[f"nonresidential_{name}"] = money(rate * nonres_area / Decimal("1000"))
        impact_total = money(sum(impact.values(), Decimal("0")))
        surcharge_base = permit_fee + plan_review
        surcharge = money(max(self.fees.state_surcharge_minimum,
                              surcharge_base * Decimal(str(self.fees.state_surcharge_pct))
                              / Decimal("100")))
        total = money(permit_fee + plan_review + impact_total + surcharge)
        return FeeView(valuation=money(valuation), bracket_lower=bracket.lower,
                       bracket_base_fee=bracket.base_fee, bracket_rate_per_1000=bracket.rate_per_1000,
                       building_permit_fee=permit_fee, plan_review_fee=plan_review,
                       impact_fees=impact, impact_fee_total=impact_total, state_surcharge=surcharge,
                       total_due=total)

    # ------------------------------------------------------------------ #
    # The review itself                                                  #
    # ------------------------------------------------------------------ #
    def review(self, app_row: PermitApplication) -> ReviewRow:
        with self.lock:
            key = (app_row.application_id, self.version)
            cached = self._cache.get(key)
            if cached is None:
                if len(self._cache) > 2000:
                    self._cache.clear()
                cached = self._build_review(app_row)
                self._cache[key] = cached
            return cached

    def _build_review(self, app_row: PermitApplication) -> ReviewRow:
        prop = app_row.proposal
        site = app_row.site
        zone = self.zones[app_row.zone_code]
        eff = self.effective_standards(zone, app_row.overlays)
        source = eff["_source"]
        req_sb = self.required_setbacks(eff, site.lot_type)
        net_area = site.lot_area_sf - site.flag_pole_area_sf
        findings: list[Finding] = []
        checks: list[DimensionCheck] = []
        tol = settings.dimension_tolerance_ft
        demolition = app_row.work_type == "DEMOLITION"

        def add(code: str, detail: str, *, required: Any = None, proposed: Any = None,
                deficiency: Any = None, level: int | None = None) -> None:
            severity, title, citation = FINDINGS[code]
            findings.append(Finding(code=code, severity=severity, title=title, citation=citation,
                                    detail=detail,
                                    required=None if required is None else f"{required}",
                                    proposed=None if proposed is None else f"{proposed}",
                                    deficiency=None if deficiency is None else f"{deficiency}",
                                    floor_level=level))

        # ---- lot ---------------------------------------------------------
        checks.append(DimensionCheck(standard="MIN_LOT_AREA", required=float(zone.min_lot_area_sf),
                                     proposed=float(net_area), units="sf",
                                     compliant=net_area + settings.area_tolerance_sf >= zone.min_lot_area_sf,
                                     governed_by="BASE_ZONE"))
        if net_area + settings.area_tolerance_sf < zone.min_lot_area_sf:
            add("LOT_AREA_DEFICIENT", f"Net lot area {net_area} sf is below the {zone.zone_code} minimum "
                                      f"of {zone.min_lot_area_sf} sf.",
                required=zone.min_lot_area_sf, proposed=net_area,
                deficiency=zone.min_lot_area_sf - net_area)
        checks.append(DimensionCheck(standard="MIN_LOT_WIDTH", required=zone.min_lot_width_ft,
                                     proposed=site.lot_width_ft, units="ft",
                                     compliant=site.lot_width_ft + tol >= zone.min_lot_width_ft,
                                     governed_by="BASE_ZONE"))
        if site.lot_width_ft + tol < zone.min_lot_width_ft:
            add("LOT_WIDTH_DEFICIENT", f"Lot width {site.lot_width_ft} ft is below the minimum "
                                       f"{zone.min_lot_width_ft} ft.",
                required=zone.min_lot_width_ft, proposed=site.lot_width_ft,
                deficiency=round(zone.min_lot_width_ft - site.lot_width_ft, 2))

        # ---- legal nonconformity ----------------------------------------
        existing = app_row.existing_structure
        nonconforming_dims: list[str] = []
        protection = False
        expansion_pct: float | None = None
        is_nonconforming = False
        if existing is not None and existing.year_built < self.jurisdiction.ordinance_effective_year:
            for name, key_req, value in (("front", "front_ft", existing.front_setback_ft),
                                         ("side", "side_ft", existing.side_setback_ft),
                                         ("rear", "rear_ft", existing.rear_setback_ft),
                                         ("street_side", "street_side_ft", existing.street_side_setback_ft)):
                if req_sb[key_req] > 0 and value + tol < req_sb[key_req]:
                    nonconforming_dims.append(name)
            is_nonconforming = bool(nonconforming_dims)
            if is_nonconforming and existing.gross_floor_area_sf > 0:
                expansion_pct = round((prop.gross_floor_area_sf - existing.gross_floor_area_sf)
                                      / existing.gross_floor_area_sf * 100.0, 4)
                protection = expansion_pct <= self.jurisdiction.nonconforming_expansion_threshold_pct
                if not protection:
                    add("NONCONFORMING_EXPANSION_EXCEEDED",
                        f"The structure dates from {existing.year_built}, before the "
                        f"{self.jurisdiction.ordinance_effective_year} ordinance, and the proposal enlarges "
                        f"it by {expansion_pct:.1f} per cent, above the "
                        f"{self.jurisdiction.nonconforming_expansion_threshold_pct:.0f} per cent threshold; "
                        "the whole structure must now comply.",
                        required=f"<= {self.jurisdiction.nonconforming_expansion_threshold_pct}%",
                        proposed=f"{expansion_pct}%")

        # ---- setbacks and the daylight plane -----------------------------
        needed_side = self.daylight_plane(req_sb["side_ft"], prop.height_ft,
                                          zone.daylight_plane_start_ft, zone.daylight_plane_slope)
        if not demolition:
            for name, key_req, value, code in (
                    ("front", "front_ft", prop.front_setback_ft, "FRONT_SETBACK_ENCROACHMENT"),
                    ("side", "side_ft", prop.side_setback_ft, "SIDE_SETBACK_ENCROACHMENT"),
                    ("rear", "rear_ft", prop.rear_setback_ft, "REAR_SETBACK_ENCROACHMENT"),
                    ("street_side", "street_side_ft", prop.street_side_setback_ft,
                     "STREET_SIDE_SETBACK_ENCROACHMENT")):
                required = req_sb[key_req]
                if required <= 0:
                    continue
                compliant = value + tol >= required
                checks.append(DimensionCheck(standard=f"{name.upper()}_SETBACK", required=required,
                                             proposed=value, units="ft", compliant=compliant,
                                             governed_by=source.get(f"{name}_setback_ft", "BASE_ZONE")))
                if compliant:
                    continue
                if protection and name in nonconforming_dims and value + tol >= getattr(
                        existing, f"{name}_setback_ft"):
                    # Legal nonconformity continued within the expansion threshold.
                    continue
                add(code, f"The {name.replace('_', ' ')} setback is {value} ft where {required} ft is "
                          f"required in {app_row.zone_code} on a {site.lot_type.lower()} lot.",
                    required=required, proposed=value, deficiency=round(required - value, 2))
            checks.append(DimensionCheck(standard="DAYLIGHT_PLANE_SIDE", required=needed_side,
                                         proposed=prop.side_setback_ft, units="ft",
                                         compliant=prop.side_setback_ft + tol >= needed_side,
                                         governed_by="BASE_ZONE"))
            if prop.side_setback_ft + tol < needed_side and not (
                    protection and "side" in nonconforming_dims
                    and prop.side_setback_ft + tol >= existing.side_setback_ft):
                add("DAYLIGHT_PLANE_ENCROACHMENT",
                    f"A wall {prop.height_ft} ft high needs a {needed_side} ft side yard "
                    f"({req_sb['side_ft']} ft plus {zone.daylight_plane_slope} ft of setback for every foot "
                    f"above {zone.daylight_plane_start_ft} ft); {prop.side_setback_ft} ft is proposed.",
                    required=needed_side, proposed=prop.side_setback_ft,
                    deficiency=round(needed_side - prop.side_setback_ft, 2))

        # ---- bulk --------------------------------------------------------
        coverage = round(prop.footprint_sf / net_area * 100.0, 4) if net_area else 0.0
        far = round(prop.gross_floor_area_sf / net_area, 6) if net_area else 0.0
        if not demolition:
            checks.append(DimensionCheck(standard="MAX_LOT_COVERAGE", required=eff["max_lot_coverage_pct"],
                                         proposed=coverage, units="pct",
                                         compliant=coverage <= eff["max_lot_coverage_pct"],
                                         governed_by=source["max_lot_coverage_pct"]))
            if coverage > eff["max_lot_coverage_pct"] + settings.ratio_tolerance:
                add("LOT_COVERAGE_EXCEEDED",
                    f"A {prop.footprint_sf} sf footprint covers {coverage:.2f} per cent of the "
                    f"{net_area} sf net lot, above the {eff['max_lot_coverage_pct']} per cent maximum.",
                    required=eff["max_lot_coverage_pct"], proposed=coverage,
                    deficiency=round(coverage - eff["max_lot_coverage_pct"], 4))
            checks.append(DimensionCheck(standard="MAX_FAR", required=eff["max_far"], proposed=far,
                                         units="ratio", compliant=far <= eff["max_far"],
                                         governed_by=source["max_far"]))
            if far > eff["max_far"] + settings.ratio_tolerance:
                add("FAR_EXCEEDED",
                    f"{prop.gross_floor_area_sf} sf of floor area on a {net_area} sf lot is a floor area "
                    f"ratio of {far:.3f}, above the maximum {eff['max_far']}.",
                    required=eff["max_far"], proposed=far, deficiency=round(far - eff["max_far"], 6))
            checks.append(DimensionCheck(standard="MAX_HEIGHT", required=eff["max_height_ft"],
                                         proposed=prop.height_ft, units="ft",
                                         compliant=prop.height_ft <= eff["max_height_ft"] + tol,
                                         governed_by=source["max_height_ft"]))
            if prop.height_ft > eff["max_height_ft"] + tol:
                add("HEIGHT_EXCEEDED",
                    f"{prop.height_ft} ft exceeds the {eff['max_height_ft']} ft maximum "
                    f"({source['max_height_ft']} governs).",
                    required=eff["max_height_ft"], proposed=prop.height_ft,
                    deficiency=round(prop.height_ft - eff["max_height_ft"], 2))
            checks.append(DimensionCheck(standard="MAX_STORIES", required=eff["max_stories"],
                                         proposed=float(prop.stories), units="stories",
                                         compliant=prop.stories <= eff["max_stories"],
                                         governed_by=source["max_stories"]))
            if prop.stories > eff["max_stories"]:
                add("STORIES_EXCEEDED",
                    f"{prop.stories} stories exceed the {int(eff['max_stories'])} allowed "
                    f"({source['max_stories']} governs).",
                    required=int(eff["max_stories"]), proposed=prop.stories,
                    deficiency=prop.stories - int(eff["max_stories"]))

        # ---- overlay-specific surfaces -----------------------------------
        if "AIRPORT" in app_row.overlays and site.distance_to_runway_end_ft is not None and not demolition:
            allowed = round(site.distance_to_runway_end_ft / self.jurisdiction.airport_approach_slope_ratio, 2)
            checks.append(DimensionCheck(standard="AIRPORT_APPROACH_SURFACE", required=allowed,
                                         proposed=prop.height_ft, units="ft",
                                         compliant=prop.height_ft <= allowed, governed_by="AIRPORT"))
            if prop.height_ft > allowed:
                add("AIRPORT_HEIGHT_EXCEEDED",
                    f"At {site.distance_to_runway_end_ft} ft from the runway end the 14 CFR 77.19 "
                    f"approach surface is {allowed} ft above the ground; {prop.height_ft} ft is proposed.",
                    required=allowed, proposed=prop.height_ft)
        if "COASTAL" in app_row.overlays and site.distance_to_shoreline_ft is not None and not demolition:
            overlay = self.overlays["COASTAL"]
            minimum = overlay.min_shoreline_setback_ft or 0.0
            checks.append(DimensionCheck(standard="SHORELINE_SETBACK", required=minimum,
                                         proposed=site.distance_to_shoreline_ft, units="ft",
                                         compliant=site.distance_to_shoreline_ft + tol >= minimum,
                                         governed_by="COASTAL"))
            if site.distance_to_shoreline_ft + tol < minimum:
                add("SHORELINE_SETBACK_DEFICIENT",
                    f"The structure sits {site.distance_to_shoreline_ft} ft from the shoreline where "
                    f"{minimum} ft is required.",
                    required=minimum, proposed=site.distance_to_shoreline_ft)
        if "HISTORIC" in app_row.overlays and \
                app_row.work_type in self.overlays["HISTORIC"].review_work_types:
            add("HISTORIC_REVIEW_REQUIRED",
                f"{self.overlays['HISTORIC'].name}: {app_row.work_type.replace('_', ' ').lower()} needs a "
                "certificate of appropriateness from the preservation commission before a permit issues.")

        # ---- use permission ----------------------------------------------
        permission = zone.use_table.get(app_row.primary_use_class, "PROHIBITED")
        if permission == "PROHIBITED":
            add("USE_PROHIBITED",
                f"{self.uses[app_row.primary_use_class].name} is not listed in the {zone.zone_code} use "
                "table; it is prohibited and cannot be permitted without a rezoning.",
                required="PERMITTED or CONDITIONAL", proposed="PROHIBITED")
        elif permission == "CONDITIONAL":
            add("CONDITIONAL_USE_REQUIRED",
                f"{self.uses[app_row.primary_use_class].name} is a conditional use in {zone.zone_code}; "
                "the planning commission must grant a conditional use permit after a public hearing.",
                required="CONDITIONAL_USE_PERMIT", proposed="NONE")

        # ---- flood --------------------------------------------------------
        flood = app_row.flood
        improvement = prop.construction_valuation
        market_value: Decimal | None = None
        ratio: float | None = None
        substantial = False
        required_lowest: float | None = None
        if existing is not None:
            improvement = prop.construction_valuation + existing.prior_improvements_5yr_value
            market_value = existing.market_value
        if flood.in_sfha and flood.base_flood_elevation_ft is not None:
            required_lowest = round(flood.base_flood_elevation_ft + self.jurisdiction.flood_freeboard_ft, 2)
            if market_value is not None and market_value > 0 and not demolition:
                ratio = float(round(improvement / market_value, 6))
                substantial = ratio >= self.jurisdiction.substantial_improvement_ratio
                if substantial:
                    add("SUBSTANTIAL_IMPROVEMENT_TRIGGERED",
                        f"Improvement cost {improvement} against a market value of {market_value} is a ratio "
                        f"of {ratio:.3f}, at or above the "
                        f"{self.jurisdiction.substantial_improvement_ratio:.2f} substantial-improvement "
                        "test of 44 CFR 59.1; the structure must be brought into full floodplain "
                        "compliance.",
                        required=f">= {self.jurisdiction.substantial_improvement_ratio}", proposed=ratio)
            must_elevate = (not demolition) and (substantial or app_row.work_type == "NEW_CONSTRUCTION")
            proposed_lowest = flood.lowest_floor_elevation_proposed_ft
            if must_elevate and (proposed_lowest is None or proposed_lowest + tol < required_lowest):
                add("FLOOD_ELEVATION_DEFICIENT",
                    f"In flood zone {flood.flood_zone} the lowest floor must be at "
                    f"{required_lowest} ft (base flood elevation {flood.base_flood_elevation_ft} ft plus "
                    f"{self.jurisdiction.flood_freeboard_ft} ft of freeboard); "
                    f"{proposed_lowest} ft is proposed.",
                    required=required_lowest, proposed=proposed_lowest,
                    deficiency=None if proposed_lowest is None
                    else round(required_lowest - proposed_lowest, 2))

        # ---- parking -------------------------------------------------------
        parking = self.parking_required(app_row)
        if parking.stalls_proposed < parking.stalls_required:
            add("PARKING_SHORTFALL",
                f"{parking.stalls_required} stalls are required and {parking.stalls_proposed} are proposed.",
                required=parking.stalls_required, proposed=parking.stalls_proposed,
                deficiency=parking.stalls_required - parking.stalls_proposed)
        if parking.accessible_proposed < parking.accessible_required:
            add("ACCESSIBLE_PARKING_SHORTFALL",
                f"ADA table 208.2 requires {parking.accessible_required} accessible stalls for "
                f"{parking.stalls_proposed} provided spaces; {parking.accessible_proposed} are shown.",
                required=parking.accessible_required, proposed=parking.accessible_proposed,
                deficiency=parking.accessible_required - parking.accessible_proposed)
        elif parking.van_accessible_proposed < parking.van_accessible_required:
            add("VAN_ACCESSIBLE_SHORTFALL",
                f"ADA 208.2.4 requires {parking.van_accessible_required} van-accessible stalls "
                f"(one in {self.parking.ada_van_ratio}); {parking.van_accessible_proposed} are shown.",
                required=parking.van_accessible_required, proposed=parking.van_accessible_proposed)
        if parking.bicycle_proposed < parking.bicycle_required:
            add("BICYCLE_PARKING_SHORTFALL",
                f"{parking.bicycle_required} bicycle spaces are required; "
                f"{parking.bicycle_proposed} are proposed.",
                required=parking.bicycle_required, proposed=parking.bicycle_proposed)
        if parking.loading_proposed < parking.loading_required:
            add("LOADING_BERTH_SHORTFALL",
                f"{parking.loading_required} loading berths are required; "
                f"{parking.loading_proposed} are proposed.",
                required=parking.loading_required, proposed=parking.loading_proposed)

        # ---- egress ---------------------------------------------------------
        sprinkler_needed, sprinkler_reasons = self.sprinkler_assessment(app_row)
        if sprinkler_needed and not prop.sprinkler_system_proposed:
            add("SPRINKLER_REQUIRED", "; ".join(sprinkler_reasons))
        f_stair, f_other = self.width_factors(prop.sprinkler_system_proposed,
                                              prop.fire_alarm_voice_evacuation)
        floor_views: list[FloorEgressView] = []
        building_load = 0
        for floor in prop.floors:
            info = self.uses[floor.use_class]
            rules = self.egress.by_occupancy_group[info.occupancy_group]
            load = self.occupant_load(floor.floor_area_sf, info)
            building_load += load
            need_exits = self.exits_required(load, rules.single_exit_max_occupants)
            min_w = self.min_component_width(load)
            stair_need = round(max(min_w, load * f_stair), 4) if floor.level >= 2 else 0.0
            other_need = round(max(min_w, load * f_other), 4)
            cp_limit = rules.common_path_sprinklered_ft if prop.sprinkler_system_proposed \
                else rules.common_path_ft
            de_limit = rules.dead_end_sprinklered_ft if prop.sprinkler_system_proposed \
                else rules.dead_end_ft
            floor_views.append(FloorEgressView(
                level=floor.level, use_class=floor.use_class, occupancy_group=info.occupancy_group,
                floor_area_sf=floor.floor_area_sf, occupant_load=load,
                occupant_load_declared=floor.occupant_load_declared, exits_required=need_exits,
                exits_provided=floor.exits_provided, stairway_width_required_in=stair_need,
                stairway_width_proposed_in=floor.stairway_width_inches,
                other_width_required_in=other_need,
                other_width_proposed_in=floor.other_egress_width_inches,
                common_path_limit_ft=cp_limit, common_path_proposed_ft=floor.common_path_of_travel_ft,
                dead_end_limit_ft=de_limit, dead_end_proposed_ft=floor.dead_end_corridor_ft))
            if floor.exits_provided < need_exits:
                add("EXITS_INSUFFICIENT",
                    f"An occupant load of {load} on level {floor.level} needs {need_exits} exits; "
                    f"{floor.exits_provided} are shown.",
                    required=need_exits, proposed=floor.exits_provided, level=floor.level)
            if floor.other_egress_width_inches + 1e-6 < other_need:
                add("EGRESS_WIDTH_DEFICIENT",
                    f"Level {floor.level} needs {other_need} in of non-stairway egress width "
                    f"({load} occupants at {f_other} in each, against a {min_w} in minimum); "
                    f"{floor.other_egress_width_inches} in is shown.",
                    required=other_need, proposed=floor.other_egress_width_inches, level=floor.level)
            elif floor.level >= 2 and floor.stairway_width_inches + 1e-6 < stair_need:
                add("EGRESS_WIDTH_DEFICIENT",
                    f"Level {floor.level} needs {stair_need} in of stairway width "
                    f"({load} occupants at {f_stair} in each, against a {min_w} in minimum); "
                    f"{floor.stairway_width_inches} in is shown.",
                    required=stair_need, proposed=floor.stairway_width_inches, level=floor.level)
            if floor.common_path_of_travel_ft > cp_limit + 1e-6:
                add("COMMON_PATH_EXCEEDED",
                    f"Level {floor.level} has {floor.common_path_of_travel_ft} ft of common path where "
                    f"Group {info.occupancy_group} allows {cp_limit} ft.",
                    required=cp_limit, proposed=floor.common_path_of_travel_ft, level=floor.level)
            if floor.dead_end_corridor_ft > de_limit + 1e-6:
                add("DEAD_END_EXCEEDED",
                    f"Level {floor.level} has a {floor.dead_end_corridor_ft} ft dead-end corridor where "
                    f"Group {info.occupancy_group} allows {de_limit} ft.",
                    required=de_limit, proposed=floor.dead_end_corridor_ft, level=floor.level)
        max_load = max((v.occupant_load for v in floor_views), default=0)

        # ---- completeness and routing ----------------------------------------
        required_docs = self.required_documents(app_row, sprinkler_needed, max_load,
                                                parking.stalls_required)
        submitted = set(app_row.submitted_documents)
        missing = sorted(set(required_docs) - submitted)
        extra = sorted(submitted - set(required_docs))
        required_disc = self.required_disciplines(app_row, sprinkler_needed, max_load)
        outstanding = sorted(set(required_disc) - set(app_row.review_disciplines_cleared))
        if missing:
            add("APPLICATION_INCOMPLETE",
                "The application cannot be deemed complete without: " + ", ".join(missing) + ".",
                required=len(required_docs), proposed=len(required_docs) - len(missing))
        if outstanding:
            add("DISCIPLINE_REVIEW_OUTSTANDING",
                "Awaiting clearance from: " + ", ".join(outstanding) + ".",
                required=len(required_disc), proposed=len(required_disc) - len(outstanding))
        clock = self.clock(app_row)
        if clock.status == "EXPIRED":
            add("SHOT_CLOCK_EXPIRED",
                f"{clock.net_review_days} review days have run against a {clock.statutory_days} day "
                f"statutory period ({clock.tolled_days} days tolled while a request for information was "
                "outstanding).",
                required=clock.statutory_days, proposed=clock.net_review_days)

        findings.sort(key=lambda f: (f.severity != VIOLATION, f.code, f.floor_level or 0))
        decision = self.decisions.get(app_row.application_id)
        return ReviewRow(
            application_id=app_row.application_id, parcel_id=app_row.parcel_id,
            site_address=app_row.site_address, applicant_type=app_row.applicant_type,
            applicant_name=app_row.applicant_name, status=app_row.status, work_type=app_row.work_type,
            zone_code=app_row.zone_code, zone_name=zone.name, overlays=app_row.overlays,
            primary_use_class=app_row.primary_use_class, use_permission=permission,
            recommendation=recommend(findings),
            decided=decision is not None,
            decision=None if decision is None else decision["action"],
            violation_count=sum(1 for f in findings if f.severity == VIOLATION),
            condition_count=sum(1 for f in findings if f.severity == CONDITION),
            process_count=sum(1 for f in findings if f.severity == PROCESS),
            findings=findings,
            envelope=EnvelopeView(net_lot_area_sf=net_area, required_setbacks_ft=req_sb,
                                  daylight_plane_required_side_ft=needed_side, lot_coverage_pct=coverage,
                                  floor_area_ratio=far, checks=checks),
            parking=parking,
            egress=EgressView(building_occupant_load=building_load, sprinkler_required=sprinkler_needed,
                              sprinkler_reasons=sprinkler_reasons,
                              sprinkler_proposed=prop.sprinkler_system_proposed,
                              capacity_factor_stairway_in_per_occupant=f_stair,
                              capacity_factor_other_in_per_occupant=f_other, floors=floor_views),
            nonconformity=NonconformityView(
                is_legal_nonconforming=is_nonconforming,
                year_built=None if existing is None else existing.year_built,
                ordinance_effective_year=self.jurisdiction.ordinance_effective_year,
                nonconforming_dimensions=nonconforming_dims, expansion_pct=expansion_pct,
                expansion_threshold_pct=self.jurisdiction.nonconforming_expansion_threshold_pct,
                protection_retained=protection),
            flood=FloodView(in_sfha=flood.in_sfha, flood_zone=flood.flood_zone,
                            base_flood_elevation_ft=flood.base_flood_elevation_ft,
                            freeboard_ft=self.jurisdiction.flood_freeboard_ft,
                            required_lowest_floor_ft=required_lowest,
                            proposed_lowest_floor_ft=flood.lowest_floor_elevation_proposed_ft,
                            improvement_cost=money(improvement), market_value=market_value,
                            improvement_ratio=ratio, substantial_improvement=substantial,
                            rule="44 CFR 59.1 substantial improvement: cost of the improvement, cumulated "
                                 "over the look-back period, against the market value of the structure"),
            fees=self.fee_view(app_row), clock=clock,
            completeness=CompletenessView(required_documents=required_docs, missing_documents=missing,
                                          extra_documents=extra, required_disciplines=required_disc,
                                          outstanding_disciplines=outstanding, complete=not missing))


def recommend(findings: list[Finding]) -> str:
    """Worst outcome wins: a prohibited use denies, a dimensional failure needs corrections."""
    outcome = "APPROVE"

    def worst(candidate: str) -> str:
        return candidate if RECOMMENDATION_RANK[candidate] > RECOMMENDATION_RANK[outcome] else outcome

    for finding in findings:
        if finding.code in UNWAIVABLE:
            outcome = worst("DENY")
        elif finding.severity == VIOLATION:
            outcome = worst("CORRECTIONS_REQUIRED")
        elif finding.code == "APPLICATION_INCOMPLETE":
            outcome = worst("INCOMPLETE")
        elif finding.severity == CONDITION:
            outcome = worst("REFER_TO_HEARING" if finding.code in
                            ("CONDITIONAL_USE_REQUIRED", "HISTORIC_REVIEW_REQUIRED")
                            else "APPROVE_WITH_CONDITIONS")
    return outcome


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
    logger.info("Loaded %d permit applications in %d zoning districts",
                len(state.engine.applications), len(state.engine.zones))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "permit_applications": len(engine.applications), "zoning_districts": len(engine.zones),
            "overlay_districts": len(engine.overlays), "use_classes": len(engine.uses),
            "as_of_date": engine.as_of.isoformat(),
            "data_age_days": (utcnow().date() - engine.as_of).days,
            "decisions_recorded": len(engine.decisions),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/permits/review", response_model=ReviewPage, tags=["review"])
def permits_review(
    _: Annotated[str, Depends(require_api_key)],
    zone_code: Annotated[list[str] | None, Query(max_length=12)] = None,
    overlay: Annotated[list[str] | None, Query(max_length=8)] = None,
    use_class: Annotated[list[str] | None, Query(max_length=24)] = None,
    work_type: Annotated[list[str] | None, Query(max_length=8)] = None,
    applicant_type: Annotated[list[str] | None, Query(max_length=8)] = None,
    status: Annotated[list[str] | None, Query(max_length=8)] = None,
    recommendation: Annotated[list[str] | None, Query(max_length=8)] = None,
    finding: Annotated[list[str] | None, Query(max_length=16)] = None,
    severity: Annotated[Literal["VIOLATION", "CONDITION", "PROCESS"] | None, Query()] = None,
    clock_status: Annotated[Literal["ON_TRACK", "AT_RISK", "EXPIRED"] | None, Query()] = None,
    in_sfha: Annotated[bool | None, Query()] = None,
    decided: Annotated[bool | None, Query()] = None,
    received_from: Annotated[date | None, Query()] = None,
    received_to: Annotated[date | None, Query()] = None,
    min_valuation: Annotated[float | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["violations", "days_remaining", "valuation", "fees", "received_date",
                               "application_id"], Query()] = "violations",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ReviewPage:
    engine = state.engine
    if zone_code:
        unknown = sorted(set(zone_code) - set(engine.zones))
        if unknown:
            raise api_error(404, "ZONE_NOT_FOUND", "Unknown zoning district.",
                            {"unknown": unknown, "known": sorted(engine.zones)})
    if overlay:
        unknown_ov = sorted(set(overlay) - set(engine.overlays))
        if unknown_ov:
            raise api_error(404, "OVERLAY_NOT_FOUND", "Unknown overlay district.",
                            {"unknown": unknown_ov, "known": sorted(engine.overlays)})
    if use_class:
        unknown_use = sorted(set(use_class) - set(engine.uses))
        if unknown_use:
            raise api_error(404, "USE_CLASS_NOT_FOUND", "Unknown use class.", {"unknown": unknown_use})
    if finding:
        unknown_find = sorted(set(finding) - set(FINDINGS))
        if unknown_find:
            raise api_error(404, "FINDING_CODE_NOT_FOUND", "Unknown finding code.",
                            {"unknown": unknown_find, "known": sorted(FINDINGS)})
    if recommendation:
        bad = sorted(set(recommendation) - set(RECOMMENDATIONS))
        if bad:
            raise api_error(422, "INVALID_RECOMMENDATION", "Unknown recommendation.",
                            {"unknown": bad, "allowed": list(RECOMMENDATIONS)})
    if received_from and received_to and received_from > received_to:
        raise api_error(422, "INVALID_DATE_RANGE", "received_from must not be after received_to.",
                        {"received_from": received_from.isoformat(),
                         "received_to": received_to.isoformat()})

    rows = [engine.review(a) for a in engine.applications.values()]
    all_rows = list(rows)
    if zone_code:
        rows = [r for r in rows if r.zone_code in set(zone_code)]
    if overlay:
        wanted = set(overlay)
        rows = [r for r in rows if wanted & set(r.overlays)]
    if use_class:
        rows = [r for r in rows if r.primary_use_class in set(use_class)]
    if work_type:
        rows = [r for r in rows if r.work_type in set(work_type)]
    if applicant_type:
        rows = [r for r in rows if r.applicant_type in set(applicant_type)]
    if status:
        rows = [r for r in rows if r.status in set(status)]
    if recommendation:
        rows = [r for r in rows if r.recommendation in set(recommendation)]
    if finding:
        wanted_codes = set(finding)
        rows = [r for r in rows if wanted_codes & {f.code for f in r.findings}]
    if severity:
        rows = [r for r in rows if any(f.severity == severity for f in r.findings)]
    if clock_status:
        rows = [r for r in rows if r.clock.status == clock_status]
    if in_sfha is not None:
        rows = [r for r in rows if r.flood.in_sfha is in_sfha]
    if decided is not None:
        rows = [r for r in rows if r.decided is decided]
    if received_from:
        rows = [r for r in rows if r.clock.received_date >= received_from]
    if received_to:
        rows = [r for r in rows if r.clock.received_date <= received_to]
    if min_valuation is not None:
        rows = [r for r in rows if float(r.fees.valuation) >= min_valuation]

    keys = {
        "violations": lambda r: (r.violation_count, r.condition_count),
        "days_remaining": lambda r: (-r.clock.days_remaining,),
        "valuation": lambda r: (float(r.fees.valuation),),
        "fees": lambda r: (float(r.fees.total_due),),
        "received_date": lambda r: (r.clock.received_date.toordinal(),),
        "application_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.application_id)
    if sort_by != "application_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return ReviewPage(as_of_date=engine.as_of, jurisdiction=engine.jurisdiction.name,
                      building_code_edition=engine.jurisdiction.building_code_edition,
                      data=window, pagination=meta, summary=build_summary(engine, rows, all_rows))


def build_summary(engine: Engine, rows: list[ReviewRow], all_rows: list[ReviewRow]) -> dict[str, Any]:
    finding_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    recommendation_counts: dict[str, int] = {name: 0 for name in RECOMMENDATIONS}
    zone_counts: dict[str, int] = defaultdict(int)
    clock_counts: dict[str, int] = {"ON_TRACK": 0, "AT_RISK": 0, "EXPIRED": 0}
    fee_total = Decimal("0")
    valuation_total = Decimal("0")
    remaining: list[int] = []
    for row in rows:
        for item in row.findings:
            finding_counts[item.code] += 1
            severity_counts[item.severity] += 1
        recommendation_counts[row.recommendation] += 1
        zone_counts[row.zone_code] += 1
        clock_counts[row.clock.status] += 1
        fee_total += row.fees.total_due
        valuation_total += row.fees.valuation
        remaining.append(row.clock.days_remaining)
    remaining.sort()
    median_remaining = None
    if remaining:
        middle = len(remaining) // 2
        median_remaining = float(remaining[middle]) if len(remaining) % 2 \
            else (remaining[middle - 1] + remaining[middle]) / 2.0
    return {
        "applications": len(rows),
        "applications_before_filters": len(all_rows),
        "recommendations": recommendation_counts,
        "findings_by_code": dict(sorted(finding_counts.items())),
        "findings_by_severity": {k: severity_counts.get(k, 0) for k in (VIOLATION, CONDITION, PROCESS)},
        "applications_with_a_violation": sum(1 for r in rows if r.violation_count),
        "applications_clean": sum(1 for r in rows if not r.findings),
        "by_zone": dict(sorted(zone_counts.items())),
        "shot_clock": clock_counts,
        "median_days_remaining": median_remaining,
        "shot_clock_at_risk_days": engine.jurisdiction.shot_clock_at_risk_days,
        "fees_total_due": str(money(fee_total)),
        "construction_valuation_total": str(money(valuation_total)),
        "flood_hazard_applications": sum(1 for r in rows if r.flood.in_sfha),
        "substantial_improvements": sum(1 for r in rows if r.flood.substantial_improvement),
        "legal_nonconforming": sum(1 for r in rows if r.nonconformity.is_legal_nonconforming),
        "protection_retained": sum(1 for r in rows if r.nonconformity.protection_retained),
        "decisions_recorded": len(engine.decisions),
        "finding_catalogue": {code: {"severity": meta[0], "citation": meta[2]}
                              for code, meta in sorted(FINDINGS.items())},
    }


STANDARD_CONDITIONS = {
    "SUBSTANTIAL_IMPROVEMENT_TRIGGERED": ConditionInput(
        code="FLOOD_ELEVATION_CERTIFICATE",
        text="Submit a post-construction elevation certificate signed by a licensed surveyor before "
             "the certificate of occupancy."),
    "CONDITIONAL_USE_REQUIRED": ConditionInput(
        code="CONDITIONAL_USE_CONDITIONS",
        text="The conditions of the conditional use permit run with the land and are enforceable "
             "against this permit."),
    "HISTORIC_REVIEW_REQUIRED": ConditionInput(
        code="HISTORIC_MATERIALS",
        text="Exterior materials and window profiles must match those approved in the certificate of "
             "appropriateness."),
}

WAIVER_FOR = {
    "VARIANCE": {"LOT_AREA_DEFICIENT", "LOT_WIDTH_DEFICIENT", "FRONT_SETBACK_ENCROACHMENT",
                 "SIDE_SETBACK_ENCROACHMENT", "REAR_SETBACK_ENCROACHMENT",
                 "STREET_SIDE_SETBACK_ENCROACHMENT", "DAYLIGHT_PLANE_ENCROACHMENT",
                 "LOT_COVERAGE_EXCEEDED", "FAR_EXCEEDED", "HEIGHT_EXCEEDED", "STORIES_EXCEEDED",
                 "PARKING_SHORTFALL", "BICYCLE_PARKING_SHORTFALL", "LOADING_BERTH_SHORTFALL",
                 "NONCONFORMING_EXPANSION_EXCEEDED", "SHORELINE_SETBACK_DEFICIENT"},
    "ADMINISTRATIVE_ADJUSTMENT": {"FRONT_SETBACK_ENCROACHMENT", "SIDE_SETBACK_ENCROACHMENT",
                                  "REAR_SETBACK_ENCROACHMENT", "STREET_SIDE_SETBACK_ENCROACHMENT",
                                  "PARKING_SHORTFALL", "BICYCLE_PARKING_SHORTFALL",
                                  "LOADING_BERTH_SHORTFALL"},
    "CONDITIONAL_USE_PERMIT": {"CONDITIONAL_USE_REQUIRED"},
    "CERTIFICATE_OF_APPROPRIATENESS": {"HISTORIC_REVIEW_REQUIRED"},
    "ALTERNATIVE_MEANS_AND_METHODS": {"EXITS_INSUFFICIENT", "EGRESS_WIDTH_DEFICIENT",
                                      "COMMON_PATH_EXCEEDED", "DEAD_END_EXCEEDED",
                                      "SPRINKLER_REQUIRED"},
}
# Accessibility and floodplain findings are federal; the building official cannot waive them locally.
NEVER_WAIVABLE = frozenset({"USE_PROHIBITED", "ACCESSIBLE_PARKING_SHORTFALL", "VAN_ACCESSIBLE_SHORTFALL",
                            "FLOOD_ELEVATION_DEFICIENT", "AIRPORT_HEIGHT_EXCEEDED"})


@app.post("/api/v1/permits/decision", response_model=DecisionResponse, tags=["decision"])
def permits_decision(req: DecisionRequest,
                     actor: Annotated[str, Depends(require_api_key)]) -> DecisionResponse:
    engine = state.engine
    key = str(req.request_id)
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.", {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    application = engine.applications.get(req.application_id)
    if application is None:
        raise api_error(404, "APPLICATION_NOT_FOUND", "Unknown application_id.",
                        {"application_id": req.application_id})
    if len(req.conditions) > settings.max_conditions:
        raise api_error(413, "TOO_MANY_CONDITIONS",
                        f"At most {settings.max_conditions} conditions per decision.",
                        {"submitted": len(req.conditions)})
    if len(req.waivers) > settings.max_waivers:
        raise api_error(413, "TOO_MANY_WAIVERS",
                        f"At most {settings.max_waivers} waivers per decision.",
                        {"submitted": len(req.waivers)})
    unknown_codes = sorted({w.finding_code for w in req.waivers} - set(FINDINGS))
    if unknown_codes:
        raise api_error(422, "UNKNOWN_FINDING_CODE", "A waiver names a finding that does not exist.",
                        {"unknown": unknown_codes})

    with engine.lock:
        if req.mode == "ISSUE" and req.application_id in engine.decisions:
            previous = engine.decisions[req.application_id]
            raise api_error(409, "APPLICATION_ALREADY_DECIDED",
                            "A decision has already been recorded for this application.",
                            {"application_id": req.application_id, "action": previous["action"],
                             "decided_at": previous["decided_at"]})
        row = engine.review(application)
        before = row.recommendation
        open_codes = {f.code for f in row.findings if f.severity == VIOLATION}
        condition_codes = {f.code for f in row.findings if f.severity == CONDITION}
        warnings: list[str] = []

        results: list[WaiverResult] = []
        waived: set[str] = set()
        for waiver in req.waivers:
            code = waiver.finding_code
            if code in NEVER_WAIVABLE:
                results.append(WaiverResult(
                    finding_code=code, instrument=waiver.instrument, reference=waiver.reference,
                    accepted=False,
                    message="This finding cannot be waived locally; it rests on federal law."))
                continue
            if code not in open_codes and code not in condition_codes:
                results.append(WaiverResult(
                    finding_code=code, instrument=waiver.instrument, reference=waiver.reference,
                    accepted=False, message="The application does not carry this finding."))
                continue
            if code not in WAIVER_FOR[waiver.instrument]:
                results.append(WaiverResult(
                    finding_code=code, instrument=waiver.instrument, reference=waiver.reference,
                    accepted=False,
                    message=f"A {waiver.instrument.replace('_', ' ').lower()} does not reach this finding."))
                continue
            if waiver.granted_date > engine.as_of:
                results.append(WaiverResult(
                    finding_code=code, instrument=waiver.instrument, reference=waiver.reference,
                    accepted=False, message="The instrument is dated in the future."))
                continue
            waived.add(code)
            results.append(WaiverResult(finding_code=code, instrument=waiver.instrument,
                                        reference=waiver.reference, accepted=True,
                                        message="Relief accepted and recorded on the permit."))

        remaining_findings = [f for f in row.findings if f.code not in waived]
        after = recommend(remaining_findings)
        outstanding = sorted({f.code for f in remaining_findings if f.severity == VIOLATION})

        issuing = req.action in ("ISSUE_PERMIT", "ISSUE_WITH_CONDITIONS")
        if issuing and outstanding:
            raise api_error(422, "OUTSTANDING_VIOLATIONS",
                            "The application still carries code or zoning violations; it cannot be issued "
                            "without relief for each one.",
                            {"application_id": req.application_id, "violations": outstanding})
        if issuing and not row.completeness.complete:
            raise api_error(422, "APPLICATION_NOT_COMPLETE",
                            "The application is not complete and cannot be issued.",
                            {"missing_documents": row.completeness.missing_documents})
        if issuing and row.completeness.outstanding_disciplines:
            raise api_error(422, "DISCIPLINE_REVIEW_OUTSTANDING",
                            "Every required discipline must clear the application before it issues.",
                            {"outstanding": row.completeness.outstanding_disciplines})
        unconditioned = sorted(c for c in condition_codes if c not in waived)
        standard = [STANDARD_CONDITIONS[c] for c in unconditioned if c in STANDARD_CONDITIONS]
        if req.action == "ISSUE_PERMIT" and unconditioned:
            raise api_error(422, "CONDITIONS_REQUIRED",
                            "The application carries findings that must be carried as conditions of "
                            "approval; use ISSUE_WITH_CONDITIONS.",
                            {"conditions_required": unconditioned})
        if req.action == "DENY" and not outstanding and not unconditioned:
            raise api_error(422, "NO_GROUNDS_FOR_DENIAL",
                            "The application carries no outstanding violation, so a denial would not be "
                            "supportable on this record.",
                            {"application_id": req.application_id})
        if req.action == "REFER_TO_HEARING" and not unconditioned and not outstanding:
            warnings.append("Nothing on this record needs a hearing; the referral will be administrative.")
        if row.clock.status == "EXPIRED":
            warnings.append("The statutory review period has already run; the decision is out of time.")

        fee_paid = req.fee_paid if req.fee_paid is not None else Decimal("0")
        balance = money(row.fees.total_due - fee_paid)
        if issuing and balance > 0:
            warnings.append(f"{balance} of permit fees remains unpaid; the permit is not valid until "
                            "the balance is cleared.")

        permit_number = None
        expires_on = None
        if issuing:
            permit_number = "BP-" + uuid.uuid5(uuid.NAMESPACE_URL,
                                               f"{req.application_id}:{key}").hex[:10].upper()
            expires_on = engine.as_of + timedelta(days=engine.jurisdiction.permit_expiration_days)

        committed = req.mode == "ISSUE"
        response = DecisionResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
            application_id=req.application_id, action=req.action, reviewer=req.reviewer,
            decided_at=utcnow(), permit_number=permit_number,
            recommendation_before_waivers=before, recommendation_after_waivers=after,
            outstanding_violations=outstanding, waivers=results, conditions=req.conditions,
            standard_conditions=standard, fees=row.fees, fee_paid=money(fee_paid), fee_balance=balance,
            expires_on=expires_on,
            appeal_deadline=engine.as_of + timedelta(days=engine.jurisdiction.appeal_period_days),
            clock=row.clock, warnings=warnings)
        if committed:
            engine.decisions[req.application_id] = {
                "application_id": req.application_id, "action": req.action, "reviewer": req.reviewer,
                "permit_number": permit_number, "decided_at": utcnow().isoformat(),
                "waived": sorted(waived), "conditions": [c.code for c in req.conditions],
                "request_id": key, "actor": actor}
            engine.version += 1
            engine._cache.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("decision %s application=%s action=%s mode=%s waived=%d outstanding=%d actor=%s",
                key, req.application_id, req.action, req.mode, len(waived), len(outstanding), actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
