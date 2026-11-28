"""
app.py -- Maritime Decarbonisation Compliance: IMO Carbon Intensity, FuelEU Maritime
    & EU ETS
====================================================================================

A service over a reporting year of fleet operations: 5,000 voyages by 320 ships across
10 types, 14 marine fuels and 44 ports. It answers the three questions a shipowner now
has to answer at once, and they do not agree with each other.

The IMO asks how much carbon a ship emitted over a year of trading, per tonne-mile.
That is the attained carbon intensity, judged against a reference line reduced by the
year's factor and rated A to E against the type's own boundaries, with a corrective
action plan owed on an E or on a third consecutive D. It also asks whether the ship's
design index is inside the required one, and where it is not, whether a shaft power
limitation would bring it in -- bounded below by the minimum power the ship needs to
manoeuvre safely.

FuelEU Maritime asks a different question: the greenhouse gas intensity of the energy
used on board, well to wake, in grams of carbon dioxide equivalent a megajoule. The
scope is the whole of an intra-Union voyage, half of one into or out of the Union, and
all of the energy used at berth in a Union port. A renewable fuel without a proof of
sustainability is accounted for as the fossil pathway it substitutes. Methane that
slips past the cylinder is counted at twenty-five times its mass, which is why an
Otto-cycle dual-fuel engine on liquefied natural gas barely beats heavy fuel oil on a
well-to-wake basis. The balance is banked, borrowed or pooled; what is left is priced
at two thousand four hundred euro a tonne of very low sulphur fuel oil equivalent.

The Emissions Trading System asks a third question: the tank-to-wake emissions in the
same geographic scope, which from this year include methane and nitrous oxide, and
which have to be covered by allowances. Well-to-tank emissions count for FuelEU and not
for the Trading System; the carbon in a biofuel counts for the Trading System's
neighbour and not for FuelEU. Reporting one number for all three is how a fleet ends up
with three different answers.

Endpoints
---------
GET  /api/v1/voyages/compliance  Per voyage: scope, energy, intensity, the Trading
                                 System's tonnes, and the data-quality checks a
                                 verifier makes.
GET  /api/v1/ships/standing      Per ship: carbon intensity rating, design index,
                                 FuelEU balance and penalty, allowances and cost.
POST /api/v1/fueleu/pool         Form a compliance pool and allocate the surplus;
                                 SIMULATE or COMMIT.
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
from datetime import datetime, timezone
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
DEV_API_KEY = "dev-mardec-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``MARDEC_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="MARDEC_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set MARDEC_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Maritime Decarbonisation Compliance: IMO Carbon Intensity, "
                     "FuelEU Maritime & EU ETS")
    dataset_path: Path = BASE_DIR / "fleet_compliance.json"
    max_pool_ships: int = Field(default=60, ge=2, le=500)


settings = Settings()
logger = configure_logging("mardec")

VOYAGE_FLAGS = {
    "OUTSIDE_UNION_SCOPE": "Neither end of the voyage is in the Union, so none of it "
                           "is regulated here.",
    "SCOPE_SPLIT_APPLIED": "One end of the voyage is outside the Union, so half of it "
                           "counts.",
    "UNCERTIFIED_BIOFUEL_DEFAULTED": "A renewable fuel was claimed without a proof of "
                                     "sustainability, so it is accounted for as the "
                                     "fossil fuel it substitutes.",
    "RFNBO_REWARD_APPLIED": "A renewable fuel of non-biological origin counted twice "
                            "towards the energy denominator.",
    "METHANE_SLIP_DOMINATES": "Unburnt methane is a material share of this voyage's "
                              "well-to-wake emissions.",
    "OPS_AVAILABLE_NOT_USED": "The berth had shore power and the ship could take it, "
                              "and did not.",
    "BERTH_ENERGY_SHARE_HIGH": "A large share of the voyage's energy was used "
                               "alongside rather than at sea.",
    "VOYAGE_INTENSITY_ABOVE_LIMIT": "On its own, this voyage's energy is above the "
                                    "year's greenhouse gas intensity limit.",
    "BUNKER_NOTE_MISSING": "A bunker delivery note is missing, so the fuel cannot be "
                           "verified.",
    "SPEED_IMPLAUSIBLE": "The distance and the time at sea imply a speed the ship "
                         "cannot make.",
    "CONSUMPTION_IMPLAUSIBLE": "The fuel reported implies more shaft power than the "
                               "ship has installed.",
    "WIND_REWARD_APPLIED": "The ship's wind propulsion earns a reduction factor on "
                           "its greenhouse gas intensity.",
    "ETS_EXEMPT_BY_TONNAGE": "The ship is below the gross tonnage at which the "
                             "Trading System applies.",
}

SHIP_FLAGS = {
    "CII_RATING_D": "Rated D on attained carbon intensity for the reporting year.",
    "CII_RATING_E": "Rated E: a corrective action plan is owed on this year alone.",
    "CII_CORRECTIVE_PLAN_REQUIRED": "An E, or a third consecutive D, obliges a plan "
                                    "of corrective actions in the ship's management "
                                    "plan.",
    "EEXI_NOT_COMPLIANT": "The attained design index is above the required one.",
    "SHAFT_POWER_LIMIT_WOULD_COMPLY": "A shaft power limitation above the minimum "
                                      "propulsion power would bring the index inside "
                                      "the required value.",
    "MACHINERY_CHANGE_REQUIRED": "No shaft power limitation that leaves the ship "
                                 "able to manoeuvre would bring the index inside the "
                                 "required value.",
    "FUELEU_DEFICIT": "The ship ends the period with a negative compliance balance.",
    "FUELEU_PENALTY_MULTIPLIER_APPLIED": "A second or later consecutive period in "
                                         "deficit, so the penalty rises a tenth for "
                                         "each one.",
    "BORROWING_CANNOT_COVER_DEFICIT": "The deficit is larger than the advance surplus "
                                      "the next period could lend.",
    "BANKED_SURPLUS_APPLIED": "A surplus banked from an earlier period was drawn on.",
    "ETS_ALLOWANCE_SHORTFALL": "Fewer allowances are held than the year's emissions "
                               "require.",
    "ETS_EXEMPT_BY_TONNAGE": "Below the gross tonnage at which the Trading System "
                             "applies.",
    "SHORE_POWER_NOT_FITTED": "A ship type that will be required to connect at berth, "
                              "calling at Union ports without the capability.",
    "MRV_DATA_QUALITY_ISSUE": "At least one voyage would not survive verification.",
    "CANNOT_JOIN_A_POOL": "No valid document of compliance, or an advance surplus "
                          "borrowed in the previous period.",
}

FLAGS = {**VOYAGE_FLAGS, **SHIP_FLAGS}

SEVERITY_OF_FLAG = {
    "CII_RATING_E": "CRITICAL", "CII_CORRECTIVE_PLAN_REQUIRED": "CRITICAL",
    "EEXI_NOT_COMPLIANT": "CRITICAL", "MACHINERY_CHANGE_REQUIRED": "CRITICAL",
    "ETS_ALLOWANCE_SHORTFALL": "CRITICAL", "CONSUMPTION_IMPLAUSIBLE": "CRITICAL",
    "CII_RATING_D": "HIGH", "FUELEU_DEFICIT": "HIGH",
    "FUELEU_PENALTY_MULTIPLIER_APPLIED": "HIGH",
    "BORROWING_CANNOT_COVER_DEFICIT": "HIGH", "MRV_DATA_QUALITY_ISSUE": "HIGH",
    "SPEED_IMPLAUSIBLE": "HIGH", "BUNKER_NOTE_MISSING": "HIGH",
    "UNCERTIFIED_BIOFUEL_DEFAULTED": "HIGH",
    "VOYAGE_INTENSITY_ABOVE_LIMIT": "MEDIUM", "METHANE_SLIP_DOMINATES": "MEDIUM",
    "OPS_AVAILABLE_NOT_USED": "MEDIUM", "SHORE_POWER_NOT_FITTED": "MEDIUM",
    "SHAFT_POWER_LIMIT_WOULD_COMPLY": "MEDIUM", "CANNOT_JOIN_A_POOL": "MEDIUM",
    "BERTH_ENERGY_SHARE_HIGH": "LOW", "SCOPE_SPLIT_APPLIED": "LOW",
    "OUTSIDE_UNION_SCOPE": "LOW", "RFNBO_REWARD_APPLIED": "LOW",
    "WIND_REWARD_APPLIED": "LOW", "ETS_EXEMPT_BY_TONNAGE": "LOW",
    "BANKED_SURPLUS_APPLIED": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

ENGINE_EFFICIENCY_DEFAULT = 0.45


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    reporting_year: int = Field(ge=2024, le=2100)
    cii_reduction_z_pct: float = Field(ge=0, lt=100)
    cii_persistent_d_years: int = Field(ge=1, le=10)
    fueleu_baseline_gco2e_per_mj: float = Field(gt=0)
    fueleu_reduction_pct: float = Field(ge=0, lt=100)
    fueleu_target_gco2e_per_mj: float = Field(gt=0)
    fueleu_penalty_eur_per_tonne_vlsfo: Decimal = Field(gt=0)
    vlsfo_energy_mj_per_tonne: float = Field(gt=0)
    fueleu_consecutive_increment: float = Field(ge=0, le=1)
    borrowing_limit_pct: float = Field(gt=0, le=100)
    borrowing_multiplier: float = Field(ge=1)
    rfnbo_reward_multiplier: float = Field(ge=1)
    rfnbo_reward_until_year: int = Field(ge=2024, le=2100)
    wind_reward_bands: list[list[float]] = Field(min_length=1)
    ets_phase_in_pct: float = Field(gt=0, le=100)
    ets_intra_union_share_pct: float = Field(ge=0, le=100)
    ets_extra_union_share_pct: float = Field(ge=0, le=100)
    ets_at_berth_share_pct: float = Field(ge=0, le=100)
    ets_minimum_gross_tonnage: int = Field(ge=0)
    eua_price_eur: Decimal = Field(gt=0)
    gwp100_ch4: float = Field(gt=0)
    gwp100_n2o: float = Field(gt=0)
    methane_slip_share_limit: float = Field(gt=0, le=1)
    berth_energy_share_limit: float = Field(gt=0, le=1)
    speed_tolerance_knots: float = Field(gt=0)
    power_tolerance_share: float = Field(ge=1)
    engine_efficiency: float = Field(gt=0, lt=1)
    shore_power_ship_types: list[str]
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class ShipType(StrictModel):
    ship_type_id: str
    name: str
    capacity_basis: Literal["DWT", "GT"]
    cii_a: float = Field(gt=0)
    cii_c: float = Field(ge=0)
    capacity_cap: float | None = None
    boundary_d1: float = Field(gt=0)
    boundary_d2: float = Field(gt=0)
    boundary_d3: float = Field(gt=0)
    boundary_d4: float = Field(gt=0)
    eexi_reduction_pct: float = Field(gt=0, lt=100)
    eedi_a: float = Field(gt=0)
    eedi_c: float = Field(ge=0)
    voyages_per_year: int = Field(ge=1)
    note: str


class Fuel(StrictModel):
    fuel_id: str
    name: str
    family: Literal["FOSSIL", "BIO", "RFNBO"]
    lcv_mj_per_g: float = Field(gt=0)
    co2_g_per_g: float = Field(ge=0)
    ch4_g_per_g: float = Field(ge=0)
    n2o_g_per_g: float = Field(ge=0)
    well_to_tank_gco2e_per_mj: float = Field(ge=0)
    needs_certificate: bool
    is_rfnbo: bool
    fallback_fuel_id: str | None = None
    note: str


class Port(StrictModel):
    port_id: str
    name: str
    country: str
    in_union: bool
    shore_power_available: bool
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    note: str


class Ship(StrictModel):
    imo_number: str
    name: str
    ship_type_id: str
    operator: str
    gross_tonnage: float = Field(gt=0)
    deadweight_tonnes: float = Field(gt=0)
    cii_capacity: float = Field(gt=0)
    eexi_capacity: float = Field(gt=0)
    main_engine_kw: float = Field(gt=0)
    shaft_power_limit_kw: float | None = None
    minimum_propulsion_kw: float = Field(gt=0)
    main_sfc_g_per_kwh: float = Field(gt=0)
    auxiliary_sfc_g_per_kwh: float = Field(gt=0)
    main_fuel_id: str
    auxiliary_fuel_id: str
    reference_speed_knots: float = Field(gt=0, le=40)
    built_year: int = Field(ge=1950, le=2100)
    ice_class: str
    wind_propulsion_share: float = Field(ge=0, le=1)
    shore_power_capable: bool
    document_of_compliance_valid: bool
    borrowed_last_period: bool
    previous_cii_ratings: list[str]
    consecutive_deficit_periods: int = Field(ge=0)
    banked_surplus_gco2e: float = Field(ge=0)
    allowances_held: int = Field(ge=0)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


class FuelLine(StrictModel):
    fuel_id: str
    tonnes_at_sea: float = Field(ge=0)
    tonnes_at_berth: float = Field(ge=0)
    certificate_id: str | None = None
    bunker_delivery_note: bool


class Voyage(StrictModel):
    voyage_id: str
    imo_number: str
    departure_port_id: str
    arrival_port_id: str
    departure_utc: datetime
    arrival_utc: datetime
    distance_nm: float = Field(gt=0)
    hours_at_sea: float = Field(gt=0)
    hours_at_berth: float = Field(ge=0)
    shore_power_mwh: float = Field(ge=0)
    cargo_tonnes: float = Field(ge=0)
    fuel_lines: list[FuelLine] = Field(min_length=1)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]

    @field_validator("departure_utc", "arrival_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "voyage time")


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class FuelLineView(BaseModel):
    fuel_id: str
    fuel_name: str
    family: str
    tonnes: float
    tonnes_at_sea: float
    tonnes_at_berth: float
    energy_mj: float
    intensity_gco2e_per_mj: float
    default_applied: bool
    reward_multiplier: float
    certificate_id: str | None
    bunker_delivery_note: bool
    imo_co2_tonnes: float


class ScopeView(BaseModel):
    departure_in_union: bool
    arrival_in_union: bool
    sea_scope_share: float
    berth_scope_share: float
    basis: str


class EnergyView(BaseModel):
    energy_mj: float
    energy_at_berth_mj: float
    berth_energy_share: float
    shore_power_mwh: float
    in_scope_energy_mj: float
    in_scope_energy_rewarded_mj: float
    wind_reward_factor: float


class EmissionsView(BaseModel):
    well_to_wake_tonnes: float
    in_scope_well_to_wake_tonnes: float
    methane_tonnes_co2e: float
    methane_share: float
    imo_co2_tonnes: float
    ghg_intensity_gco2e_per_mj: float
    ghg_intensity_target: float
    compliance_balance_gco2e: float


class TradingSystemView(BaseModel):
    exempt: bool
    phase_in_pct: float
    scope_tonnes: float
    allowance_cost_eur: Decimal


class QualityView(BaseModel):
    average_speed_knots: float
    reference_speed_knots: float
    speed_tolerance_knots: float
    implied_propulsion_kw: float
    installed_power_kw: float
    power_tolerance_share: float
    bunker_notes_complete: bool


class VoyageRow(BaseModel):
    voyage_id: str
    imo_number: str
    ship_name: str
    ship_type_id: str
    operator: str
    departure_port_id: str
    departure_port: str
    arrival_port_id: str
    arrival_port: str
    departure_utc: datetime
    arrival_utc: datetime
    distance_nm: float
    hours_at_sea: float
    hours_at_berth: float
    scope: ScopeView
    energy: EnergyView
    emissions: EmissionsView
    trading_system: TradingSystemView
    quality: QualityView
    fuel_lines: list[FuelLineView]
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class VoyagePage(BaseModel):
    as_of_utc: datetime
    standard: str
    reporting_year: int
    data: list[VoyageRow]
    pagination: PageMeta
    summary: dict[str, Any]


class CarbonIntensityView(BaseModel):
    capacity: float
    capacity_basis: str
    distance_nm: float
    imo_co2_tonnes: float
    attained: float
    reference: float
    required: float
    ratio: float
    rating: Literal["A", "B", "C", "D", "E"]
    boundaries: list[float]
    rating_history: list[str]
    corrective_plan_required: bool


class DesignIndexView(BaseModel):
    attained: float
    required: float
    compliant: bool
    installed_power_kw: float
    minimum_propulsion_kw: float
    limiting_power_kw: float | None
    limitation_available: bool


class FuelEuView(BaseModel):
    in_scope_energy_mj: float
    ghg_intensity_gco2e_per_mj: float
    target_gco2e_per_mj: float
    compliance_balance_gco2e: float
    banked_surplus_gco2e: float
    banked_surplus_used_gco2e: float
    balance_after_banking_gco2e: float
    consecutive_deficit_periods: int
    penalty_multiplier: float
    penalty_eur: Decimal
    borrowing_limit_gco2e: float
    borrowing_would_cover: bool
    poolable: bool
    pool_id: str | None


class ShipTradingSystemView(BaseModel):
    exempt: bool
    scope_tonnes: float
    allowances_required: int
    allowances_held: int
    allowance_shortfall: int
    allowance_cost_eur: Decimal
    shortfall_cost_eur: Decimal


class ShipRow(BaseModel):
    imo_number: str
    name: str
    ship_type_id: str
    ship_type_name: str
    operator: str
    gross_tonnage: float
    deadweight_tonnes: float
    built_year: int
    main_fuel_id: str
    wind_propulsion_share: float
    shore_power_capable: bool
    voyages: int
    union_port_calls: int
    carbon_intensity: CarbonIntensityView
    design_index: DesignIndexView
    fueleu: FuelEuView
    trading_system: ShipTradingSystemView
    voyages_with_data_quality_issues: int
    severity: str | None
    flags: list[str]
    flag_notes: list[str]


class ShipPage(BaseModel):
    as_of_utc: datetime
    standard: str
    reporting_year: int
    data: list[ShipRow]
    pagination: PageMeta
    summary: dict[str, Any]


class PoolRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    pool_id: str = Field(pattern=r"^POOL-[A-Z0-9-]{3,24}$")
    pool_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    imo_number: list[str] = Field(min_length=2, max_length=500)
    use_banked_surplus: bool = True
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "PoolRequest":
        if len(set(self.imo_number)) != len(self.imo_number):
            raise ValueError("imo_number must be distinct")
        return self


class PoolMember(BaseModel):
    imo_number: str
    name: str
    operator: str
    balance_before_gco2e: float
    allocation_gco2e: float
    balance_after_gco2e: float
    penalty_before_eur: Decimal
    penalty_after_eur: Decimal
    penalty_avoided_eur: Decimal
    role: Literal["CONTRIBUTOR", "RECEIVER", "NEUTRAL"]


class PoolResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    pool_id: str
    pool_name: str
    requested_by: str
    decided_at: datetime
    ships: int
    contributors: int
    receivers: int
    surplus_available_gco2e: float
    deficit_to_cover_gco2e: float
    pool_balance_gco2e: float
    surplus_remaining_gco2e: float
    penalty_before_eur: Decimal
    penalty_after_eur: Decimal
    penalty_avoided_eur: Decimal
    implied_value_eur_per_tonne_vlsfo: Decimal
    members: list[PoolMember]
    warnings: list[str]


# =========================================================================== #
# The three regimes' arithmetic                                               #
# =========================================================================== #
def fuel_intensity(fuel: Fuel, certified: bool,
                   fuels: dict[str, Fuel], gwp_ch4: float,
                   gwp_n2o: float) -> tuple[float, bool]:
    """A fuel's well-to-wake intensity in gCO2eq/MJ, and whether a default was used.

    Article 10 of the FuelEU regulation is the part that bites: a fuel claimed as
    renewable without a proof of sustainability is accounted for as the fossil pathway
    it substitutes. A bunker note that says biodiesel is not a biofuel.
    """
    if fuel.needs_certificate and not certified:
        fallback = fuels[fuel.fallback_fuel_id]
        return fuel_intensity(fallback, False, fuels, gwp_ch4, gwp_n2o)[0], True
    tank_to_wake = (fuel.co2_g_per_g + fuel.ch4_g_per_g * gwp_ch4
                    + fuel.n2o_g_per_g * gwp_n2o)
    if fuel.needs_certificate:
        # A certified renewable fuel carries its lifecycle intensity from the proof,
        # and its combustion carbon is not counted again -- but the methane that slips
        # past the cylinder is, because it is methane whatever it was made from.
        slip = (fuel.ch4_g_per_g * gwp_ch4
                + fuel.n2o_g_per_g * gwp_n2o) / fuel.lcv_mj_per_g
        return fuel.well_to_tank_gco2e_per_mj + slip, False
    return fuel.well_to_tank_gco2e_per_mj + tank_to_wake / fuel.lcv_mj_per_g, False


def auxiliary_power_kw(main_engine_kw: float) -> float:
    """The EEDI auxiliary power formula, which is a step function of installed power."""
    if main_engine_kw >= 10000.0:
        return 0.025 * main_engine_kw + 250.0
    return 0.05 * main_engine_kw


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.ship_types = {t.ship_type_id: t
                           for t in parse_rows(ShipType, raw, "ship_types")}
        self.fuels = {f.fuel_id: f for f in parse_rows(Fuel, raw, "fuels")}
        self.ports = {p.port_id: p for p in parse_rows(Port, raw, "ports")}
        self.ships = {s.imo_number: s for s in parse_rows(Ship, raw, "ships")}
        self.voyages = {v.voyage_id: v for v in parse_rows(Voyage, raw, "voyages")}
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.pools: dict[str, dict[str, Any]] = {}
        self.pool_of: dict[str, str] = {}
        self._voyage_rows: dict[str, VoyageRow] = {}
        self._ship_rows: dict[str, ShipRow] = {}

        for ship in self.ships.values():
            if ship.ship_type_id not in self.ship_types:
                raise ValueError(f"{ship.imo_number}: unknown ship type")
            if ship.main_fuel_id not in self.fuels \
                    or ship.auxiliary_fuel_id not in self.fuels:
                raise ValueError(f"{ship.imo_number}: unknown fuel")
        self.by_ship: dict[str, list[Voyage]] = defaultdict(list)
        for voyage in self.voyages.values():
            if voyage.imo_number not in self.ships:
                raise ValueError(f"{voyage.voyage_id}: unknown ship")
            for port_id in (voyage.departure_port_id, voyage.arrival_port_id):
                if port_id not in self.ports:
                    raise ValueError(f"{voyage.voyage_id}: unknown port {port_id}")
            for line in voyage.fuel_lines:
                if line.fuel_id not in self.fuels:
                    raise ValueError(f"{voyage.voyage_id}: unknown fuel")
            self.by_ship[voyage.imo_number].append(voyage)
        for owned in self.by_ship.values():
            owned.sort(key=lambda v: (v.departure_utc, v.voyage_id))

    # ------------------------------------------------------------------ #
    def scope_shares(self, departure: Port, arrival: Port) -> tuple[float, float]:
        """The share of a voyage's energy at sea and at berth that the Union regulates.

        Both ends in the Union is the whole voyage; one end is half of it; neither end
        is none of it. Time at berth counts in full, but only at a Union port.
        """
        policy = self.policy
        if departure.in_union and arrival.in_union:
            sea = policy.ets_intra_union_share_pct / 100.0
        elif departure.in_union or arrival.in_union:
            sea = policy.ets_extra_union_share_pct / 100.0
        else:
            sea = 0.0
        berth = policy.ets_at_berth_share_pct / 100.0 if arrival.in_union else 0.0
        return sea, berth

    def wind_reward_factor(self, share: float) -> float:
        for threshold, factor in self.policy.wind_reward_bands:
            if share >= threshold:
                return factor
        return 1.0

    def cii_reference(self, ship_type: ShipType, capacity: float) -> float:
        """The MEPC.353(78) reference line: a times capacity to the minus c."""
        effective = (min(capacity, ship_type.capacity_cap)
                     if ship_type.capacity_cap else capacity)
        return ship_type.cii_a * effective ** (-ship_type.cii_c)

    def cii_rating(self, attained: float, required: float,
                   ship_type: ShipType) -> str:
        if required <= 0:
            return "E"
        ratio = attained / required
        if ratio < ship_type.boundary_d1:
            return "A"
        if ratio < ship_type.boundary_d2:
            return "B"
        if ratio < ship_type.boundary_d3:
            return "C"
        if ratio < ship_type.boundary_d4:
            return "D"
        return "E"

    def eexi_attained(self, ship: Ship) -> float:
        """Attained EEXI in gCO2 per tonne-mile, from the machinery as installed.

        Where a shaft power limit is fitted it is the limited power, not the installed
        power, that goes into the seventy-five per cent.
        """
        fuel = self.fuels[ship.main_fuel_id]
        auxiliary_fuel = self.fuels[ship.auxiliary_fuel_id]
        available = ship.shaft_power_limit_kw or ship.main_engine_kw
        auxiliary = auxiliary_power_kw(ship.main_engine_kw)
        carbon = (0.75 * available * ship.main_sfc_g_per_kwh * fuel.co2_g_per_g
                  + auxiliary * ship.auxiliary_sfc_g_per_kwh
                  * auxiliary_fuel.co2_g_per_g)
        return carbon / (ship.eexi_capacity * ship.reference_speed_knots)

    def eexi_required(self, ship_type: ShipType, capacity: float) -> float:
        reference = ship_type.eedi_a * capacity ** (-ship_type.eedi_c)
        return reference * (1.0 - ship_type.eexi_reduction_pct / 100.0)

    def limiting_power_kw(self, ship: Ship, required: float) -> float | None:
        """The shaft power that would bring a non-compliant ship inside its index."""
        fuel = self.fuels[ship.main_fuel_id]
        auxiliary_fuel = self.fuels[ship.auxiliary_fuel_id]
        auxiliary = auxiliary_power_kw(ship.main_engine_kw)
        auxiliary_carbon = (auxiliary * ship.auxiliary_sfc_g_per_kwh
                            * auxiliary_fuel.co2_g_per_g)
        budget = (required * ship.eexi_capacity * ship.reference_speed_knots
                  - auxiliary_carbon)
        if budget <= 0:
            return None
        power = budget / (0.75 * ship.main_sfc_g_per_kwh * fuel.co2_g_per_g)
        return min(power, ship.main_engine_kw)

    def penalty_eur(self, balance: float, intensity: float,
                    consecutive: int) -> tuple[Decimal, float]:
        """Article 23: the deficit priced as the fuel it would have taken to close it.

        Dividing the deficit by the intensity turns grams of carbon dioxide equivalent
        into megajoules, and dividing that by the energy in a tonne of very low sulphur
        fuel oil turns it into tonnes. The multiplier rises a tenth for every
        consecutive period a ship has been in deficit.
        """
        policy = self.policy
        multiplier = 1.0 + policy.fueleu_consecutive_increment * max(0, consecutive - 1)
        if balance >= 0 or intensity <= 0:
            return money(Decimal("0")), multiplier
        tonnes = abs(balance) / (intensity * policy.vlsfo_energy_mj_per_tonne)
        amount = (Decimal(str(round(tonnes, 9)))
                  * policy.fueleu_penalty_eur_per_tonne_vlsfo
                  * Decimal(str(multiplier)))
        return money(amount), multiplier

    # ------------------------------------------------------------------ #
    def evaluate_voyage(self, voyage: Voyage) -> dict[str, Any]:
        policy = self.policy
        ship = self.ships[voyage.imo_number]
        departure = self.ports[voyage.departure_port_id]
        arrival = self.ports[voyage.arrival_port_id]
        sea_share, berth_share = self.scope_shares(departure, arrival)
        wind = self.wind_reward_factor(ship.wind_propulsion_share)

        lines: list[FuelLineView] = []
        energy_total = 0.0
        energy_at_berth = 0.0
        well_to_wake_g = 0.0
        methane_g = 0.0
        scoped_energy = 0.0
        scoped_energy_rewarded = 0.0
        scoped_well_to_wake_g = 0.0
        scoped_tank_to_wake_g = 0.0
        defaulted = False
        rewarded = False

        for line in voyage.fuel_lines:
            fuel = self.fuels[line.fuel_id]
            mass_sea_g = line.tonnes_at_sea * 1e6
            mass_berth_g = line.tonnes_at_berth * 1e6
            energy_sea = mass_sea_g * fuel.lcv_mj_per_g
            energy_berth = mass_berth_g * fuel.lcv_mj_per_g
            certified = line.certificate_id is not None
            intensity, used_default = fuel_intensity(
                fuel, certified, self.fuels, policy.gwp100_ch4, policy.gwp100_n2o)
            defaulted = defaulted or used_default
            reward = (policy.rfnbo_reward_multiplier
                      if fuel.is_rfnbo and certified
                      and policy.reporting_year <= policy.rfnbo_reward_until_year
                      else 1.0)
            rewarded = rewarded or reward > 1.0
            # The Trading System rates sustainable biomass and renewable fuels of
            # non-biological origin at zero for carbon dioxide, on the same proof of
            # sustainability that FuelEU asks for -- but it still charges the methane
            # and the nitrous oxide, which are not biogenic whatever the fuel was
            # made from. Without the proof the fuel is charged in full.
            combustion_co2 = (0.0 if fuel.needs_certificate and certified
                              else fuel.co2_g_per_g)
            tank_to_wake_per_g = (combustion_co2
                                  + fuel.ch4_g_per_g * policy.gwp100_ch4
                                  + fuel.n2o_g_per_g * policy.gwp100_n2o)
            in_scope_energy = energy_sea * sea_share + energy_berth * berth_share
            in_scope_mass = mass_sea_g * sea_share + mass_berth_g * berth_share
            energy_total += energy_sea + energy_berth
            energy_at_berth += energy_berth
            well_to_wake_g += intensity * (energy_sea + energy_berth)
            methane_g += (fuel.ch4_g_per_g * policy.gwp100_ch4
                          * (mass_sea_g + mass_berth_g))
            scoped_energy += in_scope_energy
            scoped_energy_rewarded += in_scope_energy * reward
            scoped_well_to_wake_g += intensity * in_scope_energy
            scoped_tank_to_wake_g += tank_to_wake_per_g * in_scope_mass
            lines.append(FuelLineView(
                fuel_id=line.fuel_id, fuel_name=fuel.name, family=fuel.family,
                tonnes=round(line.tonnes_at_sea + line.tonnes_at_berth, 4),
                tonnes_at_sea=line.tonnes_at_sea,
                tonnes_at_berth=line.tonnes_at_berth,
                energy_mj=energy_sea + energy_berth,
                intensity_gco2e_per_mj=intensity, default_applied=used_default,
                reward_multiplier=reward, certificate_id=line.certificate_id,
                bunker_delivery_note=line.bunker_delivery_note,
                imo_co2_tonnes=(mass_sea_g + mass_berth_g) * fuel.co2_g_per_g / 1e6))

        shore_mj = voyage.shore_power_mwh * 3600.0
        energy_total += shore_mj
        energy_at_berth += shore_mj
        scoped_energy += shore_mj * berth_share
        scoped_energy_rewarded += shore_mj * berth_share

        intensity = (scoped_well_to_wake_g / scoped_energy_rewarded * wind
                     if scoped_energy_rewarded > 0 else 0.0)
        target = policy.fueleu_target_gco2e_per_mj
        balance = ((target - intensity) * scoped_energy_rewarded
                   if scoped_energy_rewarded > 0 else 0.0)
        exempt = ship.gross_tonnage < policy.ets_minimum_gross_tonnage
        ets_tonnes = (0.0 if exempt
                      else scoped_tank_to_wake_g / 1e6
                      * policy.ets_phase_in_pct / 100.0)
        hours = max(voyage.hours_at_sea, 1e-9)
        average_speed = voyage.distance_nm / hours
        sea_energy = energy_total - energy_at_berth
        implied_power = sea_energy * policy.engine_efficiency / (hours * 3.6)
        imo_co2 = sum(line.imo_co2_tonnes for line in lines)

        return {
            "ship": ship, "departure": departure, "arrival": arrival, "lines": lines,
            "scope": ScopeView(
                departure_in_union=departure.in_union,
                arrival_in_union=arrival.in_union, sea_scope_share=sea_share,
                berth_scope_share=berth_share,
                basis="Both ends in the Union" if sea_share == 1.0
                else "One end outside the Union" if sea_share > 0
                else "Neither end in the Union"),
            "energy": EnergyView(
                energy_mj=energy_total, energy_at_berth_mj=energy_at_berth,
                berth_energy_share=energy_at_berth / energy_total
                if energy_total else 0.0,
                shore_power_mwh=voyage.shore_power_mwh,
                in_scope_energy_mj=scoped_energy,
                in_scope_energy_rewarded_mj=scoped_energy_rewarded,
                wind_reward_factor=wind),
            "emissions": EmissionsView(
                well_to_wake_tonnes=well_to_wake_g / 1e6,
                in_scope_well_to_wake_tonnes=scoped_well_to_wake_g / 1e6,
                methane_tonnes_co2e=methane_g / 1e6,
                methane_share=methane_g / well_to_wake_g if well_to_wake_g else 0.0,
                imo_co2_tonnes=imo_co2,
                ghg_intensity_gco2e_per_mj=intensity, ghg_intensity_target=target,
                compliance_balance_gco2e=balance),
            "trading_system": TradingSystemView(
                exempt=exempt, phase_in_pct=policy.ets_phase_in_pct,
                scope_tonnes=ets_tonnes,
                allowance_cost_eur=money(Decimal(str(round(ets_tonnes, 6)))
                                         * policy.eua_price_eur)),
            "quality": QualityView(
                average_speed_knots=average_speed,
                reference_speed_knots=ship.reference_speed_knots,
                speed_tolerance_knots=policy.speed_tolerance_knots,
                implied_propulsion_kw=implied_power,
                installed_power_kw=ship.main_engine_kw,
                power_tolerance_share=policy.power_tolerance_share,
                bunker_notes_complete=all(line.bunker_delivery_note
                                          for line in voyage.fuel_lines)),
            "default_applied": defaulted, "reward_applied": rewarded,
            "shore_power_used": voyage.shore_power_mwh > 0,
        }

    def voyage_flags(self, voyage: Voyage, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        ship = view["ship"]
        arrival = view["arrival"]
        scope = view["scope"]
        energy = view["energy"]
        emissions = view["emissions"]
        quality = view["quality"]
        flags: list[str] = []
        if scope.sea_scope_share == 0.0 and scope.berth_scope_share == 0.0:
            flags.append("OUTSIDE_UNION_SCOPE")
        elif scope.sea_scope_share < 1.0:
            flags.append("SCOPE_SPLIT_APPLIED")
        if view["default_applied"]:
            flags.append("UNCERTIFIED_BIOFUEL_DEFAULTED")
        if view["reward_applied"]:
            flags.append("RFNBO_REWARD_APPLIED")
        if emissions.methane_share > policy.methane_slip_share_limit:
            flags.append("METHANE_SLIP_DOMINATES")
        if (arrival.in_union and arrival.shore_power_available
                and ship.shore_power_capable and voyage.hours_at_berth > 0
                and not view["shore_power_used"]):
            flags.append("OPS_AVAILABLE_NOT_USED")
        if energy.berth_energy_share > policy.berth_energy_share_limit:
            flags.append("BERTH_ENERGY_SHARE_HIGH")
        if energy.in_scope_energy_rewarded_mj > 0 \
                and emissions.ghg_intensity_gco2e_per_mj > emissions.ghg_intensity_target:
            flags.append("VOYAGE_INTENSITY_ABOVE_LIMIT")
        if not quality.bunker_notes_complete:
            flags.append("BUNKER_NOTE_MISSING")
        if quality.average_speed_knots > ship.reference_speed_knots \
                + policy.speed_tolerance_knots:
            flags.append("SPEED_IMPLAUSIBLE")
        if quality.implied_propulsion_kw > ship.main_engine_kw \
                * policy.power_tolerance_share:
            flags.append("CONSUMPTION_IMPLAUSIBLE")
        if energy.wind_reward_factor < 1.0:
            flags.append("WIND_REWARD_APPLIED")
        if view["trading_system"].exempt:
            flags.append("ETS_EXEMPT_BY_TONNAGE")
        return sorted(set(flags))

    def voyage_row(self, voyage: Voyage) -> VoyageRow:
        with self.lock:
            cached = self._voyage_rows.get(voyage.voyage_id)
            if cached is None:
                view = self.evaluate_voyage(voyage)
                flags = self.voyage_flags(voyage, view)
                severity = None
                if flags:
                    severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                                   key=lambda s: SEVERITY_RANK[s])
                ship = view["ship"]
                cached = VoyageRow(
                    voyage_id=voyage.voyage_id, imo_number=voyage.imo_number,
                    ship_name=ship.name, ship_type_id=ship.ship_type_id,
                    operator=ship.operator,
                    departure_port_id=voyage.departure_port_id,
                    departure_port=view["departure"].name,
                    arrival_port_id=voyage.arrival_port_id,
                    arrival_port=view["arrival"].name,
                    departure_utc=voyage.departure_utc,
                    arrival_utc=voyage.arrival_utc, distance_nm=voyage.distance_nm,
                    hours_at_sea=voyage.hours_at_sea,
                    hours_at_berth=voyage.hours_at_berth, scope=view["scope"],
                    energy=view["energy"], emissions=view["emissions"],
                    trading_system=view["trading_system"], quality=view["quality"],
                    fuel_lines=view["lines"], severity=severity, flags=flags,
                    flag_notes=[f"{f}: {FLAGS[f]}" for f in flags])
                self._voyage_rows[voyage.voyage_id] = cached
            return cached

    # ------------------------------------------------------------------ #
    def ship_row(self, ship: Ship) -> ShipRow:
        with self.lock:
            cached = self._ship_rows.get(ship.imo_number)
            if cached is None:
                cached = self._build_ship_row(ship)
                self._ship_rows[ship.imo_number] = cached
            return cached

    def _build_ship_row(self, ship: Ship) -> ShipRow:
        policy = self.policy
        ship_type = self.ship_types[ship.ship_type_id]
        owned = self.by_ship.get(ship.imo_number, [])
        rows = [self.voyage_row(v) for v in owned]

        distance = sum(v.distance_nm for v in owned)
        imo_co2 = sum(r.emissions.imo_co2_tonnes for r in rows)
        attained = (imo_co2 * 1e6 / (ship.cii_capacity * distance)
                    if ship.cii_capacity > 0 and distance > 0 else 0.0)
        reference = self.cii_reference(ship_type, ship.cii_capacity)
        required = (1.0 - policy.cii_reduction_z_pct / 100.0) * reference
        rating = self.cii_rating(attained, required, ship_type)
        history = list(ship.previous_cii_ratings) + [rating]
        tail = history[-policy.cii_persistent_d_years:]
        corrective = rating == "E" or (len(tail) == policy.cii_persistent_d_years
                                       and all(r == "D" for r in tail))

        attained_eexi = self.eexi_attained(ship)
        required_eexi = self.eexi_required(ship_type, ship.eexi_capacity)
        limiting = (self.limiting_power_kw(ship, required_eexi)
                    if attained_eexi > required_eexi else None)
        limitation_available = (limiting is not None
                                and limiting >= ship.minimum_propulsion_kw)

        energy = sum(r.energy.in_scope_energy_rewarded_mj for r in rows)
        well_to_wake_g = sum(r.emissions.in_scope_well_to_wake_tonnes * 1e6
                             for r in rows)
        intensity = well_to_wake_g / energy if energy > 0 else 0.0
        # The wind reward is a property of the ship, so it is applied once to the
        # year's intensity rather than voyage by voyage.
        intensity *= self.wind_reward_factor(ship.wind_propulsion_share)
        target = policy.fueleu_target_gco2e_per_mj
        balance = (target - intensity) * energy if energy > 0 else 0.0
        banked_used = min(ship.banked_surplus_gco2e, -balance) if balance < 0 else 0.0
        balance_after = balance + banked_used
        consecutive = ship.consecutive_deficit_periods + (1 if balance_after < 0 else 0)
        penalty, multiplier = self.penalty_eur(balance_after, intensity, consecutive)
        borrowing_limit = policy.borrowing_limit_pct / 100.0 * target * energy

        ets_tonnes = sum(r.trading_system.scope_tonnes for r in rows)
        required_allowances = math.ceil(ets_tonnes - 1e-9) if ets_tonnes > 0 else 0
        shortfall = max(0, required_allowances - ship.allowances_held)
        calls = sum(1 for r in rows if r.scope.berth_scope_share > 0)
        quality = sum(1 for r in rows
                      if {"SPEED_IMPLAUSIBLE", "CONSUMPTION_IMPLAUSIBLE",
                          "BUNKER_NOTE_MISSING"} & set(r.flags))
        poolable = ship.document_of_compliance_valid and not ship.borrowed_last_period

        flags: list[str] = []
        if rating == "D":
            flags.append("CII_RATING_D")
        if rating == "E":
            flags.append("CII_RATING_E")
        if corrective:
            flags.append("CII_CORRECTIVE_PLAN_REQUIRED")
        if attained_eexi > required_eexi:
            flags.append("EEXI_NOT_COMPLIANT")
            flags.append("SHAFT_POWER_LIMIT_WOULD_COMPLY" if limitation_available
                         else "MACHINERY_CHANGE_REQUIRED")
        if balance_after < 0:
            flags.append("FUELEU_DEFICIT")
            if consecutive > 1:
                flags.append("FUELEU_PENALTY_MULTIPLIER_APPLIED")
            if abs(balance_after) > borrowing_limit:
                flags.append("BORROWING_CANNOT_COVER_DEFICIT")
        if banked_used > 0:
            flags.append("BANKED_SURPLUS_APPLIED")
        if shortfall > 0:
            flags.append("ETS_ALLOWANCE_SHORTFALL")
        if ship.gross_tonnage < policy.ets_minimum_gross_tonnage:
            flags.append("ETS_EXEMPT_BY_TONNAGE")
        if ship_type.ship_type_id in policy.shore_power_ship_types \
                and not ship.shore_power_capable and calls > 0:
            flags.append("SHORE_POWER_NOT_FITTED")
        if quality > 0:
            flags.append("MRV_DATA_QUALITY_ISSUE")
        if not poolable:
            flags.append("CANNOT_JOIN_A_POOL")
        flags = sorted(set(flags))
        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                           key=lambda s: SEVERITY_RANK[s])

        return ShipRow(
            imo_number=ship.imo_number, name=ship.name,
            ship_type_id=ship.ship_type_id, ship_type_name=ship_type.name,
            operator=ship.operator, gross_tonnage=ship.gross_tonnage,
            deadweight_tonnes=ship.deadweight_tonnes, built_year=ship.built_year,
            main_fuel_id=ship.main_fuel_id,
            wind_propulsion_share=ship.wind_propulsion_share,
            shore_power_capable=ship.shore_power_capable, voyages=len(owned),
            union_port_calls=calls,
            carbon_intensity=CarbonIntensityView(
                capacity=ship.cii_capacity, capacity_basis=ship_type.capacity_basis,
                distance_nm=distance, imo_co2_tonnes=imo_co2, attained=attained,
                reference=reference, required=required,
                ratio=attained / required if required > 0 else 0.0, rating=rating,
                boundaries=[ship_type.boundary_d1, ship_type.boundary_d2,
                            ship_type.boundary_d3, ship_type.boundary_d4],
                rating_history=history, corrective_plan_required=corrective),
            design_index=DesignIndexView(
                attained=attained_eexi, required=required_eexi,
                compliant=attained_eexi <= required_eexi,
                installed_power_kw=ship.main_engine_kw,
                minimum_propulsion_kw=ship.minimum_propulsion_kw,
                limiting_power_kw=limiting,
                limitation_available=limitation_available),
            fueleu=FuelEuView(
                in_scope_energy_mj=energy, ghg_intensity_gco2e_per_mj=intensity,
                target_gco2e_per_mj=target, compliance_balance_gco2e=balance,
                banked_surplus_gco2e=ship.banked_surplus_gco2e,
                banked_surplus_used_gco2e=banked_used,
                balance_after_banking_gco2e=balance_after,
                consecutive_deficit_periods=consecutive,
                penalty_multiplier=multiplier, penalty_eur=penalty,
                borrowing_limit_gco2e=borrowing_limit,
                borrowing_would_cover=balance_after >= 0
                or abs(balance_after) <= borrowing_limit,
                poolable=poolable, pool_id=self.pool_of.get(ship.imo_number)),
            trading_system=ShipTradingSystemView(
                exempt=ship.gross_tonnage < policy.ets_minimum_gross_tonnage,
                scope_tonnes=ets_tonnes, allowances_required=required_allowances,
                allowances_held=ship.allowances_held, allowance_shortfall=shortfall,
                allowance_cost_eur=money(Decimal(required_allowances)
                                         * policy.eua_price_eur),
                shortfall_cost_eur=money(Decimal(shortfall) * policy.eua_price_eur)),
            voyages_with_data_quality_issues=quality, severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags])


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    idempotency: IdempotencyCache
    payloads: dict[str, str]
    rate_limiter: RateLimiter
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    state.rate_limiter = rate_limiter
    state.started_at = utcnow()
    logger.info("Loaded %d voyages by %d ships at %d ports",
                len(state.engine.voyages), len(state.engine.ships),
                len(state.engine.ports))
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set MARDEC_API_KEYS.")
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 404: {"model": ErrorEnvelope},
                         409: {"model": ErrorEnvelope}, 413: {"model": ErrorEnvelope},
                         422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "voyages": len(engine.voyages), "ships": len(engine.ships),
            "ship_types": len(engine.ship_types), "fuels": len(engine.fuels),
            "ports": len(engine.ports),
            "reporting_year": engine.policy.reporting_year,
            "as_of_utc": engine.as_of.isoformat(),
            "pools_recorded": len(engine.pools),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/voyages/compliance                                               #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/voyages/compliance", response_model=VoyagePage, tags=["voyages"])
def voyages_compliance(
    _: Annotated[str, Depends(require_api_key)],
    imo_number: Annotated[list[str] | None, Query(max_length=60)] = None,
    ship_type_id: Annotated[list[str] | None, Query(max_length=12)] = None,
    operator: Annotated[list[str] | None, Query(max_length=12)] = None,
    port_id: Annotated[list[str] | None, Query(max_length=48)] = None,
    fuel_id: Annotated[list[str] | None, Query(max_length=16)] = None,
    flag: Annotated[list[str] | None, Query(max_length=15)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    in_union_scope: Annotated[bool | None, Query()] = None,
    shore_power_used: Annotated[bool | None, Query()] = None,
    above_intensity_limit: Annotated[bool | None, Query()] = None,
    min_distance_nm: Annotated[float | None, Query(ge=0, le=30000)] = None,
    sort_by: Annotated[Literal["intensity", "distance", "ets_tonnes", "energy",
                               "balance", "voyage_id"], Query()] = "intensity",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> VoyagePage:
    engine = state.engine
    for value, known, code, label in (
            (imo_number, engine.ships, "SHIP_NOT_FOUND", "ship"),
            (ship_type_id, engine.ship_types, "SHIP_TYPE_NOT_FOUND", "ship type"),
            (port_id, engine.ports, "PORT_NOT_FOUND", "port"),
            (fuel_id, engine.fuels, "FUEL_NOT_FOUND", "fuel")):
        if value:
            unknown = sorted(set(value) - set(known))
            if unknown:
                raise api_error(404, code, f"Unknown {label}.",
                                {"unknown": unknown, "known": sorted(known)[:20]})
    if flag:
        unknown_flag = sorted(set(flag) - set(VOYAGE_FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown voyage flag.",
                            {"unknown": unknown_flag, "known": sorted(VOYAGE_FLAGS)})

    rows = [engine.voyage_row(v) for v in engine.voyages.values()]
    all_rows = list(rows)
    if imo_number:
        rows = [r for r in rows if r.imo_number in set(imo_number)]
    if ship_type_id:
        rows = [r for r in rows if r.ship_type_id in set(ship_type_id)]
    if operator:
        rows = [r for r in rows if r.operator in set(operator)]
    if port_id:
        wanted = set(port_id)
        rows = [r for r in rows
                if r.departure_port_id in wanted or r.arrival_port_id in wanted]
    if fuel_id:
        wanted_fuel = set(fuel_id)
        rows = [r for r in rows
                if wanted_fuel & {line.fuel_id for line in r.fuel_lines}]
    if flag:
        wanted_flag = set(flag)
        rows = [r for r in rows if wanted_flag & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if in_union_scope is not None:
        rows = [r for r in rows
                if (r.energy.in_scope_energy_mj > 0) is in_union_scope]
    if shore_power_used is not None:
        rows = [r for r in rows
                if (r.energy.shore_power_mwh > 0) is shore_power_used]
    if above_intensity_limit is not None:
        rows = [r for r in rows
                if ("VOYAGE_INTENSITY_ABOVE_LIMIT" in r.flags) is above_intensity_limit]
    if min_distance_nm is not None:
        rows = [r for r in rows if r.distance_nm >= min_distance_nm]

    keys = {
        "intensity": lambda r: (r.emissions.ghg_intensity_gco2e_per_mj,),
        "distance": lambda r: (r.distance_nm,),
        "ets_tonnes": lambda r: (r.trading_system.scope_tonnes,),
        "energy": lambda r: (r.energy.energy_mj,),
        "balance": lambda r: (r.emissions.compliance_balance_gco2e,),
        "voyage_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.voyage_id)
    if sort_by != "voyage_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return VoyagePage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                      reporting_year=engine.policy.reporting_year, data=window,
                      pagination=meta,
                      summary=voyage_summary(engine, rows, all_rows))


def voyage_summary(engine: Engine, rows: list[VoyageRow],
                   all_rows: list[VoyageRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    by_type: dict[str, int] = defaultdict(int)
    by_fuel: dict[str, float] = defaultdict(float)
    distance = 0.0
    energy = 0.0
    scoped_energy = 0.0
    scoped_wtw = 0.0
    ets_tonnes = 0.0
    cost = Decimal("0")
    intensities: list[float] = []
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        by_type[row.ship_type_id] += 1
        for line in row.fuel_lines:
            by_fuel[line.fuel_id] += line.tonnes
        distance += row.distance_nm
        energy += row.energy.energy_mj
        scoped_energy += row.energy.in_scope_energy_rewarded_mj
        scoped_wtw += row.emissions.in_scope_well_to_wake_tonnes * 1e6
        ets_tonnes += row.trading_system.scope_tonnes
        cost += row.trading_system.allowance_cost_eur
        if row.energy.in_scope_energy_rewarded_mj > 0:
            intensities.append(row.emissions.ghg_intensity_gco2e_per_mj)
    intensities.sort()
    return {
        "voyages": len(rows),
        "voyages_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "distance_nm": round(distance, 1),
        "energy_mj": round(energy, 1),
        "in_scope_energy_mj": round(scoped_energy, 1),
        "fleet_ghg_intensity_gco2e_per_mj":
            round(scoped_wtw / scoped_energy, 6) if scoped_energy > 0 else None,
        "ghg_intensity_target": engine.policy.fueleu_target_gco2e_per_mj,
        "ets_scope_tonnes": round(ets_tonnes, 3),
        "allowance_cost_eur": str(money(cost)),
        "voyage_intensity": {
            "p10": round(intensities[int(0.10 * (len(intensities) - 1))], 4)
            if intensities else None,
            "median": round(intensities[len(intensities) // 2], 4)
            if intensities else None,
            "p90": round(intensities[int(0.90 * (len(intensities) - 1))], 4)
            if intensities else None},
        "by_ship_type": dict(sorted(by_type.items())),
        "fuel_tonnes": {k: round(v, 2) for k, v in sorted(by_fuel.items())},
        "explanation":
            "The Trading System counts what comes out of the funnel; FuelEU counts "
            "the whole life of the fuel, which is why a certified biofuel helps one "
            "and not the other, and why methane that never burnt at all is the "
            "largest single term on an Otto-cycle gas carrier.",
        "flag_catalogue": dict(sorted(VOYAGE_FLAGS.items())),
        "flag_severity": {k: SEVERITY_OF_FLAG[k] for k in sorted(VOYAGE_FLAGS)},
    }


# --------------------------------------------------------------------------- #
# GET /api/v1/ships/standing                                                   #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/ships/standing", response_model=ShipPage, tags=["ships"])
def ships_standing(
    _: Annotated[str, Depends(require_api_key)],
    imo_number: Annotated[list[str] | None, Query(max_length=60)] = None,
    ship_type_id: Annotated[list[str] | None, Query(max_length=12)] = None,
    operator: Annotated[list[str] | None, Query(max_length=12)] = None,
    rating: Annotated[list[Literal["A", "B", "C", "D", "E"]] | None, Query()] = None,
    flag: Annotated[list[str] | None, Query(max_length=16)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    eexi_compliant: Annotated[bool | None, Query()] = None,
    in_deficit: Annotated[bool | None, Query()] = None,
    poolable: Annotated[bool | None, Query()] = None,
    min_penalty_eur: Annotated[float | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["penalty", "balance", "cii_ratio", "intensity",
                               "ets_tonnes", "imo_number"], Query()] = "penalty",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ShipPage:
    engine = state.engine
    if imo_number:
        unknown = sorted(set(imo_number) - set(engine.ships))
        if unknown:
            raise api_error(404, "SHIP_NOT_FOUND", "Unknown ship.",
                            {"unknown": unknown})
    if ship_type_id:
        unknown_type = sorted(set(ship_type_id) - set(engine.ship_types))
        if unknown_type:
            raise api_error(404, "SHIP_TYPE_NOT_FOUND", "Unknown ship type.",
                            {"unknown": unknown_type,
                             "known": sorted(engine.ship_types)})
    if flag:
        unknown_flag = sorted(set(flag) - set(SHIP_FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown ship flag.",
                            {"unknown": unknown_flag, "known": sorted(SHIP_FLAGS)})

    rows = [engine.ship_row(s) for s in engine.ships.values()]
    all_rows = list(rows)
    if imo_number:
        rows = [r for r in rows if r.imo_number in set(imo_number)]
    if ship_type_id:
        rows = [r for r in rows if r.ship_type_id in set(ship_type_id)]
    if operator:
        rows = [r for r in rows if r.operator in set(operator)]
    if rating:
        rows = [r for r in rows if r.carbon_intensity.rating in set(rating)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if eexi_compliant is not None:
        rows = [r for r in rows if r.design_index.compliant is eexi_compliant]
    if in_deficit is not None:
        rows = [r for r in rows
                if (r.fueleu.balance_after_banking_gco2e < 0) is in_deficit]
    if poolable is not None:
        rows = [r for r in rows if r.fueleu.poolable is poolable]
    if min_penalty_eur is not None:
        rows = [r for r in rows
                if float(r.fueleu.penalty_eur) >= min_penalty_eur]

    keys = {
        "penalty": lambda r: (float(r.fueleu.penalty_eur),),
        "balance": lambda r: (r.fueleu.balance_after_banking_gco2e,),
        "cii_ratio": lambda r: (r.carbon_intensity.ratio,),
        "intensity": lambda r: (r.fueleu.ghg_intensity_gco2e_per_mj,),
        "ets_tonnes": lambda r: (r.trading_system.scope_tonnes,),
        "imo_number": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.imo_number)
    if sort_by != "imo_number":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    ratings: dict[str, int] = defaultdict(int)
    by_type: dict[str, int] = defaultdict(int)
    penalty = Decimal("0")
    allowance_cost = Decimal("0")
    shortfall_cost = Decimal("0")
    surplus = 0.0
    deficit = 0.0
    scoped_energy = 0.0
    scoped_wtw = 0.0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        ratings[row.carbon_intensity.rating] += 1
        by_type[row.ship_type_id] += 1
        penalty += row.fueleu.penalty_eur
        allowance_cost += row.trading_system.allowance_cost_eur
        shortfall_cost += row.trading_system.shortfall_cost_eur
        balance = row.fueleu.balance_after_banking_gco2e
        if balance >= 0:
            surplus += balance
        else:
            deficit += -balance
        scoped_energy += row.fueleu.in_scope_energy_mj
        scoped_wtw += (row.fueleu.ghg_intensity_gco2e_per_mj
                       * row.fueleu.in_scope_energy_mj)
    return ShipPage(
        as_of_utc=engine.as_of, standard=engine.policy.standard,
        reporting_year=engine.policy.reporting_year, data=window, pagination=meta,
        summary={
            "ships": len(rows),
            "ships_before_filters": len(all_rows),
            "flags": dict(sorted(flag_counts.items())),
            "ratings": dict(sorted(ratings.items())),
            "by_ship_type": dict(sorted(by_type.items())),
            "fleet_ghg_intensity_gco2e_per_mj":
                round(scoped_wtw / scoped_energy, 6) if scoped_energy > 0 else None,
            "ghg_intensity_target": engine.policy.fueleu_target_gco2e_per_mj,
            "surplus_gco2e": round(surplus, 1),
            "deficit_gco2e": round(deficit, 1),
            "net_balance_gco2e": round(surplus - deficit, 1),
            "penalty_eur": str(money(penalty)),
            "allowance_cost_eur": str(money(allowance_cost)),
            "shortfall_cost_eur": str(money(shortfall_cost)),
            "explanation":
                "A fleet in net surplus can still pay penalties, because the balance "
                "is a property of a ship and crosses to another only through a pool. "
                "The surplus and the deficit here are the two sides counted apart for "
                "that reason.",
            "flag_catalogue": dict(sorted(SHIP_FLAGS.items())),
            "flag_severity": {k: SEVERITY_OF_FLAG[k] for k in sorted(SHIP_FLAGS)},
        })


# --------------------------------------------------------------------------- #
# POST /api/v1/fueleu/pool                                                     #
# --------------------------------------------------------------------------- #
@app.post("/api/v1/fueleu/pool", response_model=PoolResponse, tags=["pooling"])
def fueleu_pool(req: PoolRequest,
                actor: Annotated[str, Depends(require_api_key)]) -> PoolResponse:
    engine = state.engine
    policy = engine.policy
    key = str(req.request_id)
    state.rate_limiter.hit(actor)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if state.payloads.get(key) != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was used with a different payload.",
                            {"request_id": key})
        return cached.model_copy(update={"idempotent_replay": True})

    unknown = sorted(set(req.imo_number) - set(engine.ships))
    if unknown:
        raise api_error(404, "SHIP_NOT_FOUND", "Unknown ship.", {"unknown": unknown})
    if len(req.imo_number) > settings.max_pool_ships:
        raise api_error(413, "TOO_MANY_SHIPS",
                        f"At most {settings.max_pool_ships} ships in one pool.",
                        {"requested": len(req.imo_number)})

    with engine.lock:
        if req.mode == "COMMIT" and req.pool_id in engine.pools:
            previous = engine.pools[req.pool_id]
            raise api_error(409, "POOL_ALREADY_COMMITTED",
                            "This pool has already been registered.",
                            {"pool_id": req.pool_id,
                             "decided_at": previous["decided_at"]})

        rows = [engine.ship_row(engine.ships[imo]) for imo in sorted(req.imo_number)]
        barred = [r.imo_number for r in rows if not r.fueleu.poolable]
        if barred:
            raise api_error(422, "SHIP_CANNOT_POOL",
                            "A ship without a valid document of compliance, or that "
                            "borrowed an advance surplus in the previous period, "
                            "cannot join a pool.", {"ships": barred})
        already = sorted(r.imo_number for r in rows
                         if engine.pool_of.get(r.imo_number)
                         and engine.pool_of[r.imo_number] != req.pool_id)
        if already:
            raise api_error(409, "SHIP_ALREADY_POOLED",
                            "A ship may belong to only one pool in a reporting "
                            "period.",
                            {"ships": already,
                             "pools": {imo: engine.pool_of[imo] for imo in already}})
        out_of_scope = [r.imo_number for r in rows
                        if r.fueleu.in_scope_energy_mj <= 0]
        if out_of_scope:
            raise api_error(422, "SHIP_OUT_OF_SCOPE",
                            "A ship with no energy in Union scope has no compliance "
                            "balance to pool.", {"ships": out_of_scope})

        balances = {}
        for row in rows:
            balance = (row.fueleu.balance_after_banking_gco2e
                       if req.use_banked_surplus
                       else row.fueleu.compliance_balance_gco2e)
            balances[row.imo_number] = balance
        total = sum(balances.values())
        if total <= 0:
            raise api_error(422, "POOL_IN_DEFICIT",
                            "A pool's total compliance balance must be positive; "
                            "this one is not.",
                            {"pool_balance_gco2e": round(total, 3),
                             "shortfall_gco2e": round(-total, 3)})

        surplus_total = sum(v for v in balances.values() if v > 0)
        deficit_total = sum(-v for v in balances.values() if v < 0)
        members: list[PoolMember] = []
        penalty_before = Decimal("0")
        penalty_after = Decimal("0")
        contributors = 0
        receivers = 0
        for row in rows:
            ship = engine.ships[row.imo_number]
            balance = balances[row.imo_number]
            if balance < 0:
                # Article 21: a ship leaves a pool with its deficit cleared, so the
                # whole of it is covered before any surplus is left where it was.
                allocation = -balance
                role = "RECEIVER"
                receivers += 1
            elif balance > 0 and surplus_total > 0:
                allocation = -deficit_total * (balance / surplus_total)
                role = "CONTRIBUTOR" if deficit_total > 0 else "NEUTRAL"
                contributors += 1 if deficit_total > 0 else 0
            else:
                allocation = 0.0
                role = "NEUTRAL"
            after = balance + allocation
            before_penalty, _ = engine.penalty_eur(
                balance, row.fueleu.ghg_intensity_gco2e_per_mj,
                ship.consecutive_deficit_periods + (1 if balance < 0 else 0))
            after_penalty, _ = engine.penalty_eur(
                after, row.fueleu.ghg_intensity_gco2e_per_mj,
                ship.consecutive_deficit_periods + (1 if after < 0 else 0))
            penalty_before += before_penalty
            penalty_after += after_penalty
            members.append(PoolMember(
                imo_number=row.imo_number, name=row.name, operator=row.operator,
                balance_before_gco2e=balance, allocation_gco2e=allocation,
                balance_after_gco2e=after, penalty_before_eur=before_penalty,
                penalty_after_eur=after_penalty,
                penalty_avoided_eur=money(before_penalty - after_penalty), role=role))

        avoided = money(penalty_before - penalty_after)
        covered_tonnes = (deficit_total / policy.vlsfo_energy_mj_per_tonne
                          / policy.fueleu_target_gco2e_per_mj)
        implied = (money(avoided / Decimal(str(round(covered_tonnes, 9))))
                   if covered_tonnes > 1e-12 else money(Decimal("0")))
        warnings: list[str] = []
        if deficit_total == 0:
            warnings.append("Every ship in this pool is already in surplus, so the "
                            "pool moves nothing and avoids nothing.")
        if surplus_total - deficit_total < surplus_total * 0.05 and deficit_total > 0:
            warnings.append("The pool clears its deficits with little to spare; one "
                            "more ship in deficit would make it invalid.")
        if not req.use_banked_surplus:
            warnings.append("Banked surplus was excluded, so the balances pooled are "
                            "larger deficits than the ships actually carry.")

        response = PoolResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", pool_id=req.pool_id,
            pool_name=req.pool_name, requested_by=req.requested_by,
            decided_at=utcnow(), ships=len(rows), contributors=contributors,
            receivers=receivers, surplus_available_gco2e=round(surplus_total, 3),
            deficit_to_cover_gco2e=round(deficit_total, 3),
            pool_balance_gco2e=round(total, 3),
            surplus_remaining_gco2e=round(surplus_total - deficit_total, 3),
            penalty_before_eur=money(penalty_before),
            penalty_after_eur=money(penalty_after), penalty_avoided_eur=avoided,
            implied_value_eur_per_tonne_vlsfo=implied, members=members,
            warnings=warnings)

        if req.mode == "COMMIT":
            engine.pools[req.pool_id] = {
                "pool_id": req.pool_id, "pool_name": req.pool_name,
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by, "request_id": key, "actor": actor,
                "ships": sorted(req.imo_number)}
            for imo in req.imo_number:
                engine.pool_of[imo] = req.pool_id
                engine._ship_rows.pop(imo, None)

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("pool %s id=%s mode=%s ships=%d avoided=%s actor=%s", key,
                req.pool_id, req.mode, len(rows), avoided, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
