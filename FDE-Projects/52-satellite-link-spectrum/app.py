"""
Satellite Constellation Link Budgets, Interference Coordination & Pass Scheduling
=================================================================================

A service over a satellite network: 5,000 planned contacts between 520
spacecraft and 48 ground stations, across 7 frequency bands and 16 modulation
and coding schemes.

What it is for
--------------
Three questions that are always asked separately and always answer each
other. Will the link close? Will it interfere with somebody else's? And can
the ground segment actually fit it in?

The order that matters
----------------------
The commonest way to get a link budget wrong is to subtract the rain fade
exceeded one hundredth of the year from every budget. That designs every link
for 99.99 per cent availability, and above Ku in the tropics that fade is tens
of decibels, so nothing ever closes and the numbers stop meaning anything. The
honest order is the other way round: **close the link in clear sky, then ask
what share of the year the margin covers the fade.** Rain is an availability
question, not a loss term.

What it computes
----------------
* **Geometry.** The exact spherical slant range, not the small-angle
  approximation: at ten degrees the difference is hundreds of kilometres and
  more than a decibel.
* **Propagation.** Free-space loss, gaseous absorption scaled by elevation,
  and the ITU-R P.618 rain model -- specific attenuation from P.838, the slant
  path up to the P.839 rain height, and the horizontal reduction factor for a
  cell that does not cover the whole path. The availability is then found by
  bisecting the fade distribution for the exceedance the margin buys.
* **The link.** Carrier to noise density, energy per symbol, and the margin
  against what the modulation needs -- then again with interference folded in.
* **Interference.** The S.465 reference sidelobe pattern against the
  topocentric separation, the aggregate interference power, the rise in the
  victim's noise temperature that triggers coordination, and the carrier to
  noise-plus-interference that results.
* **The regulator.** Power flux-density at the surface in the band's own
  reference bandwidth, against a limit that ramps with the arrival angle, and
  the geostationary-arc exclusion that a non-geostationary system has to
  respect.
* **The ground segment.** Which contacts actually fit on the antennas there
  are, with slew and setup between them.

Endpoints
---------
GET  /api/v1/links/budget            Per-contact link budget and findings.
POST /api/v1/passes/schedule         Fit the contacts onto the antennas.
GET  /api/v1/spectrum/coordination   Interference roll-up and coordination triggers.
GET  /health                         Liveness and readiness.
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
from datetime import datetime, timedelta, timezone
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
DEV_API_KEY = "dev-satlink-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``SATLINK_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="SATLINK_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set SATLINK_API_KEYS.")


class Settings(ServiceSettings):
    dataset_path: Path = BASE_DIR / "constellation_ops.json"
    max_schedule_contacts: int = Field(default=2000, ge=1, le=20_000)
    max_coordination_rows: int = Field(default=400, ge=1, le=5000)


settings = Settings()
logger = configure_logging("satlink")

FLAGS = {
    "LINK_MARGIN_NEGATIVE": "The link does not close even in clear sky.",
    "MARGIN_BELOW_POLICY": "It closes, but with less margin than the operator requires.",
    "AVAILABILITY_TARGET_MISSED": "The margin does not cover the fade for as much of the "
                                  "year as the station is held to.",
    "RAIN_FADE_DOMINATES": "The fade at the target availability is most of what the margin "
                           "is for; this link is sized by weather, not by distance.",
    "BELOW_ELEVATION_MASK": "The contact is planned below the station's horizon mask.",
    "GROUND_STATION_KEYHOLE": "Near the zenith an elevation-over-azimuth mount cannot slew "
                              "fast enough to track.",
    "COORDINATION_REQUIRED": "The interference raises the victim receiver's noise "
                             "temperature past the threshold that obliges coordination.",
    "INTERFERENCE_DEGRADES_MARGIN": "Interference costs this link a material part of its "
                                    "margin.",
    "GSO_ARC_EXCLUSION_VIOLATED": "A non-geostationary transmission inside the exclusion "
                                  "angle around the geostationary arc.",
    "DOPPLER_EXCEEDS_TRACKING": "The Doppler shift is outside what the receiver can "
                                "follow.",
    "BANDWIDTH_INSUFFICIENT": "The occupied bandwidth does not fit in the channel "
                              "allocated.",
    "CONTACT_TOO_SHORT_FOR_VOLUME": "The pass cannot move the data it is being asked to "
                                    "move.",
    "MODCOD_TOO_AGGRESSIVE": "The modulation needs more energy per symbol than the link "
                             "has at its target availability; a lower one would close.",
    "MODCOD_TOO_CONSERVATIVE": "There is enough margin for a materially faster modulation; "
                               "capacity is being left on the table.",
    "POINTING_LOSS_EXCESSIVE": "More pointing loss than the budget allows for.",
    "BAND_NOT_SUPPORTED_BY_STATION": "The station has no equipment for this band.",
    "EIRP_EXCEEDS_LICENCE": "At the reference carrier width, the power exceeds what the "
                            "licence permits.",
    "PFD_LIMIT_EXCEEDED": "The flux at the surface exceeds the limit for this band at this "
                          "arrival angle.",
    "STATION_ANTENNAS_OVERSUBSCRIBED": "More contacts overlap at this station than it has "
                                       "antennas.",
    "SPACECRAFT_DOUBLE_BOOKED": "The same spacecraft is planned at two stations at once.",
}

SEVERITY_OF_FLAG = {
    "LINK_MARGIN_NEGATIVE": "CRITICAL", "BELOW_ELEVATION_MASK": "CRITICAL",
    "BAND_NOT_SUPPORTED_BY_STATION": "CRITICAL", "GSO_ARC_EXCLUSION_VIOLATED": "CRITICAL",
    "EIRP_EXCEEDS_LICENCE": "CRITICAL", "PFD_LIMIT_EXCEEDED": "CRITICAL",
    "SPACECRAFT_DOUBLE_BOOKED": "CRITICAL",
    "MARGIN_BELOW_POLICY": "HIGH", "AVAILABILITY_TARGET_MISSED": "HIGH",
    "COORDINATION_REQUIRED": "HIGH", "DOPPLER_EXCEEDS_TRACKING": "HIGH",
    "BANDWIDTH_INSUFFICIENT": "HIGH", "MODCOD_TOO_AGGRESSIVE": "HIGH",
    "STATION_ANTENNAS_OVERSUBSCRIBED": "HIGH", "GROUND_STATION_KEYHOLE": "MEDIUM",
    "INTERFERENCE_DEGRADES_MARGIN": "MEDIUM", "CONTACT_TOO_SHORT_FOR_VOLUME": "MEDIUM",
    "POINTING_LOSS_EXCESSIVE": "MEDIUM", "RAIN_FADE_DOMINATES": "LOW",
    "MODCOD_TOO_CONSERVATIVE": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# A contact that fails one of these cannot be scheduled at all: the problem is not
# contention for an antenna, it is that the contact would not work if it had one.
INFEASIBLE_FLAGS = ("LINK_MARGIN_NEGATIVE", "BELOW_ELEVATION_MASK",
                    "BAND_NOT_SUPPORTED_BY_STATION", "BANDWIDTH_INSUFFICIENT",
                    "GSO_ARC_EXCLUSION_VIOLATED", "EIRP_EXCEEDS_LICENCE",
                    "PFD_LIMIT_EXCEEDED", "DOPPLER_EXCEEDS_TRACKING")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    earth_radius_km: float = Field(gt=0)
    boltzmann_dbw_k_hz: float
    speed_of_light_km_s: float = Field(gt=0)
    geostationary_altitude_km: float = Field(gt=0)
    margin_floor_db: float = Field(ge=0)
    coordination_delta_t_over_t_pct: float = Field(gt=0)
    gso_arc_exclusion_deg: float = Field(ge=0)
    doppler_tracking_khz: float = Field(gt=0)
    keyhole_elevation_deg: float = Field(gt=0, le=90)
    pointing_loss_max_db: float = Field(ge=0)
    antenna_setup_seconds: int = Field(ge=0)
    eirp_reference_bandwidth_mhz: float = Field(gt=0)
    pfd_ramp_low_deg: float = Field(ge=0, le=90)
    pfd_ramp_high_deg: float = Field(ge=0, le=90)
    pfd_ramp_db: float = Field(ge=0)
    modcod_headroom_wasted_db: float = Field(ge=0)
    interference_degradation_db: float = Field(ge=0)
    rain_sizes_link_share: float = Field(gt=0, le=10)
    availability_search_low_pct: float = Field(gt=0, lt=100)
    availability_search_high_pct: float = Field(gt=0, lt=100)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class Band(StrictModel):
    band: str
    uplink_ghz: float = Field(gt=0)
    downlink_ghz: float = Field(gt=0)
    rain_coefficient_k: float = Field(gt=0)
    rain_coefficient_alpha: float = Field(gt=0)
    zenith_gaseous_attenuation_db: float = Field(ge=0)
    shared_with_gso_arc: bool
    pfd_limit_dbw_m2: float
    pfd_reference_bandwidth_hz: float = Field(gt=0)
    note: str


class Modcod(StrictModel):
    modcod: str
    bits_per_symbol: float = Field(gt=0)
    required_es_n0_db: float
    note: str


class Spacecraft(StrictModel):
    spacecraft_id: str
    name: str
    constellation: str
    operator: str
    altitude_km: float = Field(gt=0)
    inclination_deg: float = Field(ge=0, le=180)
    geostationary: bool
    primary_band: str
    transmit_eirp_dbw: float
    licensed_max_eirp_dbw: float
    receive_g_over_t_db_k: float
    antenna_diameter_m: float = Field(gt=0)
    beams: int = Field(ge=1)
    launched_year: int = Field(ge=1957, le=2200)
    eirp_reference_bandwidth_mhz: float = Field(gt=0)
    note: str


class GroundStation(StrictModel):
    station_id: str
    name: str
    latitude_deg: float = Field(ge=-90, le=90)
    longitude_deg: float = Field(ge=-180, le=180)
    height_km: float = Field(ge=0)
    antenna_diameter_m: float = Field(gt=0)
    antenna_efficiency: float = Field(gt=0, le=1)
    transmit_eirp_dbw: float
    system_noise_temperature_k: float = Field(gt=0)
    minimum_elevation_deg: float = Field(ge=0, le=90)
    supported_bands: list[str] = Field(min_length=1)
    antennas: int = Field(ge=1)
    rain_rate_001_mm_h: float = Field(gt=0)
    availability_target_pct: float = Field(gt=0, lt=100)
    doppler_tracking_khz: float = Field(gt=0)
    note: str


class Interferer(StrictModel):
    spacecraft_id: str
    geostationary: bool
    topocentric_separation_deg: float = Field(gt=0, le=180)
    eirp_density_dbw_hz: float
    slant_range_km: float = Field(gt=0)


class Link(StrictModel):
    link_id: str
    spacecraft_id: str
    station_id: str
    service: str
    band: str
    direction: Literal["UPLINK", "DOWNLINK"]
    frequency_ghz: float = Field(gt=0)
    modcod: str
    bandwidth_mhz: float = Field(gt=0)
    symbol_rate_msps: float = Field(gt=0)
    roll_off: float = Field(gt=0, lt=1)
    elevation_deg: float = Field(gt=0, le=90)
    transmit_eirp_dbw: float
    pointing_loss_db: float = Field(ge=0)
    polarisation_loss_db: float = Field(ge=0)
    implementation_loss_db: float = Field(ge=0)
    rain_rate_mm_h: float = Field(ge=0)
    radial_velocity_km_s: float
    gso_arc_separation_deg: float = Field(ge=0, le=180)
    interferers: list[Interferer]
    contact_start_utc: datetime
    contact_duration_s: int = Field(gt=0)
    data_volume_gb: float = Field(gt=0)
    priority: int = Field(ge=1, le=4)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]

    @field_validator("contact_start_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "contact_start_utc")


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class GeometryView(BaseModel):
    altitude_km: float
    elevation_deg: float
    minimum_elevation_deg: float
    slant_range_km: float
    free_space_loss_db: float
    doppler_khz: float
    doppler_tracking_khz: float
    within_tracking: bool
    gso_arc_separation_deg: float
    gso_arc_exclusion_deg: float


class PropagationView(BaseModel):
    gaseous_attenuation_db: float
    specific_attenuation_db_km: float
    effective_path_km: float
    rain_rate_mm_h: float
    rain_attenuation_001_db: float
    rain_attenuation_at_target_db: float
    target_outage_pct: float
    clear_sky_losses_db: float


class BudgetSummary(BaseModel):
    transmit_eirp_dbw: float
    reference_eirp_dbw: float
    licensed_max_eirp_dbw: float
    g_over_t_db_k: float
    c_over_n0_dbhz: float
    es_n0_db: float
    required_es_n0_db: float
    implementation_loss_db: float
    margin_db: float
    margin_with_interference_db: float
    margin_at_target_db: float
    margin_floor_db: float
    closes_clear_sky: bool
    meets_policy: bool
    availability_pct: float
    availability_target_pct: float
    meets_availability: bool


class InterferenceView(BaseModel):
    interferers: int
    victim: str | None
    worst_separation_deg: float | None
    peak_gain_dbi: float
    system_noise_temperature_k: float
    aggregate_interference_dbw_hz: float | None
    delta_t_k: float
    delta_t_over_t_pct: float
    coordination_threshold_pct: float
    coordination_required: bool
    c_over_i_db: float | None
    margin_cost_db: float
    contributions: list[dict[str, Any]]


class CapacityView(BaseModel):
    modcod: str
    bits_per_symbol: float
    occupied_bandwidth_mhz: float
    allocated_bandwidth_mhz: float
    fits_allocation: bool
    bit_rate_mbps: float
    contact_duration_s: int
    deliverable_gb: float
    requested_gb: float
    moves_the_data: bool
    best_supported_modcod: str | None
    best_supported_bits: float


class RegulatoryView(BaseModel):
    pfd_dbw_m2: float
    pfd_limit_dbw_m2: float
    pfd_base_limit_dbw_m2: float
    pfd_reference_bandwidth_hz: float
    within_pfd_limit: bool
    shared_with_gso_arc: bool
    gso_arc_respected: bool
    within_licence: bool


class LinkRow(BaseModel):
    link_id: str
    spacecraft_id: str
    spacecraft_name: str
    constellation: str
    operator: str
    geostationary: bool
    station_id: str
    station_name: str
    service: str
    band: str
    direction: str
    frequency_ghz: float
    contact_start_utc: datetime
    priority: int
    geometry: GeometryView
    propagation: PropagationView
    budget: BudgetSummary
    interference: InterferenceView
    capacity: CapacityView
    regulatory: RegulatoryView
    schedulable: bool
    severity: str | None
    flags: list[str]
    flag_notes: list[str]
    plan_id: str | None
    scheduled_antenna: int | None


class BudgetPage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[LinkRow]
    pagination: PageMeta
    summary: dict[str, Any]


class ScheduleRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    plan_id: str = Field(pattern=r"^PASS-[A-Z0-9-]{3,24}$")
    plan_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    station_id: list[str] | None = Field(default=None, max_length=48)
    constellation: list[str] | None = Field(default=None, max_length=16)
    band: list[str] | None = Field(default=None, max_length=8)
    link_id: list[str] | None = Field(default=None, max_length=2000)
    objective: Literal["DATA_VOLUME", "PRIORITY"] = "DATA_VOLUME"
    setup_seconds: int | None = Field(default=None, ge=0, le=3600)
    allow_infeasible: bool = False
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "ScheduleRequest":
        for name in ("station_id", "constellation", "band", "link_id"):
            value = getattr(self, name)
            if value is not None and len(set(value)) != len(value):
                raise ValueError(f"{name} must be distinct")
        return self


class ScheduledContact(BaseModel):
    link_id: str
    station_id: str
    spacecraft_id: str
    antenna: int
    start_utc: datetime
    end_utc: datetime
    duration_s: int
    data_volume_gb: float
    priority: int
    value: float


class RejectedContact(BaseModel):
    link_id: str
    station_id: str
    spacecraft_id: str
    reason: str
    blocking_flags: list[str]


class StationLoad(BaseModel):
    station_id: str
    station_name: str
    antennas: int
    offered: int
    scheduled: int
    rejected: int
    antenna_seconds_available: int
    antenna_seconds_used: int
    utilisation_pct: float
    data_volume_gb: float


class ScheduleResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    plan_name: str
    requested_by: str
    planned_at: datetime
    objective: str
    setup_seconds: int
    scope: dict[str, Any]
    contacts_offered: int
    contacts_scheduled: int
    contacts_rejected: int
    infeasible_excluded: int
    data_volume_offered_gb: float
    data_volume_scheduled_gb: float
    volume_served_pct: float
    scheduled: list[ScheduledContact]
    rejected: list[RejectedContact]
    station_load: list[StationLoad]
    warnings: list[str]


class CoordinationRow(BaseModel):
    victim_station_id: str
    victim_station_name: str
    victim_link_id: str
    band: str
    interferer_spacecraft_id: str
    interferer_operator: str
    interferer_geostationary: bool
    separation_deg: float
    off_axis_gain_dbi: float
    interference_dbw_hz: float
    delta_t_k: float
    delta_t_over_t_pct: float
    share_of_aggregate_pct: float
    coordination_required: bool
    note: str


class CoordinationPage(BaseModel):
    as_of_utc: datetime
    standard: str
    threshold_pct: float
    data: list[CoordinationRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# Propagation and antenna models                                              #
# =========================================================================== #
def slant_range_km(earth_radius_km: float, altitude_km: float,
                   elevation_deg: float) -> float:
    """Distance to a satellite at a given altitude seen at a given elevation."""
    e = math.radians(elevation_deg)
    return math.sqrt((earth_radius_km * math.sin(e)) ** 2
                     + 2.0 * earth_radius_km * altitude_km + altitude_km ** 2) \
        - earth_radius_km * math.sin(e)


def free_space_loss_db(distance_km: float, frequency_ghz: float) -> float:
    return 20.0 * math.log10(distance_km) + 20.0 * math.log10(frequency_ghz) + 92.44779


def rain_height_km(latitude_deg: float) -> float:
    magnitude = abs(latitude_deg)
    if magnitude <= 23.0:
        return 5.0
    return max(0.6, 5.0 - 0.075 * (magnitude - 23.0))


def rain_attenuation_db(rain_rate_mm_h: float, k: float, alpha: float,
                        frequency_ghz: float, elevation_deg: float, latitude_deg: float,
                        station_height_km: float) -> tuple[float, float, float]:
    """ITU-R P.618 attenuation exceeded 0.01 per cent of an average year."""
    if rain_rate_mm_h <= 0:
        return 0.0, 0.0, 0.0
    gamma = k * rain_rate_mm_h ** alpha
    h_rain = rain_height_km(latitude_deg)
    if h_rain <= station_height_km:
        return 0.0, gamma, 0.0
    e = math.radians(max(elevation_deg, 1.0))
    slant = (h_rain - station_height_km) / math.sin(e)
    horizontal = slant * math.cos(e)
    reduction = 1.0 / (1.0 + 0.78 * math.sqrt(horizontal * gamma / frequency_ghz)
                       - 0.38 * (1.0 - math.exp(-2.0 * horizontal)))
    reduction = max(0.05, min(1.0, reduction))
    return gamma * slant * reduction, gamma, slant * reduction


def attenuation_at_percent(a_001: float, percent: float, elevation_deg: float,
                           latitude_deg: float) -> float:
    """Scale the 0.01 per cent attenuation to another exceedance, per ITU-R P.618."""
    if a_001 <= 0 or percent <= 0:
        return 0.0
    if abs(latitude_deg) >= 36.0:
        beta = 0.0
    elif elevation_deg >= 25.0:
        beta = -0.005 * (abs(latitude_deg) - 36.0)
    else:
        beta = (-0.005 * (abs(latitude_deg) - 36.0) + 1.8
                - 4.25 * math.sin(math.radians(elevation_deg)))
    exponent = -(0.655 + 0.033 * math.log(percent) - 0.045 * math.log(a_001)
                 - beta * (1.0 - percent) * math.sin(math.radians(elevation_deg)))
    return a_001 * (percent / 0.01) ** exponent


def off_axis_gain_dbi(separation_deg: float, peak_gain_dbi: float) -> float:
    """ITU-R S.465 reference sidelobe pattern for an earth-station antenna."""
    if separation_deg < 1.0:
        return peak_gain_dbi
    if separation_deg < 48.0:
        return 32.0 - 25.0 * math.log10(separation_deg)
    return -10.0


def antenna_gain_dbi(diameter_m: float, frequency_ghz: float, efficiency: float,
                     speed_of_light_km_s: float) -> float:
    wavelength = speed_of_light_km_s * 1000.0 / (frequency_ghz * 1e9)
    area = math.pi * (diameter_m / 2.0) ** 2
    return 10.0 * math.log10(efficiency * 4.0 * math.pi * area / wavelength ** 2)


def victim_receiver(station: "GroundStation", frequency_ghz: float,
                    speed_of_light_km_s: float) -> tuple[float, float]:
    """The receive antenna gain and system noise temperature of the victim.

    The case modelled here is the classic one: a neighbouring space station heard by an
    earth station, with the separation measured at that station and the reference
    pattern of that station's own antenna. The temperature is the station's published
    figure. Deriving it from the aperture and the figure of merit instead -- the obvious
    shortcut -- is wrong twice over: a quoted G/T holds at one frequency, and at another
    band the implied temperature comes out at a fraction of a kelvin.
    """
    return (antenna_gain_dbi(station.antenna_diameter_m, frequency_ghz,
                             station.antenna_efficiency, speed_of_light_km_s),
            station.system_noise_temperature_k)


def power_sum_db(values_db: list[float]) -> float | None:
    if not values_db:
        return None
    return 10.0 * math.log10(sum(10.0 ** (v / 10.0) for v in values_db))


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.bands = {b.band: b for b in parse_rows(Band, raw, "bands")}
        self.modcods = {m.modcod: m for m in parse_rows(Modcod, raw, "modcods")}
        self.spacecraft = {s.spacecraft_id: s for s in parse_rows(Spacecraft, raw,
                                                                  "spacecraft")}
        self.stations = {s.station_id: s for s in parse_rows(GroundStation, raw,
                                                             "ground_stations")}
        self.links = {x.link_id: x for x in parse_rows(Link, raw, "links")}
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.plans: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, LinkRow] = {}

        for link in self.links.values():
            if link.spacecraft_id not in self.spacecraft:
                raise ValueError(f"{link.link_id}: unknown spacecraft")
            if link.station_id not in self.stations:
                raise ValueError(f"{link.link_id}: unknown ground station")
            if link.band not in self.bands:
                raise ValueError(f"{link.link_id}: unknown band")
            if link.modcod not in self.modcods:
                raise ValueError(f"{link.link_id}: unknown modulation and coding")

        self.by_station: dict[str, list[Link]] = defaultdict(list)
        self.by_spacecraft: dict[str, list[Link]] = defaultdict(list)
        for link in self.links.values():
            self.by_station[link.station_id].append(link)
            self.by_spacecraft[link.spacecraft_id].append(link)

        # ---- who is competing for what -------------------------------------
        self.contended: set[str] = set()
        for station_id, owned in self.by_station.items():
            limit = self.stations[station_id].antennas
            for link in owned:
                if sum(1 for other in owned if self.overlaps(link, other)) > limit:
                    self.contended.add(link.link_id)
        self.clashing: set[str] = set()
        for owned in self.by_spacecraft.values():
            for link in owned:
                for other in owned:
                    if other.link_id != link.link_id \
                            and other.station_id != link.station_id \
                            and self.overlaps(link, other):
                        self.clashing.add(link.link_id)
                        break

    # ------------------------------------------------------------------ #
    @staticmethod
    def ends(link: Link) -> datetime:
        return link.contact_start_utc + timedelta(seconds=link.contact_duration_s)

    def overlaps(self, a: Link, b: Link) -> bool:
        return a.contact_start_utc < self.ends(b) and b.contact_start_utc < self.ends(a)

    def pfd_limit_db(self, base_limit: float, elevation_deg: float) -> float:
        """The flux limit at this arrival angle: a ramp between the published angles."""
        policy = self.policy
        if elevation_deg <= policy.pfd_ramp_low_deg:
            return base_limit
        if elevation_deg >= policy.pfd_ramp_high_deg:
            return base_limit + policy.pfd_ramp_db
        span = policy.pfd_ramp_high_deg - policy.pfd_ramp_low_deg
        return base_limit + policy.pfd_ramp_db * (elevation_deg
                                                  - policy.pfd_ramp_low_deg) / span

    def availability_percent(self, margin_db: float, a_001: float, elevation_deg: float,
                             latitude_deg: float) -> float:
        """The share of the year the link closes, by bisecting the fade distribution.

        The margin buys an outage percentage; the question is which one. The curve is
        monotone decreasing in the exceedance, so a bisection settles it.
        """
        policy = self.policy
        if a_001 <= 0:
            return 100.0 if margin_db >= 0 else 0.0
        low, high = policy.availability_search_low_pct, policy.availability_search_high_pct
        if attenuation_at_percent(a_001, high, elevation_deg, latitude_deg) > margin_db:
            return 100.0 - high
        if attenuation_at_percent(a_001, low, elevation_deg, latitude_deg) <= margin_db:
            return 100.0 - low
        for _ in range(60):
            middle = math.sqrt(low * high)
            if attenuation_at_percent(a_001, middle, elevation_deg, latitude_deg) > margin_db:
                low = middle
            else:
                high = middle
        return 100.0 - high

    # ------------------------------------------------------------------ #
    def evaluate(self, link: Link) -> dict[str, Any]:
        policy = self.policy
        spacecraft = self.spacecraft[link.spacecraft_id]
        station = self.stations[link.station_id]
        band = self.bands[link.band]
        modcod = self.modcods[link.modcod]

        frequency = link.frequency_ghz
        elevation = link.elevation_deg
        distance = slant_range_km(policy.earth_radius_km, spacecraft.altitude_km,
                                  max(elevation, 0.1))
        fspl = free_space_loss_db(distance, frequency)
        gas = band.zenith_gaseous_attenuation_db / math.sin(math.radians(max(elevation, 1.0)))
        rain_001, gamma, effective_path = rain_attenuation_db(
            link.rain_rate_mm_h, band.rain_coefficient_k, band.rain_coefficient_alpha,
            frequency, elevation, station.latitude_deg, station.height_km)

        # A station's figure of merit is not a constant: the aperture gain rises
        # twenty-six decibels between L band and Ka, so G/T is computed at the frequency
        # in use from the aperture and the published system noise temperature. A single
        # quoted figure would contradict the noise temperature at every band but one,
        # and the interference arithmetic would then disagree with the budget it is
        # subtracted from.
        peak_gain, system_temperature = victim_receiver(
            station, frequency, policy.speed_of_light_km_s)
        g_over_t = (peak_gain - 10.0 * math.log10(system_temperature)
                    if link.direction == "DOWNLINK"
                    else spacecraft.receive_g_over_t_db_k)
        clear_losses = link.pointing_loss_db + link.polarisation_loss_db + gas
        c_over_n0 = (link.transmit_eirp_dbw - fspl - clear_losses + g_over_t
                     - policy.boltzmann_dbw_k_hz)
        symbol_rate_hz = link.symbol_rate_msps * 1e6
        es_n0 = c_over_n0 - 10.0 * math.log10(symbol_rate_hz)
        margin = es_n0 - modcod.required_es_n0_db - link.implementation_loss_db

        densities = []
        contributions = []
        worst_separation = None
        for entry in link.interferers:
            off_axis = off_axis_gain_dbi(entry.topocentric_separation_deg, peak_gain)
            path = free_space_loss_db(max(entry.slant_range_km, 1.0), frequency)
            density = entry.eirp_density_dbw_hz + off_axis - path
            densities.append(density)
            contributions.append({"spacecraft_id": entry.spacecraft_id,
                                  "separation_deg": entry.topocentric_separation_deg,
                                  "off_axis_gain_dbi": round(off_axis, 4),
                                  "interference_dbw_hz": round(density, 4),
                                  "geostationary": entry.geostationary})
            if worst_separation is None \
                    or entry.topocentric_separation_deg < worst_separation:
                worst_separation = entry.topocentric_separation_deg
        aggregate = power_sum_db(densities)

        if aggregate is None:
            delta_t = 0.0
            delta_t_over_t = 0.0
            c_over_i = None
            c_over_n_plus_i = es_n0
        else:
            # The aggregate is already the power density at the receiver input, so
            # the rise in noise temperature is that over Boltzmann's constant and
            # nothing else.
            delta_t = 10.0 ** ((aggregate - policy.boltzmann_dbw_k_hz) / 10.0)
            delta_t_over_t = delta_t / system_temperature * 100.0
            carrier = link.transmit_eirp_dbw - fspl - clear_losses + peak_gain
            c_over_i = carrier - (aggregate + 10.0 * math.log10(symbol_rate_hz))
            c_over_n_plus_i = -10.0 * math.log10(10.0 ** (-es_n0 / 10.0)
                                                 + 10.0 ** (-c_over_i / 10.0))
        margin_with_interference = (c_over_n_plus_i - modcod.required_es_n0_db
                                    - link.implementation_loss_db)
        for entry, density in zip(contributions, densities):
            entry["share_of_aggregate_pct"] = round(
                10.0 ** (density / 10.0) / sum(10.0 ** (d / 10.0) for d in densities)
                * 100.0, 4)

        availability = self.availability_percent(max(margin_with_interference, 0.0),
                                                 rain_001, elevation, station.latitude_deg)
        target_outage = max(policy.availability_search_low_pct,
                            100.0 - station.availability_target_pct)
        rain_at_target = attenuation_at_percent(rain_001, target_outage, elevation,
                                                station.latitude_deg)
        margin_at_target = margin_with_interference - rain_at_target

        occupied = link.symbol_rate_msps * (1.0 + link.roll_off)
        bit_rate_mbps = link.symbol_rate_msps * modcod.bits_per_symbol
        deliverable_gb = bit_rate_mbps * link.contact_duration_s / 8000.0
        doppler = abs(frequency * 1e9 * link.radial_velocity_km_s
                      / policy.speed_of_light_km_s) / 1000.0
        spreading = 10.0 * math.log10(4.0 * math.pi * (distance * 1000.0) ** 2)
        pfd = (link.transmit_eirp_dbw - spreading
               + 10.0 * math.log10(band.pfd_reference_bandwidth_hz
                                   / max(occupied * 1e6, 1.0)))
        reference_eirp = link.transmit_eirp_dbw - 10.0 * math.log10(
            max(occupied, 0.01) / spacecraft.eirp_reference_bandwidth_mhz)

        best_supported = None
        for candidate in self.modcods.values():
            headroom = margin_at_target + modcod.required_es_n0_db \
                - candidate.required_es_n0_db
            if headroom >= policy.margin_floor_db:
                if best_supported is None \
                        or candidate.bits_per_symbol > best_supported.bits_per_symbol:
                    best_supported = candidate
        return {
            "slant_range_km": distance, "free_space_loss_db": fspl,
            "gaseous_attenuation_db": gas, "rain_attenuation_001_db": rain_001,
            "specific_attenuation_db_km": gamma, "effective_path_km": effective_path,
            "clear_sky_losses_db": clear_losses, "c_over_n0_dbhz": c_over_n0,
            "es_n0_db": es_n0, "margin_db": margin, "peak_gain_dbi": peak_gain,
            "g_over_t": g_over_t, "aggregate_interference_dbw_hz": aggregate,
            "victim": "GROUND_STATION" if link.direction == "DOWNLINK" else None,
            "system_noise_temperature_k": system_temperature,
            "worst_separation_deg": worst_separation, "delta_t_k": delta_t,
            "delta_t_over_t_pct": delta_t_over_t, "c_over_i_db": c_over_i,
            "es_n0_with_interference_db": c_over_n_plus_i,
            "margin_with_interference_db": margin_with_interference,
            "availability_pct": availability, "target_outage_pct": target_outage,
            "rain_attenuation_at_target_db": rain_at_target,
            "margin_at_target_db": margin_at_target, "occupied_bandwidth_mhz": occupied,
            "bit_rate_mbps": bit_rate_mbps, "deliverable_gb": deliverable_gb,
            "doppler_khz": doppler, "pfd_dbw_m2": pfd,
            "pfd_limit_dbw_m2": self.pfd_limit_db(band.pfd_limit_dbw_m2, elevation),
            "reference_eirp_dbw": reference_eirp, "contributions": contributions,
            "best_supported_modcod": None if best_supported is None
            else best_supported.modcod,
            "best_supported_bits": 0.0 if best_supported is None
            else best_supported.bits_per_symbol,
        }

    # ------------------------------------------------------------------ #
    def flags_for(self, link: Link, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        spacecraft = self.spacecraft[link.spacecraft_id]
        station = self.stations[link.station_id]
        band = self.bands[link.band]
        modcod = self.modcods[link.modcod]
        flags: list[str] = []

        if view["margin_with_interference_db"] < 0.0:
            flags.append("LINK_MARGIN_NEGATIVE")
        elif view["margin_with_interference_db"] < policy.margin_floor_db:
            flags.append("MARGIN_BELOW_POLICY")
        if view["availability_pct"] < station.availability_target_pct:
            flags.append("AVAILABILITY_TARGET_MISSED")
        if view["rain_attenuation_at_target_db"] \
                > max(0.0, view["margin_with_interference_db"]) * policy.rain_sizes_link_share:
            flags.append("RAIN_FADE_DOMINATES")
        if link.elevation_deg < station.minimum_elevation_deg:
            flags.append("BELOW_ELEVATION_MASK")
        if link.elevation_deg > policy.keyhole_elevation_deg:
            flags.append("GROUND_STATION_KEYHOLE")
        if view["delta_t_over_t_pct"] > policy.coordination_delta_t_over_t_pct:
            flags.append("COORDINATION_REQUIRED")
        if view["margin_db"] - view["margin_with_interference_db"] \
                > policy.interference_degradation_db:
            flags.append("INTERFERENCE_DEGRADES_MARGIN")
        if band.shared_with_gso_arc and not spacecraft.geostationary \
                and link.gso_arc_separation_deg < policy.gso_arc_exclusion_deg:
            flags.append("GSO_ARC_EXCLUSION_VIOLATED")
        if view["doppler_khz"] > station.doppler_tracking_khz:
            flags.append("DOPPLER_EXCEEDS_TRACKING")
        if view["occupied_bandwidth_mhz"] > link.bandwidth_mhz:
            flags.append("BANDWIDTH_INSUFFICIENT")
        if view["deliverable_gb"] < link.data_volume_gb:
            flags.append("CONTACT_TOO_SHORT_FOR_VOLUME")
        if view["margin_at_target_db"] < policy.margin_floor_db \
                and view["best_supported_modcod"] is not None:
            flags.append("MODCOD_TOO_AGGRESSIVE")
        if view["best_supported_bits"] - modcod.bits_per_symbol >= 2.0 \
                and view["margin_at_target_db"] - policy.margin_floor_db \
                > policy.modcod_headroom_wasted_db:
            flags.append("MODCOD_TOO_CONSERVATIVE")
        if link.pointing_loss_db > policy.pointing_loss_max_db:
            flags.append("POINTING_LOSS_EXCESSIVE")
        if link.band not in station.supported_bands:
            flags.append("BAND_NOT_SUPPORTED_BY_STATION")
        if link.direction == "DOWNLINK" \
                and view["reference_eirp_dbw"] > spacecraft.licensed_max_eirp_dbw:
            flags.append("EIRP_EXCEEDS_LICENCE")
        if view["pfd_dbw_m2"] > view["pfd_limit_dbw_m2"]:
            flags.append("PFD_LIMIT_EXCEEDED")
        if link.link_id in self.contended:
            flags.append("STATION_ANTENNAS_OVERSUBSCRIBED")
        if link.link_id in self.clashing:
            flags.append("SPACECRAFT_DOUBLE_BOOKED")
        return sorted(set(flags))

    # ------------------------------------------------------------------ #
    def row(self, link: Link) -> LinkRow:
        with self.lock:
            cached = self._rows.get(link.link_id)
            if cached is None:
                cached = self._build_row(link)
                self._rows[link.link_id] = cached
            return cached

    def _build_row(self, link: Link) -> LinkRow:
        policy = self.policy
        spacecraft = self.spacecraft[link.spacecraft_id]
        station = self.stations[link.station_id]
        band = self.bands[link.band]
        modcod = self.modcods[link.modcod]
        view = self.evaluate(link)
        flags = self.flags_for(link, view)
        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                           key=lambda s: SEVERITY_RANK[s])
        plan_id, antenna = None, None
        for plan in self.plans.values():
            if link.link_id in plan["antenna_of"]:
                plan_id, antenna = plan["plan_id"], plan["antenna_of"][link.link_id]
                break
        return LinkRow(
            link_id=link.link_id, spacecraft_id=link.spacecraft_id,
            spacecraft_name=spacecraft.name, constellation=spacecraft.constellation,
            operator=spacecraft.operator, geostationary=spacecraft.geostationary,
            station_id=link.station_id, station_name=station.name, service=link.service,
            band=link.band, direction=link.direction, frequency_ghz=link.frequency_ghz,
            contact_start_utc=link.contact_start_utc, priority=link.priority,
            geometry=GeometryView(
                altitude_km=spacecraft.altitude_km, elevation_deg=link.elevation_deg,
                minimum_elevation_deg=station.minimum_elevation_deg,
                slant_range_km=view["slant_range_km"],
                free_space_loss_db=view["free_space_loss_db"],
                doppler_khz=view["doppler_khz"],
                doppler_tracking_khz=station.doppler_tracking_khz,
                within_tracking=view["doppler_khz"] <= station.doppler_tracking_khz,
                gso_arc_separation_deg=link.gso_arc_separation_deg,
                gso_arc_exclusion_deg=policy.gso_arc_exclusion_deg),
            propagation=PropagationView(
                gaseous_attenuation_db=view["gaseous_attenuation_db"],
                specific_attenuation_db_km=view["specific_attenuation_db_km"],
                effective_path_km=view["effective_path_km"],
                rain_rate_mm_h=link.rain_rate_mm_h,
                rain_attenuation_001_db=view["rain_attenuation_001_db"],
                rain_attenuation_at_target_db=view["rain_attenuation_at_target_db"],
                target_outage_pct=view["target_outage_pct"],
                clear_sky_losses_db=view["clear_sky_losses_db"]),
            budget=BudgetSummary(
                transmit_eirp_dbw=link.transmit_eirp_dbw,
                reference_eirp_dbw=view["reference_eirp_dbw"],
                licensed_max_eirp_dbw=spacecraft.licensed_max_eirp_dbw,
                g_over_t_db_k=view["g_over_t"], c_over_n0_dbhz=view["c_over_n0_dbhz"],
                es_n0_db=view["es_n0_db"], required_es_n0_db=modcod.required_es_n0_db,
                implementation_loss_db=link.implementation_loss_db,
                margin_db=view["margin_db"],
                margin_with_interference_db=view["margin_with_interference_db"],
                margin_at_target_db=view["margin_at_target_db"],
                margin_floor_db=policy.margin_floor_db,
                closes_clear_sky=view["margin_with_interference_db"] >= 0.0,
                meets_policy=view["margin_with_interference_db"] >= policy.margin_floor_db,
                availability_pct=view["availability_pct"],
                availability_target_pct=station.availability_target_pct,
                meets_availability=view["availability_pct"]
                >= station.availability_target_pct),
            interference=InterferenceView(
                interferers=len(link.interferers),
                victim=view["victim"],
                worst_separation_deg=view["worst_separation_deg"],
                peak_gain_dbi=view["peak_gain_dbi"],
                system_noise_temperature_k=view["system_noise_temperature_k"],
                aggregate_interference_dbw_hz=view["aggregate_interference_dbw_hz"],
                delta_t_k=view["delta_t_k"], delta_t_over_t_pct=view["delta_t_over_t_pct"],
                coordination_threshold_pct=policy.coordination_delta_t_over_t_pct,
                coordination_required=view["delta_t_over_t_pct"]
                > policy.coordination_delta_t_over_t_pct,
                c_over_i_db=view["c_over_i_db"],
                margin_cost_db=view["margin_db"] - view["margin_with_interference_db"],
                contributions=view["contributions"]),
            capacity=CapacityView(
                modcod=link.modcod, bits_per_symbol=modcod.bits_per_symbol,
                occupied_bandwidth_mhz=view["occupied_bandwidth_mhz"],
                allocated_bandwidth_mhz=link.bandwidth_mhz,
                fits_allocation=view["occupied_bandwidth_mhz"] <= link.bandwidth_mhz,
                bit_rate_mbps=view["bit_rate_mbps"],
                contact_duration_s=link.contact_duration_s,
                deliverable_gb=view["deliverable_gb"], requested_gb=link.data_volume_gb,
                moves_the_data=view["deliverable_gb"] >= link.data_volume_gb,
                best_supported_modcod=view["best_supported_modcod"],
                best_supported_bits=view["best_supported_bits"]),
            regulatory=RegulatoryView(
                pfd_dbw_m2=view["pfd_dbw_m2"], pfd_limit_dbw_m2=view["pfd_limit_dbw_m2"],
                pfd_base_limit_dbw_m2=band.pfd_limit_dbw_m2,
                pfd_reference_bandwidth_hz=band.pfd_reference_bandwidth_hz,
                within_pfd_limit=view["pfd_dbw_m2"] <= view["pfd_limit_dbw_m2"],
                shared_with_gso_arc=band.shared_with_gso_arc,
                gso_arc_respected=not (band.shared_with_gso_arc
                                       and not spacecraft.geostationary
                                       and link.gso_arc_separation_deg
                                       < policy.gso_arc_exclusion_deg),
                within_licence=view["reference_eirp_dbw"]
                <= spacecraft.licensed_max_eirp_dbw),
            schedulable=not any(f in flags for f in INFEASIBLE_FLAGS),
            severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags],
            plan_id=plan_id, scheduled_antenna=antenna)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: Engine
    started_at: datetime
    rate_limiter: RateLimiter
    idempotency: IdempotencyCache
    payloads: dict[str, str]


state = AppState()


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not settings.dataset_path.exists() and settings.auto_generate_dataset:
        logger.warning("Dataset %s missing -- generating it now", settings.dataset_path)
        import subprocess

        subprocess.run(["python3", str(BASE_DIR / "dataset_generator.py"),
                        "--output", str(settings.dataset_path)], check=True, cwd=str(BASE_DIR))
    raw = load_dataset(settings.dataset_path)
    state.engine = Engine(raw)
    state.started_at = utcnow()
    state.rate_limiter = RateLimiter()
    state.idempotency = IdempotencyCache()
    state.payloads = {}
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set SATLINK_API_KEYS.")
    logger.info("Loaded %d contacts over %d spacecraft and %d stations",
                len(state.engine.links), len(state.engine.spacecraft),
                len(state.engine.stations))
    yield


app = FastAPI(
    title="Satellite Constellation Link Budgets, Interference Coordination & Pass "
          "Scheduling",
    version=settings.app_version,
    description="ITU-R propagation and antenna models, link budgets with rain as an "
                "availability question, interference and coordination triggers, "
                "regulatory flux limits, and antenna-constrained pass scheduling.",
    lifespan=lifespan)
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "links": len(engine.links), "spacecraft": len(engine.spacecraft),
            "ground_stations": len(engine.stations), "bands": len(engine.bands),
            "modcods": len(engine.modcods),
            "as_of_utc": engine.as_of.isoformat(),
            "plans_recorded": len(engine.plans),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/links/budget                                                     #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/links/budget", response_model=BudgetPage, tags=["budget"])
def links_budget(
    _: Annotated[str, Depends(require_api_key)],
    station_id: Annotated[list[str] | None, Query(max_length=48)] = None,
    spacecraft_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    constellation: Annotated[list[str] | None, Query(max_length=16)] = None,
    operator: Annotated[list[str] | None, Query(max_length=12)] = None,
    band: Annotated[list[str] | None, Query(max_length=8)] = None,
    direction: Annotated[Literal["UPLINK", "DOWNLINK"] | None, Query()] = None,
    geostationary: Annotated[bool | None, Query()] = None,
    flag: Annotated[list[str] | None, Query(max_length=24)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    closes: Annotated[bool | None, Query()] = None,
    meets_availability: Annotated[bool | None, Query()] = None,
    coordination_required: Annotated[bool | None, Query()] = None,
    schedulable: Annotated[bool | None, Query()] = None,
    min_margin_db: Annotated[float | None, Query(ge=-200, le=200)] = None,
    sort_by: Annotated[Literal["margin", "availability", "delta_t_over_t", "volume",
                               "elevation", "link_id"], Query()] = "margin",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "asc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> BudgetPage:
    engine = state.engine
    if station_id:
        unknown = sorted(set(station_id) - set(engine.stations))
        if unknown:
            raise api_error(404, "STATION_NOT_FOUND", "Unknown ground station.",
                            {"unknown": unknown})
    if spacecraft_id:
        unknown_craft = sorted(set(spacecraft_id) - set(engine.spacecraft))
        if unknown_craft:
            raise api_error(404, "SPACECRAFT_NOT_FOUND", "Unknown spacecraft.",
                            {"unknown": unknown_craft})
    if band:
        unknown_band = sorted(set(band) - set(engine.bands))
        if unknown_band:
            raise api_error(404, "BAND_NOT_FOUND", "Unknown band.",
                            {"unknown": unknown_band, "known": sorted(engine.bands)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    known_constellations = {s.constellation for s in engine.spacecraft.values()}
    if constellation:
        unknown_c = sorted(set(constellation) - known_constellations)
        if unknown_c:
            raise api_error(404, "CONSTELLATION_NOT_FOUND", "Unknown constellation.",
                            {"unknown": unknown_c,
                             "known": sorted(known_constellations)})

    rows = [engine.row(x) for x in engine.links.values()]
    all_rows = list(rows)
    if station_id:
        rows = [r for r in rows if r.station_id in set(station_id)]
    if spacecraft_id:
        rows = [r for r in rows if r.spacecraft_id in set(spacecraft_id)]
    if constellation:
        rows = [r for r in rows if r.constellation in set(constellation)]
    if operator:
        rows = [r for r in rows if r.operator in set(operator)]
    if band:
        rows = [r for r in rows if r.band in set(band)]
    if direction is not None:
        rows = [r for r in rows if r.direction == direction]
    if geostationary is not None:
        rows = [r for r in rows if r.geostationary is geostationary]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if closes is not None:
        rows = [r for r in rows if r.budget.closes_clear_sky is closes]
    if meets_availability is not None:
        rows = [r for r in rows if r.budget.meets_availability is meets_availability]
    if coordination_required is not None:
        rows = [r for r in rows
                if r.interference.coordination_required is coordination_required]
    if schedulable is not None:
        rows = [r for r in rows if r.schedulable is schedulable]
    if min_margin_db is not None:
        rows = [r for r in rows if r.budget.margin_with_interference_db >= min_margin_db]

    keys = {
        "margin": lambda r: (r.budget.margin_with_interference_db,),
        "availability": lambda r: (r.budget.availability_pct,),
        "delta_t_over_t": lambda r: (r.interference.delta_t_over_t_pct,),
        "volume": lambda r: (r.capacity.requested_gb,),
        "elevation": lambda r: (r.geometry.elevation_deg,),
        "link_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.link_id)
    if sort_by != "link_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return BudgetPage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                      data=window, pagination=meta,
                      summary=budget_summary(engine, rows, all_rows))


def budget_summary(engine: Engine, rows: list[LinkRow],
                   all_rows: list[LinkRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    by_band: dict[str, int] = defaultdict(int)
    by_constellation: dict[str, int] = defaultdict(int)
    margins: list[float] = []
    availabilities: list[float] = []
    volume = 0.0
    closing = 0
    coordinating = 0
    schedulable = 0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        by_band[row.band] += 1
        by_constellation[row.constellation] += 1
        margins.append(row.budget.margin_with_interference_db)
        availabilities.append(row.budget.availability_pct)
        volume += row.capacity.requested_gb
        closing += 1 if row.budget.closes_clear_sky else 0
        coordinating += 1 if row.interference.coordination_required else 0
        schedulable += 1 if row.schedulable else 0
    margins.sort()
    availabilities.sort()
    return {
        "contacts": len(rows),
        "contacts_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "closing_clear_sky": closing,
        "not_closing": len(rows) - closing,
        "coordination_required": coordinating,
        "schedulable": schedulable,
        "data_volume_gb": round(volume, 3),
        "margin_db": {
            "p10": round(margins[int(0.10 * (len(margins) - 1))], 4) if margins else None,
            "median": round(margins[len(margins) // 2], 4) if margins else None,
            "p90": round(margins[int(0.90 * (len(margins) - 1))], 4) if margins else None},
        "availability_pct": {
            "median": round(availabilities[len(availabilities) // 2], 5)
            if availabilities else None,
            "worst": round(availabilities[0], 5) if availabilities else None},
        "by_band": dict(sorted(by_band.items())),
        "by_constellation": dict(sorted(by_constellation.items())),
        "policy": {
            "margin_floor_db": engine.policy.margin_floor_db,
            "coordination_delta_t_over_t_pct":
                engine.policy.coordination_delta_t_over_t_pct,
            "gso_arc_exclusion_deg": engine.policy.gso_arc_exclusion_deg,
            "antenna_setup_seconds": engine.policy.antenna_setup_seconds,
            "keyhole_elevation_deg": engine.policy.keyhole_elevation_deg},
        "explanation":
            "The margin is a clear-sky figure. Rain is not subtracted from it; it is what "
            "decides how much of the year the margin is enough, which is why a link can "
            "have twenty decibels of margin and still miss its availability target.",
        "flag_catalogue": dict(sorted(FLAGS.items())),
        "flag_severity": dict(sorted(SEVERITY_OF_FLAG.items())),
    }


# --------------------------------------------------------------------------- #
# POST /api/v1/passes/schedule                                                 #
# --------------------------------------------------------------------------- #
@app.post("/api/v1/passes/schedule", response_model=ScheduleResponse, tags=["scheduling"])
def passes_schedule(req: ScheduleRequest,
                    actor: Annotated[str, Depends(require_api_key)]) -> ScheduleResponse:
    engine = state.engine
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

    if req.station_id:
        unknown = sorted(set(req.station_id) - set(engine.stations))
        if unknown:
            raise api_error(404, "STATION_NOT_FOUND", "Unknown ground station.",
                            {"unknown": unknown})
    if req.link_id:
        unknown_link = sorted(set(req.link_id) - set(engine.links))
        if unknown_link:
            raise api_error(404, "LINK_NOT_FOUND", "Unknown contact.",
                            {"unknown": unknown_link})
    if req.band:
        unknown_band = sorted(set(req.band) - set(engine.bands))
        if unknown_band:
            raise api_error(404, "BAND_NOT_FOUND", "Unknown band.",
                            {"unknown": unknown_band, "known": sorted(engine.bands)})

    with engine.lock:
        if req.mode == "COMMIT" and req.plan_id in engine.plans:
            previous = engine.plans[req.plan_id]
            raise api_error(409, "PLAN_ALREADY_COMMITTED",
                            "This plan has already been committed.",
                            {"plan_id": req.plan_id, "planned_at": previous["planned_at"]})

        rows = [engine.row(x) for x in engine.links.values()]
        if req.link_id:
            wanted = set(req.link_id)
            rows = [r for r in rows if r.link_id in wanted]
        if req.station_id:
            stations = set(req.station_id)
            rows = [r for r in rows if r.station_id in stations]
        if req.constellation:
            names = set(req.constellation)
            rows = [r for r in rows if r.constellation in names]
        if req.band:
            bands = set(req.band)
            rows = [r for r in rows if r.band in bands]
        if not rows:
            raise api_error(422, "NO_CONTACTS_IN_SCOPE",
                            "No contact matches this scope; there is nothing to schedule.",
                            {"station_id": req.station_id,
                             "constellation": req.constellation, "band": req.band})
        if len(rows) > settings.max_schedule_contacts:
            raise api_error(413, "TOO_MANY_CONTACTS",
                            f"At most {settings.max_schedule_contacts} contacts in one "
                            "plan; narrow the scope.", {"in_scope": len(rows)})

        setup = (req.setup_seconds if req.setup_seconds is not None
                 else engine.policy.antenna_setup_seconds)
        rejected: list[RejectedContact] = []
        candidates: list[LinkRow] = []
        infeasible = 0
        for row in rows:
            blocking = [f for f in row.flags if f in INFEASIBLE_FLAGS]
            if blocking and not req.allow_infeasible:
                infeasible += 1
                rejected.append(RejectedContact(
                    link_id=row.link_id, station_id=row.station_id,
                    spacecraft_id=row.spacecraft_id,
                    reason="The contact would not work even with an antenna free: "
                           + ", ".join(blocking) + ".",
                    blocking_flags=blocking))
                continue
            candidates.append(row)

        def value_of(row: LinkRow) -> float:
            if req.objective == "PRIORITY":
                return (5 - row.priority) * 1000.0 + row.capacity.requested_gb
            return row.capacity.requested_gb * (5 - row.priority)

        # Greedy by value, then by the earliest start so that ties are deterministic.
        # An antenna is free for a contact when its last booking ended at least the
        # setup time before this one starts; a spacecraft can only talk to one station
        # at a time whatever the ground segment has free.
        candidates.sort(key=lambda r: (-value_of(r), r.contact_start_utc, r.link_id))
        antenna_free: dict[tuple[str, int], datetime] = {}
        spacecraft_busy: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
        scheduled: list[ScheduledContact] = []
        antenna_of: dict[str, int] = {}
        for row in candidates:
            link = engine.links[row.link_id]
            station = engine.stations[row.station_id]
            start = link.contact_start_utc
            end = engine.ends(link)
            if any(start < busy_end and busy_start < end
                   for busy_start, busy_end in spacecraft_busy[row.spacecraft_id]):
                rejected.append(RejectedContact(
                    link_id=row.link_id, station_id=row.station_id,
                    spacecraft_id=row.spacecraft_id,
                    reason="The spacecraft is already committed to another contact over "
                           "this window.",
                    blocking_flags=[]))
                continue
            chosen = None
            for antenna in range(1, station.antennas + 1):
                free_at = antenna_free.get((row.station_id, antenna))
                if free_at is None or free_at + timedelta(seconds=setup) <= start:
                    chosen = antenna
                    break
            if chosen is None:
                rejected.append(RejectedContact(
                    link_id=row.link_id, station_id=row.station_id,
                    spacecraft_id=row.spacecraft_id,
                    reason=f"All {station.antennas} antennas at {station.name} are busy "
                           f"within the {setup} second setup time of this start.",
                    blocking_flags=[]))
                continue
            antenna_free[(row.station_id, chosen)] = end
            spacecraft_busy[row.spacecraft_id].append((start, end))
            antenna_of[row.link_id] = chosen
            scheduled.append(ScheduledContact(
                link_id=row.link_id, station_id=row.station_id,
                spacecraft_id=row.spacecraft_id, antenna=chosen, start_utc=start,
                end_utc=end, duration_s=link.contact_duration_s,
                data_volume_gb=link.data_volume_gb, priority=link.priority,
                value=round(value_of(row), 4)))

        scheduled.sort(key=lambda s: (s.station_id, s.antenna, s.start_utc))
        rejected.sort(key=lambda s: (s.station_id, s.link_id))
        offered_volume = sum(r.capacity.requested_gb for r in rows)
        served_volume = sum(s.data_volume_gb for s in scheduled)
        loads: list[StationLoad] = []
        window_seconds = 0
        starts = [engine.links[r.link_id].contact_start_utc for r in rows]
        endings = [engine.ends(engine.links[r.link_id]) for r in rows]
        if starts:
            window_seconds = int((max(endings) - min(starts)).total_seconds())
        for station_id in sorted({r.station_id for r in rows}):
            station = engine.stations[station_id]
            owned = [r for r in rows if r.station_id == station_id]
            placed = [s for s in scheduled if s.station_id == station_id]
            used = sum(s.duration_s for s in placed)
            capacity_seconds = station.antennas * window_seconds
            loads.append(StationLoad(
                station_id=station_id, station_name=station.name,
                antennas=station.antennas, offered=len(owned), scheduled=len(placed),
                rejected=len(owned) - len(placed),
                antenna_seconds_available=capacity_seconds,
                antenna_seconds_used=used,
                utilisation_pct=round(used / capacity_seconds * 100.0, 4)
                if capacity_seconds > 0 else 0.0,
                data_volume_gb=round(sum(s.data_volume_gb for s in placed), 3)))

        warnings: list[str] = []
        if infeasible:
            warnings.append(f"{infeasible} contacts were excluded before scheduling "
                            "because they would not work even with an antenna free.")
        contention = sum(1 for r in rejected if not r.blocking_flags
                         and "antennas at" in r.reason)
        if contention:
            warnings.append(f"{contention} contacts lost to antenna contention; more "
                            "antennas or a shorter setup time would recover them.")
        if req.allow_infeasible:
            warnings.append("Contacts that cannot close were scheduled anyway, because "
                            "the request asked for it.")

        response = ScheduleResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", plan_id=req.plan_id,
            plan_name=req.plan_name, requested_by=req.requested_by, planned_at=utcnow(),
            objective=req.objective, setup_seconds=setup,
            scope={"station_id": req.station_id, "constellation": req.constellation,
                   "band": req.band, "link_id": req.link_id,
                   "allow_infeasible": req.allow_infeasible},
            contacts_offered=len(rows), contacts_scheduled=len(scheduled),
            contacts_rejected=len(rejected), infeasible_excluded=infeasible,
            data_volume_offered_gb=round(offered_volume, 3),
            data_volume_scheduled_gb=round(served_volume, 3),
            volume_served_pct=round(served_volume / offered_volume * 100.0, 4)
            if offered_volume > 0 else 0.0,
            scheduled=scheduled, rejected=rejected, station_load=loads,
            warnings=warnings)
        if req.mode == "COMMIT":
            engine.plans[req.plan_id] = {
                "plan_id": req.plan_id, "plan_name": req.plan_name,
                "planned_at": response.planned_at.isoformat(), "antenna_of": antenna_of,
                "requested_by": req.requested_by, "request_id": key, "actor": actor}
            engine._rows.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("schedule %s id=%s mode=%s offered=%d scheduled=%d actor=%s", key,
                req.plan_id, req.mode, len(rows), len(scheduled), actor)
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/spectrum/coordination                                            #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/spectrum/coordination", response_model=CoordinationPage,
         tags=["spectrum"])
def spectrum_coordination(
    _: Annotated[str, Depends(require_api_key)],
    band: Annotated[list[str] | None, Query(max_length=8)] = None,
    station_id: Annotated[list[str] | None, Query(max_length=48)] = None,
    interferer_operator: Annotated[list[str] | None, Query(max_length=12)] = None,
    geostationary_interferer: Annotated[bool | None, Query()] = None,
    coordination_required: Annotated[bool | None, Query()] = None,
    max_separation_deg: Annotated[float | None, Query(gt=0, le=180)] = None,
    sort_by: Annotated[Literal["delta_t_over_t", "separation", "interference",
                               "victim_link"], Query()] = "delta_t_over_t",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CoordinationPage:
    engine = state.engine
    if band:
        unknown_band = sorted(set(band) - set(engine.bands))
        if unknown_band:
            raise api_error(404, "BAND_NOT_FOUND", "Unknown band.",
                            {"unknown": unknown_band, "known": sorted(engine.bands)})
    if station_id:
        unknown = sorted(set(station_id) - set(engine.stations))
        if unknown:
            raise api_error(404, "STATION_NOT_FOUND", "Unknown ground station.",
                            {"unknown": unknown})

    threshold = engine.policy.coordination_delta_t_over_t_pct
    rows: list[CoordinationRow] = []
    for link in engine.links.values():
        if not link.interferers:
            continue
        row = engine.row(link)
        station = engine.stations[link.station_id]
        for entry in row.interference.contributions:
            source = engine.spacecraft[entry["spacecraft_id"]]
            share = entry["share_of_aggregate_pct"] / 100.0
            portion = row.interference.delta_t_over_t_pct * share
            rows.append(CoordinationRow(
                victim_station_id=link.station_id, victim_station_name=station.name,
                victim_link_id=link.link_id, band=link.band,
                interferer_spacecraft_id=entry["spacecraft_id"],
                interferer_operator=source.operator,
                interferer_geostationary=entry["geostationary"],
                separation_deg=entry["separation_deg"],
                off_axis_gain_dbi=entry["off_axis_gain_dbi"],
                interference_dbw_hz=entry["interference_dbw_hz"],
                delta_t_k=round(row.interference.delta_t_k * share, 8),
                delta_t_over_t_pct=round(portion, 8),
                share_of_aggregate_pct=entry["share_of_aggregate_pct"],
                coordination_required=row.interference.delta_t_over_t_pct > threshold,
                note=f"At {entry['separation_deg']:.2f} degrees off boresight the "
                     f"reference pattern gives {entry['off_axis_gain_dbi']:.1f} dBi, "
                     f"which is {entry['share_of_aggregate_pct']:.1f} per cent of what "
                     f"this receiver is hearing."))

    if band:
        rows = [r for r in rows if r.band in set(band)]
    if station_id:
        rows = [r for r in rows if r.victim_station_id in set(station_id)]
    if interferer_operator:
        rows = [r for r in rows if r.interferer_operator in set(interferer_operator)]
    if geostationary_interferer is not None:
        rows = [r for r in rows if r.interferer_geostationary is geostationary_interferer]
    if coordination_required is not None:
        rows = [r for r in rows if r.coordination_required is coordination_required]
    if max_separation_deg is not None:
        rows = [r for r in rows if r.separation_deg <= max_separation_deg]

    keys = {
        "delta_t_over_t": lambda r: (r.delta_t_over_t_pct,),
        "separation": lambda r: (r.separation_deg,),
        "interference": lambda r: (r.interference_dbw_hz,),
        "victim_link": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: (r.victim_link_id, r.interferer_spacecraft_id))
    if sort_by != "victim_link":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)

    by_operator: dict[str, int] = defaultdict(int)
    by_band: dict[str, int] = defaultdict(int)
    triggering = 0
    for row in rows:
        by_operator[row.interferer_operator] += 1
        by_band[row.band] += 1
        triggering += 1 if row.coordination_required else 0
    victims = {r.victim_link_id for r in rows if r.coordination_required}
    return CoordinationPage(
        as_of_utc=engine.as_of, standard=engine.policy.standard, threshold_pct=threshold,
        data=window, pagination=meta,
        summary={
            "pairs": len(rows),
            "pairs_triggering_coordination": triggering,
            "victim_links_requiring_coordination": len(victims),
            "by_interferer_operator": dict(sorted(by_operator.items())),
            "by_band": dict(sorted(by_band.items())),
            "geostationary_interferers": sum(1 for r in rows if r.interferer_geostationary),
            "threshold_pct": threshold,
            "explanation":
                "Coordination is owed when the interference raises the victim receiver's "
                "noise temperature by more than the threshold share. The off-axis gain "
                "comes from the reference pattern, so the separation angle is what "
                "decides it: a degree closer is five decibels louder."})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
