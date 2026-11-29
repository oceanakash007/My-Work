"""
app.py -- Collaborative Robot Cell Safety: ISO/TS 15066 Contact Limits,
    Separation Monitoring & Performance Levels
=============================================================================

A service over a validation campaign across 120 collaborative robot cells: 6,500
motion segments on 26 real cobot models, each assessed against the biomechanical
limits for the body region it can reach, the protective separation distance its
sensing can hold, and the performance level its safety function actually
achieves.

A collaborative application is not a robot. It is a robot, a tool, a workpiece, a
task and a person, and the question the standards ask is never "is this robot
safe" but "at what speed does this motion stop being safe for this part of this
body". That question has an exact answer and this service computes it three ways,
because three different things can be the binding constraint:

* **The contact model.** The reduced mass of the two bodies, the stiffness of the
  tissue over the bone, and a force that rises with the square root of their
  product and linearly with speed. Invert it and you have the fastest the robot
  may approach that body region. Divide the force by the contact area and you
  have the pressure, which on a small tool tip binds long before the force does.
* **The separation model.** Six terms, every one of them somebody moving or
  somebody not knowing exactly where anybody is. Invert that too and you have the
  fastest the robot may move at the separation the sensors are currently
  reporting.
* **The functional safety model.** The architecture, the channel lifetime and the
  diagnostic coverage give a performance level through a table with holes in it,
  and the risk graph gives the level the application needed. If the second is
  above the first, the speed the other two models permit is beside the point.

Endpoints
---------
GET  /api/v1/operations        Per segment: the contact model, the separation
                               model, the performance level, and the speed the
                               slowest of them permits.
POST /api/v1/cells/speed-zones Set a cell's safety-rated speed zones: at most n
                               configured speeds, each segment running at the
                               fastest one it is allowed, solved exactly;
                               SIMULATE or COMMIT.
GET  /api/v1/cells/validation  Per cell: the campaign, the limiting body area,
                               the achievable cycle time and the findings.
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-cobot-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``COBOT_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="COBOT_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set COBOT_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = ("Collaborative Robot Cell Safety: ISO/TS 15066 Contact "
                     "Limits, Separation Monitoring & Performance Levels")
    dataset_path: Path = BASE_DIR / "cobot_cell_safety.json"
    max_zone_segments: int = Field(default=400, ge=2, le=5_000)


settings = Settings()
logger = configure_logging("cobot")

FLAGS = {
    "QUASI_STATIC_FORCE_EXCEEDED": "A clamping contact applies more force than "
                                   "the body region may take.",
    "QUASI_STATIC_PRESSURE_EXCEEDED": "A clamping contact applies more pressure "
                                      "than the body region may take.",
    "TRANSIENT_FORCE_EXCEEDED": "A free impact applies more force than the body "
                                "region may take, even at the doubled transient "
                                "limit.",
    "TRANSIENT_PRESSURE_EXCEEDED": "A free impact applies more pressure than the "
                                   "body region may take, even at the doubled "
                                   "transient limit.",
    "SPEED_ABOVE_BIOMECHANICAL_LIMIT": "The safety-rated speed limit configured "
                                       "for this segment is above what the body "
                                       "region can take, whatever today's "
                                       "programme happens to run at.",
    "CONTACT_WITH_PROHIBITED_REGION": "The motion can reach the head, the face or "
                                      "the neck, where power and force limiting "
                                      "permits no contact at all.",
    "SEPARATION_DISTANCE_INSUFFICIENT": "The measured separation is below the "
                                        "protective distance the speed requires.",
    "STOPPING_TIME_EXCEEDS_DECLARED": "The measured stopping time is longer than "
                                      "the figure the separation distance was "
                                      "computed from.",
    "PERFORMANCE_LEVEL_BELOW_REQUIRED": "The safety function does not reach the "
                                        "performance level the risk graph asks "
                                        "for -- or does not score at all.",
    "ARCHITECTURE_CANNOT_REACH_LEVEL": "The category chosen has a ceiling below "
                                       "the level required, so no amount of "
                                       "component quality will get there.",
    "CCF_SCORE_BELOW_MINIMUM": "The common cause failure score is under "
                               "sixty-five, which a redundant architecture needs "
                               "before its redundancy counts for anything.",
    "MTTFD_ABOVE_CAP": "A channel lifetime above the hundred-year cap is "
                       "declared; the cap applies whatever the component data "
                       "says.",
    "DIAGNOSTIC_COVERAGE_INSUFFICIENT": "The diagnostic coverage is too low for "
                                        "the architecture it is claimed with.",
    "PAYLOAD_EXCEEDS_RATING": "The payload is above the model's rating, so every "
                              "published figure for the robot is off.",
    "REACH_EXCEEDED": "The task point is outside the model's reach.",
    "SHARP_EDGE_IN_CONTACT_PATH": "A sharp geometry is in the contact path, and "
                                  "the pressure limits do not apply to sharp "
                                  "edges -- they are not permitted at all.",
    "CLAMPING_ASSESSED_AS_TRANSIENT": "A geometry that can trap a body part is "
                                      "assessed as a free impact, which allows "
                                      "twice the force it should.",
    "MEASUREMENT_DISAGREES_WITH_MODEL": "The validation measurement and the "
                                        "contact model disagree by more than the "
                                        "tolerance, so one of them is wrong.",
    "HAND_GUIDING_WITHOUT_ENABLING_DEVICE": "Hand guiding is used with no "
                                            "enabling device on the guiding "
                                            "handle.",
    "SPEED_LIMIT_NOT_SAFETY_RATED": "The reduced speed the application depends on "
                                    "is a programme setting rather than a "
                                    "safety-rated function.",
    "RESTART_NOT_PREVENTED": "Motion resumes automatically after a protective "
                             "stop, with nobody required to confirm the space is "
                             "clear.",
    "REPEATABILITY_OUT_OF_SPECIFICATION": "The measured pose repeatability is "
                                          "worse than the published figure by "
                                          "more than the tolerance.",
}

SEVERITY_OF_FLAG = {
    "CONTACT_WITH_PROHIBITED_REGION": "CRITICAL",
    "SHARP_EDGE_IN_CONTACT_PATH": "CRITICAL",
    "QUASI_STATIC_FORCE_EXCEEDED": "CRITICAL",
    "QUASI_STATIC_PRESSURE_EXCEEDED": "CRITICAL",
    "TRANSIENT_FORCE_EXCEEDED": "CRITICAL",
    "TRANSIENT_PRESSURE_EXCEEDED": "CRITICAL",
    "SEPARATION_DISTANCE_INSUFFICIENT": "CRITICAL",
    "PERFORMANCE_LEVEL_BELOW_REQUIRED": "CRITICAL",
    "RESTART_NOT_PREVENTED": "CRITICAL",
    "HAND_GUIDING_WITHOUT_ENABLING_DEVICE": "CRITICAL",
    "SPEED_ABOVE_BIOMECHANICAL_LIMIT": "HIGH",
    "ARCHITECTURE_CANNOT_REACH_LEVEL": "HIGH",
    "CCF_SCORE_BELOW_MINIMUM": "HIGH",
    "DIAGNOSTIC_COVERAGE_INSUFFICIENT": "HIGH",
    "SPEED_LIMIT_NOT_SAFETY_RATED": "HIGH",
    "STOPPING_TIME_EXCEEDS_DECLARED": "HIGH",
    "PAYLOAD_EXCEEDS_RATING": "HIGH",
    "CLAMPING_ASSESSED_AS_TRANSIENT": "HIGH",
    "MTTFD_ABOVE_CAP": "MEDIUM",
    "MEASUREMENT_DISAGREES_WITH_MODEL": "MEDIUM",
    "REACH_EXCEEDED": "MEDIUM",
    "REPEATABILITY_OUT_OF_SPECIFICATION": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

# A segment carrying one of these is not a segment to be slowed down; it is a
# segment that must not run in this collaborative operation at all.
PROHIBITING_FLAGS = ("CONTACT_WITH_PROHIBITED_REGION",
                     "SHARP_EDGE_IN_CONTACT_PATH",
                     "PERFORMANCE_LEVEL_BELOW_REQUIRED",
                     "HAND_GUIDING_WITHOUT_ENABLING_DEVICE",
                     "RESTART_NOT_PREVENTED")
CONTACT_FLAGS = ("QUASI_STATIC_FORCE_EXCEEDED", "QUASI_STATIC_PRESSURE_EXCEEDED",
                 "TRANSIENT_FORCE_EXCEEDED", "TRANSIENT_PRESSURE_EXCEEDED")
PERFORMANCE_LEVEL_ORDER = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    transient_multiplier: float = Field(gt=1)
    transient_contact_seconds: float = Field(gt=0)
    human_approach_speed_mm_s: float = Field(gt=0)
    mttfd_cap_years: float = Field(gt=0)
    ccf_minimum_score: int = Field(ge=0, le=100)
    measurement_tolerance: float = Field(gt=0, lt=1)
    repeatability_tolerance: float = Field(gt=1)
    stopping_time_tolerance: float = Field(gt=1)
    maximum_speed_zones: int = Field(ge=1, le=32)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class BodyArea(StrictModel):
    body_area_id: str
    body_region: str
    specific_area: str
    quasi_static_pressure_n_cm2: float = Field(gt=0)
    quasi_static_force_n: float = Field(gt=0)
    spring_constant_n_per_mm: float = Field(gt=0)
    effective_mass_kg: float = Field(gt=0)
    contact_permitted: bool
    note: str


class RobotModel(StrictModel):
    model: str
    manufacturer: str
    reach_mm: int = Field(gt=0)
    rated_payload_kg: float = Field(gt=0)
    mass_kg: float = Field(gt=0)
    repeatability_mm: float = Field(gt=0)
    maximum_tcp_speed_mm_s: int = Field(gt=0)
    axes: int = Field(ge=4, le=9)
    category_1_stopping_time_s: float = Field(gt=0)
    category_1_stopping_distance_mm: int = Field(gt=0)
    note: str


class CollaborativeMode(StrictModel):
    mode: str
    note: str


class PerformanceLevel(StrictModel):
    level: Literal["a", "b", "c", "d", "e"]
    pfhd_from: float = Field(gt=0)
    pfhd_to: float = Field(gt=0)
    note: str


class Category(StrictModel):
    category: Literal["B", "1", "2", "3", "4"]
    architecture: str
    highest_level: Literal["a", "b", "c", "d", "e"]
    diagnostics_required: bool
    note: str


class PlLookupRow(StrictModel):
    category: str
    mttfd_band: Literal["LOW", "MEDIUM", "HIGH"]
    dc_band: Literal["NONE", "LOW", "MEDIUM", "HIGH"]
    level: Literal["a", "b", "c", "d", "e"]
    note: str


class RiskGraphRow(StrictModel):
    severity: Literal["S1", "S2"]
    frequency: Literal["F1", "F2"]
    avoidance: Literal["P1", "P2"]
    required_level: Literal["a", "b", "c", "d", "e"]
    note: str


class MttfdBand(StrictModel):
    band: str
    years_from: float = Field(ge=0)
    years_to: float = Field(gt=0)
    note: str


class DcBand(StrictModel):
    band: str
    percent_from: float = Field(ge=0)
    percent_to: float = Field(gt=0)
    note: str


class DetectionResolution(StrictModel):
    detection_resolution: str
    resolution_mm: float = Field(gt=0)
    intrusion_distance_mm: float = Field(ge=0)
    note: str


class Cell(StrictModel):
    cell_id: str
    name: str
    process: str
    robot_model: str
    detection_resolution: str
    intrusion_distance_mm: float = Field(ge=0)
    sensor_reaction_time_s: float = Field(gt=0)
    operator_uncertainty_mm: float = Field(ge=0)
    robot_uncertainty_mm: float = Field(ge=0)
    human_approach_speed_mm_s: float = Field(gt=0)
    speed_zone_budget: int = Field(ge=1, le=32)
    note: str


class Operation(StrictModel):
    operation_id: str
    cell_id: str
    segment_index: int = Field(ge=0)
    assessed_on: date
    robot_model: str
    collaborative_mode: str
    body_area_id: str
    contact_type: Literal["TRANSIENT", "QUASI_STATIC"]
    clamping_geometry: bool
    surface_geometry: Literal["ROUNDED", "FLAT", "EDGE", "SHARP"]
    segment_distance_mm: float = Field(gt=0)
    tcp_speed_mm_s: float = Field(gt=0)
    configured_speed_limit_mm_s: float = Field(gt=0)
    speed_limit_safety_rated: bool
    moving_mass_kg: float = Field(gt=0)
    payload_kg: float = Field(ge=0)
    contact_area_cm2: float = Field(gt=0)
    task_point_radius_mm: float = Field(gt=0)
    measured_separation_mm: float = Field(ge=0)
    measured_stopping_time_s: float = Field(gt=0)
    measured_repeatability_mm: float = Field(gt=0)
    measurement_performed: bool
    measured_force_n: float | None = None
    measured_pressure_n_cm2: float | None = None
    enabling_device_fitted: bool
    automatic_restart: bool
    safety_function_category: Literal["B", "1", "2", "3", "4"]
    mttfd_years: float = Field(gt=0)
    diagnostic_coverage_pct: float = Field(ge=0, le=100)
    ccf_score: int = Field(ge=0, le=100)
    severity: Literal["S1", "S2"]
    frequency: Literal["F1", "F2"]
    avoidance: Literal["P1", "P2"]
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# The contact, separation and functional safety models                        #
# =========================================================================== #
# These are the service's own implementation of the published models. The
# dataset generator holds an identical set, and the two are never allowed to
# drift: the generator derives every expected finding from each segment's own
# numbers through these formulae, the service recomputes them from the record
# alone, and the test suite asserts that the two agree on all 6,500 segments.
def effective_mass_kg(robot_moving_mass_kg: float, payload_kg: float,
                      body_mass_kg: float) -> float:
    """The reduced mass of the two-body model in ISO/TS 15066 Annex A.

    A collision is not the robot hitting the person: it is two masses meeting,
    and what matters is the mass they share. The robot side counts half the
    moving mass plus the whole payload, because only part of the arm is behind
    the tool at the moment of contact; the body side is the effective mass of
    the region, which for a finger is six hundred grams and for a thigh is
    seventy-five kilograms. The reduced mass is dominated by whichever is the
    smaller, which is why a light robot is not automatically a safe one and a
    finger is the hardest case in the whole table.
    """
    robot_side = robot_moving_mass_kg / 2.0 + payload_kg
    if robot_side <= 0.0 or body_mass_kg <= 0.0:
        return 0.0
    return 1.0 / (1.0 / body_mass_kg + 1.0 / robot_side)


def contact_force_n(speed_mm_s: float, reduced_mass_kg: float,
                    spring_n_per_mm: float) -> float:
    """The force a free impact applies, from the spring-mass model.

    The energy of the impact goes into compressing the tissue, and the tissue is
    modelled as a spring. Equating the two gives a force proportional to the
    speed and to the square root of the mass times the stiffness -- not to the
    speed squared, which is the energy. Halving the speed halves the force and
    quarters the energy, and the published table sets limits on both.
    """
    speed = speed_mm_s / 1000.0
    stiffness = spring_n_per_mm * 1000.0
    return speed * math.sqrt(max(0.0, reduced_mass_kg) * stiffness)


def transferred_energy_j(speed_mm_s: float, reduced_mass_kg: float) -> float:
    """The kinetic energy the impact has to put somewhere."""
    speed = speed_mm_s / 1000.0
    return 0.5 * reduced_mass_kg * speed * speed


def maximum_energy_j(force_limit_n: float, spring_n_per_mm: float) -> float:
    """The energy the body region may absorb before the force limit is reached."""
    stiffness = spring_n_per_mm * 1000.0
    if stiffness <= 0.0:
        return 0.0
    return force_limit_n * force_limit_n / (2.0 * stiffness)


def maximum_speed_mm_s(force_limit_n: float, reduced_mass_kg: float,
                       spring_n_per_mm: float) -> float:
    """The fastest this robot may approach this body region.

    The inverse of the force model, and the number a cell is actually designed
    to: every other speed in the application has to sit below it.
    """
    stiffness = spring_n_per_mm * 1000.0
    product = max(0.0, reduced_mass_kg) * stiffness
    if product <= 0.0:
        return 0.0
    return force_limit_n / math.sqrt(product) * 1000.0


def contact_pressure_n_cm2(force_n: float, contact_area_cm2: float) -> float:
    if contact_area_cm2 <= 0.0:
        return 0.0
    return force_n / contact_area_cm2


def protective_separation_mm(human_speed_mm_s: float, robot_speed_mm_s: float,
                             reaction_time_s: float, stopping_time_s: float,
                             intrusion_mm: float, operator_uncertainty_mm: float,
                             robot_uncertainty_mm: float) -> float:
    """The distance speed and separation monitoring has to hold.

    Six terms, and every one of them is somebody moving or somebody not knowing
    exactly where anybody is. The operator keeps walking for the whole of the
    system's reaction time and the robot's stopping time; the robot keeps moving
    at speed through the reaction time and then decelerates through the stopping
    time, which costs half as much again; the sensing system cannot see a limb
    until it is a certain depth into the detection field; and neither position is
    known exactly. Leave any term out and the distance comes out short in a way
    that only shows up when somebody is hurt.
    """
    operator = human_speed_mm_s * (reaction_time_s + stopping_time_s)
    robot_before_stop = robot_speed_mm_s * reaction_time_s
    robot_stopping = robot_speed_mm_s * stopping_time_s / 2.0
    return (operator + robot_before_stop + robot_stopping + intrusion_mm
            + operator_uncertainty_mm + robot_uncertainty_mm)


def maximum_speed_for_separation_mm_s(separation_mm: float,
                                      human_speed_mm_s: float,
                                      reaction_time_s: float,
                                      stopping_time_s: float,
                                      intrusion_mm: float,
                                      operator_uncertainty_mm: float,
                                      robot_uncertainty_mm: float) -> float:
    """The fastest the robot may move at a given measured separation.

    The exact inverse of the distance formula, and the useful direction of it: a
    cell does not choose a separation and then ask what speed it allows, it
    measures a separation every control cycle and has to know, at once, what
    speed that measurement permits.
    """
    fixed = (human_speed_mm_s * (reaction_time_s + stopping_time_s)
             + intrusion_mm + operator_uncertainty_mm + robot_uncertainty_mm)
    divisor = reaction_time_s + stopping_time_s / 2.0
    if divisor <= 0.0:
        return 0.0
    return max(0.0, (separation_mm - fixed) / divisor)


def lifetime_band_for(bands: list[MttfdBand], years: float) -> str | None:
    """The channel lifetime band, which is undefined below the lowest band.

    A mean time to dangerous failure under three years is not a poor design that
    scores badly, it is a design the simplified method declines to score.
    """
    for row in bands:
        if row.years_from <= years < row.years_to:
            return row.band
    if bands and years >= bands[-1].years_from:
        return bands[-1].band
    return None


def coverage_band_for(bands: list[DcBand], percent: float) -> str:
    for row in bands:
        if row.percent_from <= percent < row.percent_to:
            return row.band
    if bands and percent >= bands[-1].percent_from:
        return bands[-1].band
    return bands[0].band


def choose_speed_zones(speeds: list[float], distances: list[float],
                       budget: int) -> tuple[float, list[int]]:
    """Fit at most ``budget`` safety-rated speed zones to a cell, exactly.

    A safety-rated speed limit is a configured value in the safety controller,
    and a cell has only a handful of them. Every motion segment has its own
    permitted speed -- the slowest of its contact, separation and robot limits --
    but it has to be assigned to one of the configured zones, and the zone it is
    assigned to has to be at or below what the segment permits, or the zone is
    not a safety measure at all.

    Sort the segments by permitted speed ascending and the problem collapses: an
    optimal set of zones always partitions that sorted order into contiguous
    runs, and a run must be configured at its own first (slowest) permitted
    speed, because anything faster would break the segment that permits least.
    Running at anything slower is pure loss. So the only choice left is where to
    cut, and that is a one-dimensional partition solved exactly by

        best[j][t] = min over m of (distance of segments j..m-1) / speed[j]
                                   + best[m][t-1]

    in O(n^2 * budget) time. The result is the shortest total cycle time any
    arrangement of that many zones can achieve -- not a heuristic, and not a
    nearby arrangement that happened to look good to a greedy pass.
    """
    count = len(speeds)
    if count == 0:
        return 0.0, []
    budget = max(1, min(budget, count))
    prefix = [0.0] * (count + 1)
    for index in range(count):
        prefix[index + 1] = prefix[index] + distances[index]

    infinite = float("inf")
    # best[t][j]: the least time to cover segments j..count-1 with t zones.
    best = [[infinite] * (count + 1) for _ in range(budget + 1)]
    cut = [[count] * (count + 1) for _ in range(budget + 1)]
    for zones in range(budget + 1):
        best[zones][count] = 0.0
    for zones in range(1, budget + 1):
        for start in range(count - 1, -1, -1):
            speed = speeds[start]
            if speed <= 0.0:
                continue
            for end in range(start + 1, count + 1):
                tail = best[zones - 1][end]
                if tail == infinite:
                    continue
                candidate = (prefix[end] - prefix[start]) / speed + tail
                if candidate < best[zones][start] - 1e-12:
                    best[zones][start] = candidate
                    cut[zones][start] = end

    total = best[budget][0]
    if total == infinite:
        return infinite, []
    boundaries: list[int] = []
    position = 0
    zones = budget
    while position < count and zones > 0:
        boundaries.append(position)
        position = cut[zones][position]
        zones -= 1
    return total, boundaries


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class ContactView(BaseModel):
    """What the reduced-mass contact model says about this segment."""

    applies: bool
    body_area_id: str
    body_region: str
    specific_area: str
    contact_permitted: bool
    contact_type: str
    transient: bool
    clamping_geometry: bool
    surface_geometry: str
    effective_body_mass_kg: float
    robot_side_mass_kg: float
    reduced_mass_kg: float
    spring_constant_n_per_mm: float
    contact_area_cm2: float
    force_limit_n: float
    pressure_limit_n_cm2: float
    contact_force_n: float
    contact_pressure_n_cm2: float
    transferred_energy_j: float
    energy_limit_j: float
    force_utilisation_pct: float
    pressure_utilisation_pct: float
    energy_utilisation_pct: float
    force_speed_limit_mm_s: float
    pressure_speed_limit_mm_s: float
    measurement_performed: bool
    measured_force_n: float | None
    measured_pressure_n_cm2: float | None
    measurement_deviation_pct: float | None


class SeparationView(BaseModel):
    """What speed and separation monitoring says about this segment."""

    applies: bool
    detection_resolution: str
    intrusion_distance_mm: float
    sensor_reaction_time_s: float
    declared_stopping_time_s: float
    measured_stopping_time_s: float
    stopping_time_allowance_s: float
    human_approach_speed_mm_s: float
    operator_uncertainty_mm: float
    robot_uncertainty_mm: float
    operator_travel_mm: float
    robot_travel_mm: float
    required_separation_mm: float
    measured_separation_mm: float
    separation_margin_mm: float
    separation_speed_limit_mm_s: float


class FunctionalSafetyView(BaseModel):
    """What ISO 13849-1 says about the safety function behind this segment."""

    safety_function_category: str
    architecture: str
    highest_level_for_category: str
    mttfd_years: float
    capped_mttfd_years: float
    mttfd_band: str | None
    diagnostic_coverage_pct: float
    dc_band: str
    ccf_score: int
    ccf_minimum_score: int
    severity: str
    frequency: str
    avoidance: str
    achieved_level: str | None
    required_level: str
    levels_short: int | None
    scoreable: bool


class OperationRow(BaseModel):
    operation_id: str
    cell_id: str
    cell_name: str
    process: str
    segment_index: int
    assessed_on: date
    robot_model: str
    manufacturer: str
    collaborative_mode: str
    segment_distance_mm: float
    tcp_speed_mm_s: float
    configured_speed_limit_mm_s: float
    speed_limit_safety_rated: bool
    moving_mass_kg: float
    payload_kg: float
    rated_payload_kg: float
    task_point_radius_mm: float
    reach_mm: int
    measured_repeatability_mm: float
    published_repeatability_mm: float
    enabling_device_fitted: bool
    automatic_restart: bool
    contact: ContactView
    separation: SeparationView
    functional_safety: FunctionalSafetyView
    permitted_speed_mm_s: float
    binding_limit: str
    speed_margin_mm_s: float
    programmed_segment_time_s: float
    permitted_segment_time_s: float
    runnable: bool
    flags: list[str]
    flag_notes: list[str]
    severity: str | None


class OperationPage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[OperationRow]
    pagination: PageMeta
    summary: dict[str, Any]


class ZoneRow(BaseModel):
    zone_index: int
    configured_speed_mm_s: float
    segments: int
    distance_mm: float
    time_s: float
    slowest_permitted_speed_mm_s: float
    fastest_permitted_speed_mm_s: float
    limiting_operation_id: str
    limiting_body_area: str
    binding_limit: str
    loss_vs_unconstrained_s: float


class ExcludedSegment(BaseModel):
    operation_id: str
    segment_index: int
    collaborative_mode: str
    reason: str
    permitted_speed_mm_s: float
    flags: list[str]


class SpeedZoneRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    plan_id: str = Field(pattern=r"^SZP-[A-Z0-9-]{3,24}$")
    plan_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    cell_id: str = Field(min_length=3, max_length=24)
    zone_budget: int | None = Field(default=None, ge=1, le=32)
    collaborative_mode: str | None = None
    assessed_from: date | None = None
    assessed_to: date | None = None
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _ordered(self) -> "SpeedZoneRequest":
        if self.assessed_from and self.assessed_to \
                and self.assessed_to < self.assessed_from:
            raise ValueError("assessed_to must not be before assessed_from")
        return self


class SpeedZoneResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    plan_name: str
    requested_by: str
    decided_at: datetime
    cell_id: str
    cell_name: str
    robot_model: str
    zone_budget: int
    zones_used: int
    segments_in_scope: int
    segments_zoned: int
    segments_excluded: int
    total_distance_mm: float
    zoned_cycle_time_s: float
    unconstrained_cycle_time_s: float
    single_zone_cycle_time_s: float
    programmed_cycle_time_s: float
    penalty_vs_unconstrained_s: float
    penalty_vs_unconstrained_pct: float
    saving_vs_single_zone_s: float
    saving_vs_single_zone_pct: float
    marginal_gain_of_one_more_zone_s: float
    zones: list[ZoneRow]
    excluded: list[ExcludedSegment]
    warnings: list[str]


class CellValidationRow(BaseModel):
    cell_id: str
    name: str
    process: str
    robot_model: str
    manufacturer: str
    detection_resolution: str
    intrusion_distance_mm: float
    sensor_reaction_time_s: float
    speed_zone_budget: int
    segments: int
    segments_with_findings: int
    segments_clear: int
    segments_not_runnable: int
    by_collaborative_mode: dict[str, int]
    by_flag: dict[str, int]
    by_severity: dict[str, int]
    worst_severity: str | None
    first_assessed_on: date
    last_assessed_on: date
    total_distance_mm: float
    lowest_permitted_speed_mm_s: float
    limiting_operation_id: str
    limiting_body_area: str
    limiting_constraint: str
    zoned_cycle_time_s: float | None
    unconstrained_cycle_time_s: float | None
    programmed_cycle_time_s: float
    zoning_penalty_pct: float | None
    compliant: bool
    findings: list[str]


class CellValidationPage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[CellValidationRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    """The campaign: 120 cells, 6,500 motion segments, three models each.

    Every segment is assessed independently -- nothing about one segment changes
    the verdict on another -- so the whole file is assessed once at boot and the
    endpoints read the result. The speed-zone endpoint is the exception, because
    a zone is a property of the cell and not of the segment: it takes the
    per-segment permitted speeds this assessment produced and fits a small
    number of configured speeds to them.
    """

    def __init__(self, raw: dict[str, Any]) -> None:
        if "policy" not in raw or not isinstance(raw["policy"], dict):
            raise ValueError("dataset is missing the 'policy' object")
        self.policy = Policy.model_validate(raw["policy"])
        self.as_of: datetime = self.policy.as_of_utc

        self.area_rows: list[BodyArea] = parse_rows(BodyArea, raw, "body_areas")
        self.model_rows: list[RobotModel] = parse_rows(RobotModel, raw,
                                                       "robot_models")
        self.mode_rows: list[CollaborativeMode] = parse_rows(
            CollaborativeMode, raw, "collaborative_modes")
        self.level_rows: list[PerformanceLevel] = parse_rows(
            PerformanceLevel, raw, "performance_levels")
        self.category_rows: list[Category] = parse_rows(Category, raw,
                                                        "categories")
        self.lookup_rows: list[PlLookupRow] = parse_rows(PlLookupRow, raw,
                                                         "pl_lookup")
        self.graph_rows: list[RiskGraphRow] = parse_rows(RiskGraphRow, raw,
                                                         "risk_graph")
        self.mttfd_rows: list[MttfdBand] = parse_rows(MttfdBand, raw,
                                                      "mttfd_bands")
        self.dc_rows: list[DcBand] = parse_rows(DcBand, raw, "dc_bands")
        self.resolution_rows: list[DetectionResolution] = parse_rows(
            DetectionResolution, raw, "detection_resolutions")
        self.cell_rows: list[Cell] = parse_rows(Cell, raw, "cells")
        self.operation_rows: list[Operation] = parse_rows(Operation, raw,
                                                          "operations")

        self.areas = {row.body_area_id: row for row in self.area_rows}
        self.models = {row.model: row for row in self.model_rows}
        self.modes = {row.mode: row for row in self.mode_rows}
        self.categories = {row.category: row for row in self.category_rows}
        self.cells = {row.cell_id: row for row in self.cell_rows}
        self.lookup = {(row.category, row.mttfd_band, row.dc_band): row.level
                       for row in self.lookup_rows}
        self.graph = {(row.severity, row.frequency, row.avoidance):
                      row.required_level for row in self.graph_rows}
        self.operations = {row.operation_id: row for row in self.operation_rows}
        self.order = [row.operation_id for row in self.operation_rows]

        if len(self.areas) != len(self.area_rows):
            raise ValueError("duplicate body_area_id in the dataset")
        if len(self.models) != len(self.model_rows):
            raise ValueError("duplicate robot model in the dataset")
        if len(self.cells) != len(self.cell_rows):
            raise ValueError("duplicate cell_id in the dataset")
        if len(self.operations) != len(self.operation_rows):
            raise ValueError("duplicate operation_id in the dataset")
        for row in self.operation_rows:
            if row.cell_id not in self.cells:
                raise ValueError(f"{row.operation_id} names unknown cell "
                                 f"{row.cell_id}")
            if row.robot_model not in self.models:
                raise ValueError(f"{row.operation_id} names unknown robot "
                                 f"{row.robot_model}")
            if row.body_area_id not in self.areas:
                raise ValueError(f"{row.operation_id} names unknown body area "
                                 f"{row.body_area_id}")
            if row.collaborative_mode not in self.modes:
                raise ValueError(f"{row.operation_id} names unknown "
                                 f"collaborative mode {row.collaborative_mode}")
        for cell in self.cell_rows:
            if cell.robot_model not in self.models:
                raise ValueError(f"{cell.cell_id} names unknown robot "
                                 f"{cell.robot_model}")

        self.lock = threading.RLock()
        self.committed: dict[str, dict[str, Any]] = {}
        self.views: dict[str, dict[str, Any]] = {}
        self.flags: dict[str, list[str]] = {}
        self.rows: dict[str, OperationRow] = {}
        self.by_cell: dict[str, list[str]] = defaultdict(list)
        self._evaluate()
        self.cell_views: dict[str, CellValidationRow] = {}
        for cell_id in self.cells:
            self.cell_views[cell_id] = self._cell_row(cell_id)

    # ------------------------------------------------------------------ #
    # Assessment                                                         #
    # ------------------------------------------------------------------ #
    def assess(self, record: Operation) -> dict[str, Any]:
        """Everything that follows from one segment's own numbers."""
        cell = self.cells[record.cell_id]
        model = self.models[record.robot_model]
        area = self.areas[record.body_area_id]

        robot_side = record.moving_mass_kg / 2.0 + record.payload_kg
        reduced = effective_mass_kg(record.moving_mass_kg, record.payload_kg,
                                    area.effective_mass_kg)
        multiplier = (1.0 if record.contact_type == "QUASI_STATIC"
                      else self.policy.transient_multiplier)
        force_limit = area.quasi_static_force_n * multiplier
        pressure_limit = area.quasi_static_pressure_n_cm2 * multiplier
        spring = area.spring_constant_n_per_mm
        force = contact_force_n(record.tcp_speed_mm_s, reduced, spring)
        pressure = contact_pressure_n_cm2(force, record.contact_area_cm2)
        energy = transferred_energy_j(record.tcp_speed_mm_s, reduced)
        energy_limit = maximum_energy_j(force_limit, spring)
        speed_limit = maximum_speed_mm_s(force_limit, reduced, spring)
        pressure_speed_limit = maximum_speed_mm_s(
            pressure_limit * record.contact_area_cm2, reduced, spring)

        stopping_time = model.category_1_stopping_time_s
        required_gap = protective_separation_mm(
            cell.human_approach_speed_mm_s, record.tcp_speed_mm_s,
            cell.sensor_reaction_time_s, stopping_time,
            cell.intrusion_distance_mm, cell.operator_uncertainty_mm,
            cell.robot_uncertainty_mm)
        separation_speed_limit = maximum_speed_for_separation_mm_s(
            record.measured_separation_mm, cell.human_approach_speed_mm_s,
            cell.sensor_reaction_time_s, stopping_time,
            cell.intrusion_distance_mm, cell.operator_uncertainty_mm,
            cell.robot_uncertainty_mm)

        capped = min(record.mttfd_years, self.policy.mttfd_cap_years)
        lifetime = lifetime_band_for(self.mttfd_rows, capped)
        coverage = coverage_band_for(self.dc_rows,
                                     record.diagnostic_coverage_pct)
        achieved = (None if lifetime is None
                    else self.lookup.get((record.safety_function_category,
                                          lifetime, coverage)))
        needed = self.graph.get((record.severity, record.frequency,
                                 record.avoidance), "e")
        highest = self.categories[record.safety_function_category].highest_level

        # The speed this segment may actually run at is the slowest limit that
        # applies to it, and which limits apply depends on the collaborative
        # operation in force. A hand-guided segment is constrained by neither
        # the contact model nor the separation model, because the operator is
        # holding the robot and commanding every millimetre of its motion.
        governing: list[tuple[str, float]] = []
        if record.collaborative_mode == "POWER_AND_FORCE_LIMITING":
            governing.append(("CONTACT_FORCE", speed_limit))
            governing.append(("CONTACT_PRESSURE", pressure_speed_limit))
        if record.collaborative_mode == "SPEED_AND_SEPARATION_MONITORING":
            governing.append(("SEPARATION", separation_speed_limit))
        governing.append(("ROBOT_MAXIMUM", float(model.maximum_tcp_speed_mm_s)))
        binding, permitted = min(governing, key=lambda row: (row[1], row[0]))

        deviation: float | None = None
        if record.measurement_performed and record.measured_force_n is not None \
                and force > 1e-9:
            deviation = (record.measured_force_n - force) / force * 100.0

        return {
            "cell": cell, "model": model, "area": area,
            "robot_side_mass_kg": robot_side,
            "reduced_mass_kg": reduced,
            "transient": record.contact_type == "TRANSIENT",
            "force_limit_n": force_limit,
            "pressure_limit_n_cm2": pressure_limit,
            "contact_force_n": force,
            "contact_pressure_n_cm2": pressure,
            "transferred_energy_j": energy,
            "energy_limit_j": energy_limit,
            "force_speed_limit_mm_s": speed_limit,
            "pressure_speed_limit_mm_s": pressure_speed_limit,
            "required_separation_mm": required_gap,
            "separation_speed_limit_mm_s": separation_speed_limit,
            "declared_stopping_time_s": stopping_time,
            "capped_mttfd_years": capped,
            "mttfd_band": lifetime,
            "dc_band": coverage,
            "achieved_level": achieved,
            "required_level": needed,
            "highest_level_for_category": highest,
            "permitted_speed_mm_s": permitted,
            "binding_limit": binding,
            "contact_permitted": area.contact_permitted,
            "rated_payload_kg": model.rated_payload_kg,
            "reach_mm": model.reach_mm,
            "published_repeatability_mm": model.repeatability_mm,
            "measurement_deviation_pct": deviation,
        }

    def _flags(self, record: Operation, view: dict[str, Any]) -> list[str]:
        """Every finding this segment's own numbers support, and no other."""
        found: list[str] = []
        mode = record.collaborative_mode
        order = PERFORMANCE_LEVEL_ORDER
        policy = self.policy
        if mode == "POWER_AND_FORCE_LIMITING":
            if not view["contact_permitted"]:
                found.append("CONTACT_WITH_PROHIBITED_REGION")
            if record.surface_geometry == "SHARP":
                found.append("SHARP_EDGE_IN_CONTACT_PATH")
            if record.clamping_geometry and record.contact_type == "TRANSIENT":
                found.append("CLAMPING_ASSESSED_AS_TRANSIENT")
            over_force = view["contact_force_n"] > view["force_limit_n"] + 1e-9
            over_pressure = (view["contact_pressure_n_cm2"]
                             > view["pressure_limit_n_cm2"] + 1e-9)
            if view["transient"]:
                if over_force:
                    found.append("TRANSIENT_FORCE_EXCEEDED")
                if over_pressure:
                    found.append("TRANSIENT_PRESSURE_EXCEEDED")
            else:
                if over_force:
                    found.append("QUASI_STATIC_FORCE_EXCEEDED")
                if over_pressure:
                    found.append("QUASI_STATIC_PRESSURE_EXCEEDED")
            if record.configured_speed_limit_mm_s \
                    > view["force_speed_limit_mm_s"] + 1e-9:
                found.append("SPEED_ABOVE_BIOMECHANICAL_LIMIT")
            if record.measurement_performed \
                    and record.measured_force_n is not None \
                    and view["contact_force_n"] > 1e-9 \
                    and abs(record.measured_force_n - view["contact_force_n"]) \
                    / view["contact_force_n"] > policy.measurement_tolerance:
                found.append("MEASUREMENT_DISAGREES_WITH_MODEL")
        if mode == "SPEED_AND_SEPARATION_MONITORING" \
                and record.measured_separation_mm \
                < view["required_separation_mm"] - 1e-9:
            found.append("SEPARATION_DISTANCE_INSUFFICIENT")
        if mode == "HAND_GUIDING" and not record.enabling_device_fitted:
            found.append("HAND_GUIDING_WITHOUT_ENABLING_DEVICE")
        if mode in ("SAFETY_RATED_MONITORED_STOP",
                    "SPEED_AND_SEPARATION_MONITORING") \
                and record.automatic_restart:
            found.append("RESTART_NOT_PREVENTED")
        if mode in ("POWER_AND_FORCE_LIMITING",
                    "SPEED_AND_SEPARATION_MONITORING", "HAND_GUIDING") \
                and not record.speed_limit_safety_rated:
            found.append("SPEED_LIMIT_NOT_SAFETY_RATED")
        if record.measured_stopping_time_s \
                > view["declared_stopping_time_s"] \
                * policy.stopping_time_tolerance + 1e-12:
            found.append("STOPPING_TIME_EXCEEDS_DECLARED")
        if record.measured_repeatability_mm \
                > view["published_repeatability_mm"] \
                * policy.repeatability_tolerance + 1e-12:
            found.append("REPEATABILITY_OUT_OF_SPECIFICATION")
        if record.payload_kg > view["rated_payload_kg"] + 1e-9:
            found.append("PAYLOAD_EXCEEDS_RATING")
        if record.task_point_radius_mm > view["reach_mm"] + 1e-9:
            found.append("REACH_EXCEEDED")
        if record.mttfd_years > policy.mttfd_cap_years + 1e-9:
            found.append("MTTFD_ABOVE_CAP")
        if record.safety_function_category in ("2", "3", "4") \
                and record.ccf_score < policy.ccf_minimum_score:
            found.append("CCF_SCORE_BELOW_MINIMUM")
        if (record.safety_function_category in ("2", "3")
                and view["dc_band"] == "NONE") \
                or (record.safety_function_category == "4"
                    and view["dc_band"] != "HIGH"):
            found.append("DIAGNOSTIC_COVERAGE_INSUFFICIENT")
        if order[view["highest_level_for_category"]] \
                < order[view["required_level"]]:
            found.append("ARCHITECTURE_CANNOT_REACH_LEVEL")
        if view["achieved_level"] is None \
                or order[view["achieved_level"]] < order[view["required_level"]]:
            found.append("PERFORMANCE_LEVEL_BELOW_REQUIRED")
        return sorted(set(found))

    def _evaluate(self) -> None:
        for identifier in self.order:
            record = self.operations[identifier]
            view = self.assess(record)
            self.views[identifier] = view
            self.flags[identifier] = self._flags(record, view)
            self.by_cell[record.cell_id].append(identifier)
        for identifier in self.order:
            self.rows[identifier] = self._row(identifier)

    # ------------------------------------------------------------------ #
    # Presentation                                                       #
    # ------------------------------------------------------------------ #
    def _row(self, identifier: str) -> OperationRow:
        record = self.operations[identifier]
        view = self.views[identifier]
        found = self.flags[identifier]
        cell: Cell = view["cell"]
        model: RobotModel = view["model"]
        area: BodyArea = view["area"]
        order = PERFORMANCE_LEVEL_ORDER

        force_limit = view["force_limit_n"]
        pressure_limit = view["pressure_limit_n_cm2"]
        energy_limit = view["energy_limit_j"]
        contact = ContactView(
            applies=record.collaborative_mode == "POWER_AND_FORCE_LIMITING",
            body_area_id=area.body_area_id, body_region=area.body_region,
            specific_area=area.specific_area,
            contact_permitted=area.contact_permitted,
            contact_type=record.contact_type, transient=view["transient"],
            clamping_geometry=record.clamping_geometry,
            surface_geometry=record.surface_geometry,
            effective_body_mass_kg=area.effective_mass_kg,
            robot_side_mass_kg=round(view["robot_side_mass_kg"], 4),
            reduced_mass_kg=round(view["reduced_mass_kg"], 5),
            spring_constant_n_per_mm=area.spring_constant_n_per_mm,
            contact_area_cm2=record.contact_area_cm2,
            force_limit_n=round(force_limit, 3),
            pressure_limit_n_cm2=round(pressure_limit, 3),
            contact_force_n=round(view["contact_force_n"], 3),
            contact_pressure_n_cm2=round(view["contact_pressure_n_cm2"], 3),
            transferred_energy_j=round(view["transferred_energy_j"], 5),
            energy_limit_j=round(energy_limit, 5),
            force_utilisation_pct=round(
                view["contact_force_n"] / force_limit * 100.0, 2)
            if force_limit > 0 else 0.0,
            pressure_utilisation_pct=round(
                view["contact_pressure_n_cm2"] / pressure_limit * 100.0, 2)
            if pressure_limit > 0 else 0.0,
            energy_utilisation_pct=round(
                view["transferred_energy_j"] / energy_limit * 100.0, 2)
            if energy_limit > 0 else 0.0,
            force_speed_limit_mm_s=round(view["force_speed_limit_mm_s"], 2),
            pressure_speed_limit_mm_s=round(view["pressure_speed_limit_mm_s"],
                                            2),
            measurement_performed=record.measurement_performed,
            measured_force_n=record.measured_force_n,
            measured_pressure_n_cm2=record.measured_pressure_n_cm2,
            measurement_deviation_pct=(
                None if view["measurement_deviation_pct"] is None
                else round(view["measurement_deviation_pct"], 3)))

        separation = SeparationView(
            applies=record.collaborative_mode
            == "SPEED_AND_SEPARATION_MONITORING",
            detection_resolution=cell.detection_resolution,
            intrusion_distance_mm=cell.intrusion_distance_mm,
            sensor_reaction_time_s=cell.sensor_reaction_time_s,
            declared_stopping_time_s=view["declared_stopping_time_s"],
            measured_stopping_time_s=record.measured_stopping_time_s,
            stopping_time_allowance_s=round(
                view["declared_stopping_time_s"]
                * self.policy.stopping_time_tolerance, 4),
            human_approach_speed_mm_s=cell.human_approach_speed_mm_s,
            operator_uncertainty_mm=cell.operator_uncertainty_mm,
            robot_uncertainty_mm=cell.robot_uncertainty_mm,
            operator_travel_mm=round(
                cell.human_approach_speed_mm_s
                * (cell.sensor_reaction_time_s
                   + view["declared_stopping_time_s"]), 2),
            robot_travel_mm=round(
                record.tcp_speed_mm_s
                * (cell.sensor_reaction_time_s
                   + view["declared_stopping_time_s"] / 2.0), 2),
            required_separation_mm=round(view["required_separation_mm"], 2),
            measured_separation_mm=record.measured_separation_mm,
            separation_margin_mm=round(
                record.measured_separation_mm - view["required_separation_mm"],
                2),
            separation_speed_limit_mm_s=round(
                view["separation_speed_limit_mm_s"], 2))

        achieved = view["achieved_level"]
        needed = view["required_level"]
        safety = FunctionalSafetyView(
            safety_function_category=record.safety_function_category,
            architecture=self.categories[
                record.safety_function_category].architecture,
            highest_level_for_category=view["highest_level_for_category"],
            mttfd_years=record.mttfd_years,
            capped_mttfd_years=view["capped_mttfd_years"],
            mttfd_band=view["mttfd_band"],
            diagnostic_coverage_pct=record.diagnostic_coverage_pct,
            dc_band=view["dc_band"], ccf_score=record.ccf_score,
            ccf_minimum_score=self.policy.ccf_minimum_score,
            severity=record.severity, frequency=record.frequency,
            avoidance=record.avoidance, achieved_level=achieved,
            required_level=needed,
            levels_short=(None if achieved is None
                          else max(0, order[needed] - order[achieved])),
            scoreable=achieved is not None)

        # The permitted speed is rounded DOWN to the hundredth of a
        # millimetre a second it is reported at, never to the nearest one. A
        # speed limit rounded up is a speed limit above the limit, and a zone
        # configured at it would be a zone that breaks the segment it was sized
        # for -- by a vanishing amount, which is exactly the kind of error that
        # survives review.
        permitted = math.floor(view["permitted_speed_mm_s"] * 100.0) / 100.0
        programmed_time = (record.segment_distance_mm / record.tcp_speed_mm_s
                           if record.tcp_speed_mm_s > 0 else 0.0)
        permitted_time = (record.segment_distance_mm / permitted
                          if permitted > 0 else float("inf"))
        runnable = permitted > 0.0 and not set(found) & set(PROHIBITING_FLAGS)
        severity = None
        if found:
            severity = max((SEVERITY_OF_FLAG[name] for name in found),
                           key=lambda name: SEVERITY_RANK[name])
        return OperationRow(
            operation_id=identifier, cell_id=record.cell_id, cell_name=cell.name,
            process=cell.process, segment_index=record.segment_index,
            assessed_on=record.assessed_on, robot_model=record.robot_model,
            manufacturer=model.manufacturer,
            collaborative_mode=record.collaborative_mode,
            segment_distance_mm=record.segment_distance_mm,
            tcp_speed_mm_s=record.tcp_speed_mm_s,
            configured_speed_limit_mm_s=record.configured_speed_limit_mm_s,
            speed_limit_safety_rated=record.speed_limit_safety_rated,
            moving_mass_kg=record.moving_mass_kg, payload_kg=record.payload_kg,
            rated_payload_kg=model.rated_payload_kg,
            task_point_radius_mm=record.task_point_radius_mm,
            reach_mm=model.reach_mm,
            measured_repeatability_mm=record.measured_repeatability_mm,
            published_repeatability_mm=model.repeatability_mm,
            enabling_device_fitted=record.enabling_device_fitted,
            automatic_restart=record.automatic_restart,
            contact=contact, separation=separation, functional_safety=safety,
            permitted_speed_mm_s=permitted,
            binding_limit=view["binding_limit"],
            speed_margin_mm_s=round(permitted - record.tcp_speed_mm_s, 2),
            programmed_segment_time_s=round(programmed_time, 5),
            permitted_segment_time_s=(round(permitted_time, 5)
                                      if permitted > 0 else 0.0),
            runnable=runnable, flags=found,
            flag_notes=[FLAGS[name] for name in found], severity=severity)

    # ------------------------------------------------------------------ #
    # Speed zones                                                        #
    # ------------------------------------------------------------------ #
    def zoneable(self, identifiers: list[str]) -> tuple[list[str], list[str]]:
        """Split a cell's segments into those a zone can govern and those it cannot.

        A segment that must not run in this collaborative operation at all -- a
        motion that can reach the head, a sharp tool in the contact path, a
        safety function that does not reach the level the risk graph asks for --
        is not a segment to be slowed down. Slowing it down does not make it
        permissible, and leaving it in the optimisation would let it drag the
        whole cell's cycle time down for a motion that is not going to run.
        """
        zoneable: list[str] = []
        excluded: list[str] = []
        for identifier in identifiers:
            row = self.rows[identifier]
            if row.runnable:
                zoneable.append(identifier)
            else:
                excluded.append(identifier)
        return zoneable, excluded

    def zone_plan(self, identifiers: list[str],
                  budget: int) -> dict[str, Any]:
        """Fit at most ``budget`` safety-rated speeds to these segments, exactly."""
        ordered = sorted(identifiers,
                         key=lambda name: (self.rows[name].permitted_speed_mm_s,
                                           name))
        speeds = [self.rows[name].permitted_speed_mm_s for name in ordered]
        distances = [self.rows[name].segment_distance_mm for name in ordered]
        total, boundaries = choose_speed_zones(speeds, distances, budget)
        unconstrained = sum(
            distance / speed for distance, speed in zip(distances, speeds)
            if speed > 0)
        single = (sum(distances) / speeds[0] if speeds and speeds[0] > 0
                  else 0.0)
        return {"order": ordered, "speeds": speeds, "distances": distances,
                "cycle_time_s": total, "boundaries": boundaries,
                "unconstrained_s": unconstrained, "single_zone_s": single}

    # ------------------------------------------------------------------ #
    # Per-cell validation                                                #
    # ------------------------------------------------------------------ #
    def _cell_row(self, cell_id: str) -> CellValidationRow:
        cell = self.cells[cell_id]
        model = self.models[cell.robot_model]
        identifiers = self.by_cell.get(cell_id, [])
        rows = [self.rows[name] for name in identifiers]
        mode_counts: dict[str, int] = defaultdict(int)
        flag_counts: dict[str, int] = defaultdict(int)
        severity_counts: dict[str, int] = defaultdict(int)
        for row in rows:
            mode_counts[row.collaborative_mode] += 1
            for name in row.flags:
                flag_counts[name] += 1
            if row.severity:
                severity_counts[row.severity] += 1

        slowest = min(rows, key=lambda row: (row.permitted_speed_mm_s,
                                             row.operation_id))
        zoneable, excluded = self.zoneable(identifiers)
        plan: dict[str, Any] | None = None
        if zoneable:
            plan = self.zone_plan(zoneable, cell.speed_zone_budget)
        worst = None
        if severity_counts:
            worst = max(severity_counts, key=lambda name: SEVERITY_RANK[name])

        findings: list[str] = []
        for name, count in sorted(flag_counts.items(),
                                  key=lambda item: (-SEVERITY_RANK[
                                      SEVERITY_OF_FLAG[item[0]]], item[0])):
            findings.append(f"{count} of {len(rows)} segments: "
                            f"{FLAGS[name]}")
        if excluded:
            findings.append(f"{len(excluded)} of {len(rows)} segments cannot "
                            "run in the collaborative operation they are "
                            "assigned to at any speed.")

        zoned = plan["cycle_time_s"] if plan else None
        unconstrained = plan["unconstrained_s"] if plan else None
        penalty = None
        if zoned is not None and unconstrained is not None \
                and unconstrained > 0 and math.isfinite(zoned):
            penalty = (zoned - unconstrained) / unconstrained * 100.0
        return CellValidationRow(
            cell_id=cell_id, name=cell.name, process=cell.process,
            robot_model=cell.robot_model, manufacturer=model.manufacturer,
            detection_resolution=cell.detection_resolution,
            intrusion_distance_mm=cell.intrusion_distance_mm,
            sensor_reaction_time_s=cell.sensor_reaction_time_s,
            speed_zone_budget=cell.speed_zone_budget, segments=len(rows),
            segments_with_findings=sum(1 for row in rows if row.flags),
            segments_clear=sum(1 for row in rows if not row.flags),
            segments_not_runnable=len(excluded),
            by_collaborative_mode=dict(sorted(mode_counts.items())),
            by_flag=dict(sorted(flag_counts.items())),
            by_severity=dict(sorted(severity_counts.items())),
            worst_severity=worst,
            first_assessed_on=min(row.assessed_on for row in rows),
            last_assessed_on=max(row.assessed_on for row in rows),
            total_distance_mm=round(sum(row.segment_distance_mm
                                        for row in rows), 2),
            lowest_permitted_speed_mm_s=slowest.permitted_speed_mm_s,
            limiting_operation_id=slowest.operation_id,
            limiting_body_area=slowest.contact.specific_area,
            limiting_constraint=slowest.binding_limit,
            zoned_cycle_time_s=(None if zoned is None or not math.isfinite(zoned)
                                else round(zoned, 4)),
            unconstrained_cycle_time_s=(None if unconstrained is None
                                        else round(unconstrained, 4)),
            programmed_cycle_time_s=round(
                sum(row.programmed_segment_time_s for row in rows), 4),
            zoning_penalty_pct=(None if penalty is None else round(penalty, 3)),
            compliant=not any(row.flags for row in rows), findings=findings)


# =========================================================================== #
# Application                                                                 #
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
    logger.info("Loaded %d motion segments across %d cells on %d robot models",
                len(state.engine.operations), len(state.engine.cells),
                len(state.engine.models))
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set "
                       "COBOT_API_KEYS.")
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
            "operations": len(engine.operations), "cells": len(engine.cells),
            "robot_models": len(engine.models),
            "body_areas": len(engine.areas),
            "collaborative_modes": len(engine.modes),
            "prohibited_body_areas": sum(
                1 for area in engine.area_rows if not area.contact_permitted),
            "segments_with_findings": sum(
                1 for found in engine.flags.values() if found),
            "segments_not_runnable": sum(
                1 for row in engine.rows.values() if not row.runnable),
            "as_of_utc": engine.as_of.isoformat(),
            "speed_zone_plans_recorded": len(engine.committed),
            "uptime_seconds": int((utcnow()
                                   - state.started_at).total_seconds())}


def _unknown(values: list[str], known: set[str], code: str,
             label: str) -> None:
    missing = sorted(set(values) - known)
    if missing:
        raise api_error(404, code, f"Unknown {label}.",
                        {"unknown": missing, "known": sorted(known)[:40]})


@app.get("/api/v1/operations", response_model=OperationPage,
         tags=["operations"])
def operations(
        actor: Annotated[str, Depends(require_api_key)],
        cell_id: Annotated[list[str] | None, Query()] = None,
        robot_model: Annotated[list[str] | None, Query()] = None,
        manufacturer: Annotated[list[str] | None, Query()] = None,
        collaborative_mode: Annotated[list[str] | None, Query()] = None,
        body_area_id: Annotated[list[str] | None, Query()] = None,
        body_region: Annotated[list[str] | None, Query()] = None,
        safety_function_category: Annotated[list[str] | None, Query()] = None,
        flag: Annotated[list[str] | None, Query()] = None,
        severity: Annotated[list[str] | None, Query()] = None,
        binding_limit: Annotated[str | None,
                                 Query(pattern="^(CONTACT_FORCE|"
                                       "CONTACT_PRESSURE|SEPARATION|"
                                       "ROBOT_MAXIMUM)$")] = None,
        contact_type: Annotated[str | None,
                                Query(pattern="^(TRANSIENT|"
                                      "QUASI_STATIC)$")] = None,
        surface_geometry: Annotated[str | None,
                                    Query(pattern="^(ROUNDED|FLAT|EDGE|"
                                          "SHARP)$")] = None,
        assessed_on: date | None = None,
        assessed_from: date | None = None,
        assessed_to: date | None = None,
        runnable: bool | None = None,
        has_findings: bool | None = None,
        contact_permitted: bool | None = None,
        measurement_performed: bool | None = None,
        over_speed: bool | None = None,
        min_force_utilisation_pct: Annotated[float | None, Query(ge=0)] = None,
        min_pressure_utilisation_pct: Annotated[float | None,
                                                Query(ge=0)] = None,
        max_permitted_speed_mm_s: Annotated[float | None, Query(gt=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(assessed_on|permitted_speed|"
                                      "force_utilisation|pressure_utilisation|"
                                      "speed_margin|separation_margin|"
                                      "operation_id)$")] = "operation_id",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50) -> OperationPage:
    """Every motion segment: the contact model, the separation model, the
    performance level, and the speed the slowest of the three permits."""
    engine = state.engine
    if cell_id:
        _unknown(cell_id, set(engine.cells), "CELL_NOT_FOUND", "cell")
    if robot_model:
        _unknown(robot_model, set(engine.models), "ROBOT_MODEL_NOT_FOUND",
                 "robot model")
    if manufacturer:
        _unknown(manufacturer, {row.manufacturer for row in engine.model_rows},
                 "MANUFACTURER_NOT_FOUND", "manufacturer")
    if collaborative_mode:
        _unknown(collaborative_mode, set(engine.modes), "MODE_NOT_FOUND",
                 "collaborative mode")
    if body_area_id:
        _unknown(body_area_id, set(engine.areas), "BODY_AREA_NOT_FOUND",
                 "body area")
    if body_region:
        _unknown(body_region, {row.body_region for row in engine.area_rows},
                 "BODY_REGION_NOT_FOUND", "body region")
    if safety_function_category:
        _unknown(safety_function_category, set(engine.categories),
                 "CATEGORY_NOT_FOUND", "category")
    if flag:
        _unknown(flag, set(FLAGS), "FLAG_NOT_FOUND", "flag")
    if severity:
        _unknown(severity, set(SEVERITY_RANK), "SEVERITY_NOT_FOUND", "severity")
    if assessed_from and assessed_to and assessed_to < assessed_from:
        raise api_error(422, "DATE_RANGE_INVALID",
                        "assessed_to must not be before assessed_from.",
                        {"assessed_from": assessed_from.isoformat(),
                         "assessed_to": assessed_to.isoformat()})

    rows = list(engine.rows.values())
    if cell_id:
        wanted = set(cell_id)
        rows = [r for r in rows if r.cell_id in wanted]
    if robot_model:
        wanted = set(robot_model)
        rows = [r for r in rows if r.robot_model in wanted]
    if manufacturer:
        wanted = set(manufacturer)
        rows = [r for r in rows if r.manufacturer in wanted]
    if collaborative_mode:
        wanted = set(collaborative_mode)
        rows = [r for r in rows if r.collaborative_mode in wanted]
    if body_area_id:
        wanted = set(body_area_id)
        rows = [r for r in rows if r.contact.body_area_id in wanted]
    if body_region:
        wanted = set(body_region)
        rows = [r for r in rows if r.contact.body_region in wanted]
    if safety_function_category:
        wanted = set(safety_function_category)
        rows = [r for r in rows
                if r.functional_safety.safety_function_category in wanted]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        wanted = set(severity)
        rows = [r for r in rows if r.severity in wanted]
    if binding_limit:
        rows = [r for r in rows if r.binding_limit == binding_limit]
    if contact_type:
        rows = [r for r in rows if r.contact.contact_type == contact_type]
    if surface_geometry:
        rows = [r for r in rows
                if r.contact.surface_geometry == surface_geometry]
    if assessed_on:
        rows = [r for r in rows if r.assessed_on == assessed_on]
    if assessed_from:
        rows = [r for r in rows if r.assessed_on >= assessed_from]
    if assessed_to:
        rows = [r for r in rows if r.assessed_on <= assessed_to]
    if runnable is not None:
        rows = [r for r in rows if r.runnable == runnable]
    if has_findings is not None:
        rows = [r for r in rows if bool(r.flags) == has_findings]
    if contact_permitted is not None:
        rows = [r for r in rows
                if r.contact.contact_permitted == contact_permitted]
    if measurement_performed is not None:
        rows = [r for r in rows
                if r.contact.measurement_performed == measurement_performed]
    if over_speed is not None:
        rows = [r for r in rows if (r.speed_margin_mm_s < 0.0) == over_speed]
    if min_force_utilisation_pct is not None:
        rows = [r for r in rows
                if r.contact.force_utilisation_pct >= min_force_utilisation_pct]
    if min_pressure_utilisation_pct is not None:
        rows = [r for r in rows if r.contact.pressure_utilisation_pct
                >= min_pressure_utilisation_pct]
    if max_permitted_speed_mm_s is not None:
        rows = [r for r in rows
                if r.permitted_speed_mm_s <= max_permitted_speed_mm_s]

    keys = {
        "assessed_on": lambda r: (r.assessed_on, r.operation_id),
        "permitted_speed": lambda r: (r.permitted_speed_mm_s, r.operation_id),
        "force_utilisation": lambda r: (r.contact.force_utilisation_pct,
                                        r.operation_id),
        "pressure_utilisation": lambda r: (r.contact.pressure_utilisation_pct,
                                           r.operation_id),
        "speed_margin": lambda r: (r.speed_margin_mm_s, r.operation_id),
        "separation_margin": lambda r: (r.separation.separation_margin_mm,
                                        r.operation_id),
        "operation_id": lambda r: r.operation_id,
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    mode_counts: dict[str, int] = defaultdict(int)
    binding_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for name in row.flags:
            flag_counts[name] += 1
        if row.severity:
            severity_counts[row.severity] += 1
        mode_counts[row.collaborative_mode] += 1
        binding_counts[row.binding_limit] += 1
    contact_rows = [r for r in rows if r.contact.applies]
    summary = {
        "segments": len(rows),
        "cells": len({r.cell_id for r in rows}),
        "robot_models": len({r.robot_model for r in rows}),
        "segments_with_findings": sum(1 for r in rows if r.flags),
        "segments_clear": sum(1 for r in rows if not r.flags),
        "segments_not_runnable": sum(1 for r in rows if not r.runnable),
        "segments_above_permitted_speed": sum(1 for r in rows
                                              if r.speed_margin_mm_s < 0.0),
        "total_distance_mm": round(sum(r.segment_distance_mm for r in rows), 2),
        "programmed_time_s": round(sum(r.programmed_segment_time_s
                                       for r in rows), 3),
        "permitted_time_s": round(sum(r.permitted_segment_time_s
                                      for r in rows), 3),
        "mean_force_utilisation_pct": round(
            statistics.fmean(r.contact.force_utilisation_pct
                             for r in contact_rows), 3) if contact_rows else 0.0,
        "mean_pressure_utilisation_pct": round(
            statistics.fmean(r.contact.pressure_utilisation_pct
                             for r in contact_rows), 3) if contact_rows else 0.0,
        "lowest_permitted_speed_mm_s": (
            min(r.permitted_speed_mm_s for r in rows) if rows else 0.0),
        "by_collaborative_mode": dict(sorted(mode_counts.items())),
        "by_binding_limit": dict(sorted(binding_counts.items())),
        "by_flag": dict(sorted(flag_counts.items())),
        "by_severity": dict(sorted(severity_counts.items())),
    }
    return OperationPage(as_of_utc=engine.as_of,
                         standard=engine.policy.standard,
                         data=page_rows, pagination=meta, summary=summary)


@app.get("/api/v1/cells/validation", response_model=CellValidationPage,
         tags=["cells"])
def cell_validation(
        actor: Annotated[str, Depends(require_api_key)],
        cell_id: Annotated[list[str] | None, Query()] = None,
        process: Annotated[list[str] | None, Query()] = None,
        robot_model: Annotated[list[str] | None, Query()] = None,
        detection_resolution: Annotated[list[str] | None, Query()] = None,
        flag: Annotated[list[str] | None, Query()] = None,
        worst_severity: Annotated[list[str] | None, Query()] = None,
        compliant: bool | None = None,
        has_unrunnable_segments: bool | None = None,
        min_segments: Annotated[int | None, Query(ge=0)] = None,
        max_permitted_speed_mm_s: Annotated[float | None, Query(gt=0)] = None,
        min_zoning_penalty_pct: Annotated[float | None, Query(ge=0)] = None,
        sort_by: Annotated[str, Query(pattern="^(cell_id|findings|"
                                      "lowest_permitted_speed|cycle_time|"
                                      "zoning_penalty|segments)$")] = "cell_id",
        sort_dir: Annotated[str, Query(pattern="^(asc|desc)$")] = "asc",
        page: Annotated[int, Query(ge=1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=200)] = 50
) -> CellValidationPage:
    """Per cell: the campaign, the limiting body area, the achievable cycle
    time under the cell's zone budget, and every finding against it."""
    engine = state.engine
    if cell_id:
        _unknown(cell_id, set(engine.cells), "CELL_NOT_FOUND", "cell")
    if process:
        _unknown(process, {row.process for row in engine.cell_rows},
                 "PROCESS_NOT_FOUND", "process")
    if robot_model:
        _unknown(robot_model, set(engine.models), "ROBOT_MODEL_NOT_FOUND",
                 "robot model")
    if detection_resolution:
        _unknown(detection_resolution,
                 {row.detection_resolution for row in engine.resolution_rows},
                 "DETECTION_RESOLUTION_NOT_FOUND", "detection resolution")
    if flag:
        _unknown(flag, set(FLAGS), "FLAG_NOT_FOUND", "flag")
    if worst_severity:
        _unknown(worst_severity, set(SEVERITY_RANK), "SEVERITY_NOT_FOUND",
                 "severity")

    rows = list(engine.cell_views.values())
    if cell_id:
        wanted = set(cell_id)
        rows = [r for r in rows if r.cell_id in wanted]
    if process:
        wanted = set(process)
        rows = [r for r in rows if r.process in wanted]
    if robot_model:
        wanted = set(robot_model)
        rows = [r for r in rows if r.robot_model in wanted]
    if detection_resolution:
        wanted = set(detection_resolution)
        rows = [r for r in rows if r.detection_resolution in wanted]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.by_flag)]
    if worst_severity:
        wanted = set(worst_severity)
        rows = [r for r in rows if r.worst_severity in wanted]
    if compliant is not None:
        rows = [r for r in rows if r.compliant == compliant]
    if has_unrunnable_segments is not None:
        rows = [r for r in rows
                if (r.segments_not_runnable > 0) == has_unrunnable_segments]
    if min_segments is not None:
        rows = [r for r in rows if r.segments >= min_segments]
    if max_permitted_speed_mm_s is not None:
        rows = [r for r in rows
                if r.lowest_permitted_speed_mm_s <= max_permitted_speed_mm_s]
    if min_zoning_penalty_pct is not None:
        rows = [r for r in rows if r.zoning_penalty_pct is not None
                and r.zoning_penalty_pct >= min_zoning_penalty_pct]

    keys = {
        "cell_id": lambda r: r.cell_id,
        "findings": lambda r: (r.segments_with_findings, r.cell_id),
        "lowest_permitted_speed": lambda r: (r.lowest_permitted_speed_mm_s,
                                             r.cell_id),
        "cycle_time": lambda r: (r.zoned_cycle_time_s
                                 if r.zoned_cycle_time_s is not None else -1.0,
                                 r.cell_id),
        "zoning_penalty": lambda r: (r.zoning_penalty_pct
                                     if r.zoning_penalty_pct is not None
                                     else -1.0, r.cell_id),
        "segments": lambda r: (r.segments, r.cell_id),
    }
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    page_rows, meta = paginate(rows, page, page_size)

    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    process_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        for name, count in row.by_flag.items():
            flag_counts[name] += count
        if row.worst_severity:
            severity_counts[row.worst_severity] += 1
        process_counts[row.process] += 1
    penalties = [r.zoning_penalty_pct for r in rows
                 if r.zoning_penalty_pct is not None]
    summary = {
        "cells": len(rows),
        "segments": sum(r.segments for r in rows),
        "compliant_cells": sum(1 for r in rows if r.compliant),
        "cells_with_unrunnable_segments": sum(
            1 for r in rows if r.segments_not_runnable > 0),
        "segments_with_findings": sum(r.segments_with_findings for r in rows),
        "segments_not_runnable": sum(r.segments_not_runnable for r in rows),
        "programmed_cycle_time_s": round(sum(r.programmed_cycle_time_s
                                             for r in rows), 3),
        "zoned_cycle_time_s": round(sum(r.zoned_cycle_time_s or 0.0
                                        for r in rows), 3),
        "unconstrained_cycle_time_s": round(
            sum(r.unconstrained_cycle_time_s or 0.0 for r in rows), 3),
        "mean_zoning_penalty_pct": (round(statistics.fmean(penalties), 3)
                                    if penalties else 0.0),
        "worst_zoning_penalty_pct": round(max(penalties), 3) if penalties
        else 0.0,
        "by_process": dict(sorted(process_counts.items())),
        "by_flag": dict(sorted(flag_counts.items())),
        "by_worst_severity": dict(sorted(severity_counts.items())),
    }
    return CellValidationPage(as_of_utc=engine.as_of,
                              standard=engine.policy.standard,
                              data=page_rows, pagination=meta, summary=summary)


@app.post("/api/v1/cells/speed-zones", response_model=SpeedZoneResponse,
          tags=["cells"])
def cell_speed_zones(req: SpeedZoneRequest,
                     actor: Annotated[str, Depends(require_api_key)]
                     ) -> SpeedZoneResponse:
    """Fit a cell's safety-rated speed zones, exactly, and price the budget."""
    engine = state.engine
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

    cell = engine.cells.get(req.cell_id)
    if cell is None:
        raise api_error(404, "CELL_NOT_FOUND", "Unknown cell.",
                        {"unknown": [req.cell_id],
                         "known": sorted(engine.cells)[:40]})
    if req.collaborative_mode is not None \
            and req.collaborative_mode not in engine.modes:
        raise api_error(404, "MODE_NOT_FOUND", "Unknown collaborative mode.",
                        {"unknown": [req.collaborative_mode],
                         "known": sorted(engine.modes)})

    with engine.lock:
        if req.mode == "COMMIT" and req.plan_id in engine.committed:
            previous = engine.committed[req.plan_id]
            raise api_error(409, "PLAN_ALREADY_COMMITTED",
                            "This speed zone plan has already been committed.",
                            {"plan_id": req.plan_id,
                             "decided_at": previous["decided_at"]})

        scope = []
        for identifier in engine.by_cell.get(req.cell_id, []):
            row = engine.rows[identifier]
            if req.collaborative_mode is not None \
                    and row.collaborative_mode != req.collaborative_mode:
                continue
            if req.assessed_from and row.assessed_on < req.assessed_from:
                continue
            if req.assessed_to and row.assessed_on > req.assessed_to:
                continue
            scope.append(identifier)
        if not scope:
            raise api_error(422, "NO_SEGMENTS_IN_SCOPE",
                            "No motion segment in this cell matches the "
                            "filters given.",
                            {"cell_id": req.cell_id,
                             "collaborative_mode": req.collaborative_mode})
        if len(scope) > settings.max_zone_segments:
            raise api_error(413, "TOO_MANY_SEGMENTS",
                            f"At most {settings.max_zone_segments} segments in "
                            "one plan; narrow the window.",
                            {"in_scope": len(scope)})

        zoneable, dropped = engine.zoneable(scope)
        excluded: list[ExcludedSegment] = []
        for identifier in dropped:
            row = engine.rows[identifier]
            blocking = sorted(set(row.flags) & set(PROHIBITING_FLAGS))
            reason = ("The permitted speed is zero: no speed zone can make this "
                      "segment safe." if row.permitted_speed_mm_s <= 0.0
                      else "This segment must not run in the collaborative "
                           "operation it is assigned to, at any speed.")
            excluded.append(ExcludedSegment(
                operation_id=identifier, segment_index=row.segment_index,
                collaborative_mode=row.collaborative_mode, reason=reason,
                permitted_speed_mm_s=row.permitted_speed_mm_s,
                flags=blocking or row.flags))
        if not zoneable:
            raise api_error(422, "NO_RUNNABLE_SEGMENTS",
                            "Every segment in scope is barred from the "
                            "collaborative operation it is assigned to, so "
                            "there is nothing for a speed zone to govern.",
                            {"cell_id": req.cell_id,
                             "segments_in_scope": len(scope)})

        budget = req.zone_budget or cell.speed_zone_budget
        plan = engine.zone_plan(zoneable, budget)
        ordered = plan["order"]
        speeds = plan["speeds"]
        distances = plan["distances"]
        boundaries = plan["boundaries"]
        zones: list[ZoneRow] = []
        for index, start in enumerate(boundaries):
            end = (boundaries[index + 1] if index + 1 < len(boundaries)
                   else len(ordered))
            members = ordered[start:end]
            configured = speeds[start]
            distance = sum(distances[start:end])
            time_s = distance / configured if configured > 0 else 0.0
            ideal = sum(distances[position] / speeds[position]
                        for position in range(start, end)
                        if speeds[position] > 0)
            limiting = engine.rows[ordered[start]]
            zones.append(ZoneRow(
                zone_index=index + 1,
                configured_speed_mm_s=configured,
                segments=len(members), distance_mm=round(distance, 2),
                time_s=round(time_s, 5),
                slowest_permitted_speed_mm_s=speeds[start],
                fastest_permitted_speed_mm_s=speeds[end - 1],
                limiting_operation_id=limiting.operation_id,
                limiting_body_area=limiting.contact.specific_area,
                binding_limit=limiting.binding_limit,
                loss_vs_unconstrained_s=round(time_s - ideal, 5)))

        zoned = plan["cycle_time_s"]
        unconstrained = plan["unconstrained_s"]
        single = plan["single_zone_s"]
        richer = choose_speed_zones(speeds, distances, budget + 1)[0]
        programmed = sum(engine.rows[name].programmed_segment_time_s
                         for name in zoneable)
        warnings: list[str] = []
        if excluded:
            warnings.append(
                f"{len(excluded)} of {len(scope)} segments were left out of the "
                "plan: a speed zone cannot make a motion permissible that the "
                "collaborative operation forbids outright.")
        if budget >= len(zoneable):
            warnings.append(
                "The budget is at least one zone for every segment, so the plan "
                "is the unconstrained floor and tells you nothing about the "
                "cost of zoning.")
        if programmed < zoned - 1e-9:
            warnings.append(
                "The cell is currently programmed to run faster than this plan "
                "permits, so adopting it will lengthen the cycle -- which is "
                "the point: the present cycle time is being bought with speed "
                "the safety assessment does not allow.")
        if len(zones) < budget:
            warnings.append(
                f"The optimum uses {len(zones)} of the {budget} zones "
                "available; the remaining zones would buy nothing.")

        response = SpeedZoneResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", plan_id=req.plan_id,
            plan_name=req.plan_name, requested_by=req.requested_by,
            decided_at=utcnow(), cell_id=req.cell_id, cell_name=cell.name,
            robot_model=cell.robot_model, zone_budget=budget,
            zones_used=len(zones), segments_in_scope=len(scope),
            segments_zoned=len(zoneable), segments_excluded=len(excluded),
            total_distance_mm=round(sum(distances), 2),
            zoned_cycle_time_s=round(zoned, 5),
            unconstrained_cycle_time_s=round(unconstrained, 5),
            single_zone_cycle_time_s=round(single, 5),
            programmed_cycle_time_s=round(programmed, 5),
            penalty_vs_unconstrained_s=round(zoned - unconstrained, 5),
            penalty_vs_unconstrained_pct=round(
                (zoned - unconstrained) / unconstrained * 100.0, 4)
            if unconstrained > 0 else 0.0,
            saving_vs_single_zone_s=round(single - zoned, 5),
            saving_vs_single_zone_pct=round(
                (single - zoned) / single * 100.0, 4) if single > 0 else 0.0,
            marginal_gain_of_one_more_zone_s=round(zoned - richer, 5),
            zones=zones, excluded=excluded, warnings=warnings)

        if req.mode == "COMMIT":
            engine.committed[req.plan_id] = {
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by, "cell_id": req.cell_id,
                "zones": len(zones),
                "zoned_cycle_time_s": response.zoned_cycle_time_s,
            }

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    return response
