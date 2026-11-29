"""
app.py -- Drone Delivery Flight Planning
========================================

FastAPI + Pydantic v2 flight-planning engine for a small-UAS parcel delivery
network: 500 delivery missions, six launch sites, a mixed multirotor and hybrid
VTOL fleet, a modelled airspace and an hourly weather tape for the planning day.

* **Geometry.** Great-circle distances use the haversine formula on a sphere of
  radius 6 371.0088 km; bearings use the standard initial-bearing formula. For
  polygon work the service projects to a local equirectangular plane about the
  service-area centre, so the no-fly, TFR, controlled-airspace and noise
  polygons can be tested with exact ray-casting and segment-crossing tests.
* **Routing.** A straight line that would enter a no-fly polygon, an active
  temporary flight restriction or a controlled grid the operator is not
  authorised for is replaced by the shortest path in a **visibility graph**
  built from the buffered polygon corners (Dijkstra over the corner set). The
  returned waypoint list is therefore a real detour, not a straight line.
* **Wind triangle.** Every leg solves the wind triangle: the crosswind
  component gives the wind correction angle ``WCA = asin(-crosswind / TAS)``,
  the heading is ``track + WCA`` and the ground speed is
  ``GS = TAS*cos(WCA) + tailwind``. A crosswind at or above true airspeed means
  the track cannot be held and the leg is rejected.
* **Energy.** Energy is power multiplied by time per phase -- climb, cruise out
  (loaded), descent, delivery hover, climb out, cruise home (empty), descent and
  landing hover. Rotor power follows momentum theory, so the hover and climb
  terms scale with ``(mass/empty mass)^1.5`` and with ``sqrt(rho0/rho)``; cruise
  power scales with the airframe's mass exponent (1.5 for multirotors, 1.3 for
  the wing-borne VTOLs). Air density comes from the ISA pressure relation with
  the measured surface temperature, and the resulting **density altitude**
  ``44330.77 * (1 - (rho/rho0)^0.234969)`` is checked against the service
  ceiling. State of charge is reported at every waypoint and is never allowed
  below the reserve: a configurable fraction of the usable energy plus a
  diversion allowance to the nearest alternate landing site.
* **Rules.** Payload against the payload limit and MTOW, steady wind, gusts,
  rain and visibility minima, 400 ft AGL (14 CFR 107.51(b)) and the UAS facility
  map ceiling of each controlled grid, obstacle clearance along the corridor,
  night anti-collision lighting (14 CFR 107.29), local noise curfews, landing
  zone suitability, and airframe maintenance state.
* **Scheduling.** Plans are built in priority order (medical first), assigning
  airframes, launch pads, battery-swap benches and controlled-airspace windows
  so nothing is double-booked, including pad preparation, turnaround and
  battery-swap time.

The airspace model and the rules encoded here are illustrative. The service is a
planning aid, never an authority to fly.

Endpoints
---------
GET  /api/v1/missions/feasibility   Per-mission feasibility verdict and binding constraint.
POST /api/v1/flights/plan           Build (PLAN) or book (COMMIT) flight plans for a mission set.
GET  /health                        Liveness and readiness.
"""

from collections.abc import Sequence

import hashlib
import heapq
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
DEV_API_KEY = "dev-drone-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``DRONE_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="DRONE_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set DRONE_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Drone Delivery Flight Planning"
    dataset_path: Path = BASE_DIR / "drone_missions.json"
    reserve_fraction: float = Field(default=0.20, ge=0.05, le=0.50)
    no_fly_buffer_m: float = Field(default=150.0, ge=0, le=2000)
    tfr_buffer_m: float = Field(default=200.0, ge=0, le=2000)
    controlled_buffer_m: float = Field(default=100.0, ge=0, le=2000)
    min_cruise_altitude_m: float = Field(default=40.0, ge=10, le=120)
    max_altitude_agl_m: float = Field(default=121.9, ge=30, le=150)
    obstacle_clearance_m: float = Field(default=15.0, ge=0, le=100)
    corridor_half_width_m: float = Field(default=120.0, ge=20, le=2000)
    obstacle_lateral_buffer_m: float = Field(default=200.0, ge=30, le=2000)
    delivery_hover_seconds: float = Field(default=60.0, ge=10, le=600)
    depot_hover_seconds: float = Field(default=20.0, ge=5, le=300)
    descent_power_fraction: float = Field(default=0.65, gt=0, le=1)
    min_visibility_m: float = Field(default=4828.0, ge=0, le=20000)
    max_alternate_distance_km: float = Field(default=8.0, gt=0, le=50)
    marginal_energy_margin_pct: float = Field(default=12.0, ge=0, le=60)
    marginal_wind_fraction: float = Field(default=0.85, gt=0, le=1)
    marginal_headwind_fraction: float = Field(default=0.50, gt=0, le=1)
    lz_footprint_factor: float = Field(default=2.5, ge=1, le=6)
    min_lz_diameter_m: float = Field(default=3.0, ge=1, le=30)
    min_lz_obstruction_clearance_m: float = Field(default=2.0, ge=0, le=20)
    max_lz_slope_pct: float = Field(default=10.0, gt=0, le=45)
    max_plan_missions: int = Field(default=200, ge=1, le=500)
    pad_launch_hold_minutes: int = Field(default=3, ge=0, le=30)
    schedule_step_minutes: int = Field(default=2, ge=1, le=15)
    later_slot_search_hours: int = Field(default=6, ge=0, le=24)


settings = Settings()
logger = configure_logging("drone")

EARTH_RADIUS_KM = 6371.0088
RHO_0 = 1.225                 # ISA sea-level density, kg/m^3
LAPSE_K_PER_M = 0.0065        # ISA tropospheric lapse rate
GOOD_LZ_SURFACES = {"ASPHALT", "CONCRETE", "GRASS", "GRAVEL", "DECKING", "PAVER"}

# Checks run in this order; the "stage" a candidate airframe reaches is how far it
# got before something stopped it. The binding constraint reported for a mission is
# the code from the airframe that advanced furthest.
CONSTRAINT_STAGE: dict[str, int] = {
    "DELIVERY_IN_NO_FLY_ZONE": 1,
    "TFR_ACTIVE": 2,
    "CONTROLLED_AIRSPACE_NO_AUTH": 3,
    "NOISE_CURFEW": 4,
    "LANDING_ZONE_UNSUITABLE": 5,
    "VISIBILITY_BELOW_MINIMA": 6,
    "ROUTE_BLOCKED": 7,
    "NO_CANDIDATE_AIRCRAFT": 8,
    "MAINTENANCE_DUE": 10,
    "AIRCRAFT_UNSERVICEABLE": 11,
    "PAYLOAD_OVER_LIMIT": 12,
    "MTOW_EXCEEDED": 13,
    "NIGHT_OPERATION_NOT_EQUIPPED": 14,
    "WIND_LIMIT": 15,
    "GUST_LIMIT": 16,
    "PRECIPITATION_LIMIT": 17,
    "LANDING_ZONE_TOO_SMALL_FOR_AIRFRAME": 18,
    "CROSSWIND_UNFLYABLE": 19,
    "DENSITY_ALTITUDE_ABOVE_CEILING": 20,
    "AIRSPACE_CEILING_BELOW_OBSTACLES": 21,
    "ENERGY_RESERVE": 22,
    "NO_ALTERNATE_IN_RANGE": 23,
    "NO_SLOT_IN_WINDOW": 24,
    "NO_AIRCRAFT_AVAILABLE": 25,
    "MISSION_NOT_PENDING": 26,
    "FEASIBLE": 99,
}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Depot(StrictModel):
    depot_id: str = Field(pattern=r"^DEP-\d{2}$")
    name: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    elevation_m: float = Field(ge=-430, le=5000)
    pad_count: int = Field(ge=1, le=50)
    battery_swap_benches: int = Field(ge=1, le=50)
    pad_prep_minutes: int = Field(ge=0, le=120)
    turnaround_minutes: int = Field(ge=0, le=240)
    battery_swap_minutes: int = Field(ge=0, le=240)
    opens_local_hour: int = Field(ge=0, le=24)
    closes_local_hour: int = Field(ge=0, le=24)


class Aircraft(StrictModel):
    aircraft_id: str = Field(pattern=r"^AC-\d{2}$")
    model_key: str
    model: str
    airframe: Literal["MULTIROTOR", "HYBRID_VTOL"]
    empty_mass_kg: float = Field(gt=0, le=150)
    payload_limit_kg: float = Field(gt=0, le=100)
    mtow_kg: float = Field(gt=0, le=250)
    battery_capacity_wh: float = Field(gt=0, le=100000)
    usable_depth_of_discharge: float = Field(gt=0, le=1)
    cruise_power_w: float = Field(gt=0, le=200000)
    climb_power_w: float = Field(gt=0, le=400000)
    hover_power_w: float = Field(gt=0, le=400000)
    cruise_speed_mps: float = Field(gt=0, le=120)
    climb_rate_mps: float = Field(gt=0, le=40)
    descent_rate_mps: float = Field(gt=0, le=40)
    service_ceiling_density_m: float = Field(gt=0, le=12000)
    max_wind_mps: float = Field(gt=0, le=60)
    max_gust_mps: float = Field(gt=0, le=80)
    max_precipitation_mm_h: float = Field(ge=0, le=100)
    footprint_m: float = Field(gt=0, le=30)
    mass_exponent: float = Field(ge=1, le=2)
    home_depot_id: str
    night_lighting_equipped: bool
    airworthiness_status: Literal["SERVICEABLE", "DUE_FOR_INSPECTION", "GROUNDED"]
    inspection_interval_hours: float = Field(gt=0, le=10000)
    flight_hours_since_inspection: float = Field(ge=0, le=10000)
    flight_hours_to_next_inspection: float
    last_inspection: date


class ControlledGrid(StrictModel):
    grid_id: str
    polygon: list[list[float]] = Field(min_length=3)
    ceiling_m_agl: float = Field(ge=0, le=500)
    authorisation_required: bool
    authorisation_held: bool
    authorisation_source: str
    max_concurrent_operations: int = Field(ge=0, le=100)


class Tfr(StrictModel):
    tfr_id: str
    reason: str
    polygon: list[list[float]] = Field(min_length=3)
    start_hour_utc: int = Field(ge=0, le=24)
    end_hour_utc: int = Field(ge=0, le=24)
    floor_m_agl: float = Field(ge=0, le=20000)
    ceiling_m_agl: float = Field(ge=0, le=20000)


class NoFlyZone(StrictModel):
    zone_id: str
    name: str
    kind: str
    polygon: list[list[float]] = Field(min_length=3)


class NoiseZone(StrictModel):
    zone_id: str
    name: str
    polygon: list[list[float]] = Field(min_length=3)
    quiet_start_local_minute: int = Field(ge=0, lt=1440)
    quiet_end_local_minute: int = Field(ge=0, lt=1440)
    max_overflight_db: int = Field(ge=0, le=140)


class Obstacle(StrictModel):
    obstacle_id: str
    name: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    height_m_agl: float = Field(ge=0, le=1000)


class Alternate(StrictModel):
    site_id: str
    name: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    site_type: str
    clear_diameter_m: float = Field(gt=0, le=500)


class WeatherHour(StrictModel):
    hour_utc: int = Field(ge=0, le=23)
    observed_at: datetime
    wind_speed_mps: float = Field(ge=0, le=90)
    wind_from_deg: float = Field(ge=0, lt=360)
    gust_mps: float = Field(ge=0, le=120)
    temperature_c: float = Field(ge=-70, le=60)
    precipitation_mm_h: float = Field(ge=0, le=200)
    visibility_m: int = Field(ge=0, le=100000)
    cloud_base_m: int = Field(ge=0, le=20000)


class LandingZone(StrictModel):
    zone_type: str
    clear_diameter_m: float = Field(gt=0, le=500)
    surface: str
    obstruction_clearance_m: float = Field(ge=0, le=200)
    slope_pct: float = Field(ge=0, le=90)
    approved: bool


class Mission(StrictModel):
    mission_id: str = Field(pattern=r"^MSN-\d{5}$")
    status: Literal["PENDING", "HELD", "CANCELLED", "COMMITTED"]
    priority: Literal["MEDICAL", "STANDARD", "SCHEDULED"]
    pickup_depot_id: str
    delivery_lat: float = Field(ge=-90, le=90)
    delivery_lon: float = Field(ge=-180, le=180)
    delivery_label: str
    customer_ref: str
    payload_mass_kg: float = Field(gt=0, le=100)
    payload_description: str
    window_start_utc: datetime
    window_end_utc: datetime
    straight_line_km: float = Field(ge=0, le=2000)
    required_aircraft_id: str | None = None
    landing_zone: LandingZone
    synthetic_scenario: str


PRIORITY_RANK = {"MEDICAL": 0, "STANDARD": 1, "SCHEDULED": 2}


# =========================================================================== #
# Geometry                                                                    #
# =========================================================================== #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance on a sphere of radius 6 371.0088 km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial great-circle bearing, degrees true."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


class Projector:
    """Local equirectangular projection about the service-area centre, in metres."""

    def __init__(self, lat0: float, lon0: float) -> None:
        self.lat0, self.lon0 = lat0, lon0
        self.mx = 111320.0 * math.cos(math.radians(lat0))
        self.my = 110574.0

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        return ((lon - self.lon0) * self.mx, (lat - self.lat0) * self.my)

    def ll(self, point: tuple[float, float]) -> tuple[float, float]:
        return (round(self.lat0 + point[1] / self.my, 6), round(self.lon0 + point[0] / self.mx, 6))


def polygon_bbox(poly: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    """Ray casting (crossing number); points exactly on an edge may fall either way."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xint:
                inside = not inside
    return inside


def _orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segments_cross(a: tuple[float, float], b: tuple[float, float],
                   c: tuple[float, float], d: tuple[float, float]) -> bool:
    """Proper (interior) crossing only -- shared endpoints and collinear touching do not count."""
    d1, d2 = _orient(c, d, a), _orient(c, d, b)
    d3, d4 = _orient(a, b, c), _orient(a, b, d)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def segment_blocked(a: tuple[float, float], b: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    """True when the segment enters the polygon's interior."""
    if point_in_polygon(a, poly) or point_in_polygon(b, poly):
        return True
    if point_in_polygon(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), poly):
        return True
    n = len(poly)
    for i in range(n):
        if segments_cross(a, b, poly[i], poly[(i + 1) % n]):
            return True
    return False


def buffer_polygon(poly: list[tuple[float, float]], metres: float) -> list[tuple[float, float]]:
    """Push every vertex away from the centroid by ``metres`` on each axis."""
    if metres <= 0:
        return list(poly)
    cx = sum(p[0] for p in poly) / len(poly)
    cy = sum(p[1] for p in poly) / len(poly)
    return [(p[0] + math.copysign(metres, p[0] - cx), p[1] + math.copysign(metres, p[1] - cy)) for p in poly]


def point_segment_distance(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-9:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / denom))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


class Barrier:
    """A buffered polygon the route must stay out of."""

    __slots__ = ("barrier_id", "kind", "poly", "bbox", "nodes")

    def __init__(self, barrier_id: str, kind: str, poly: list[tuple[float, float]]) -> None:
        self.barrier_id = barrier_id
        self.kind = kind
        self.poly = poly
        self.bbox = polygon_bbox(poly)
        # Graph vertices sit one metre outside the polygon so a corner is never
        # mistaken for an interior point by the ray-casting test.
        self.nodes = buffer_polygon(poly, 1.0)


def _bbox_overlaps(box: tuple[float, float, float, float], x0: float, y0: float, x1: float, y1: float,
                   pad: float) -> bool:
    return not (box[2] < min(x0, x1) - pad or box[0] > max(x0, x1) + pad
                or box[3] < min(y0, y1) - pad or box[1] > max(y0, y1) + pad)


def visibility_route(start: tuple[float, float], goal: tuple[float, float],
                     barriers: list[Barrier]) -> list[tuple[float, float]] | None:
    """Shortest obstacle-free path as a visibility graph over the buffered polygon corners."""
    relevant = [b for b in barriers if _bbox_overlaps(b.bbox, start[0], start[1], goal[0], goal[1], 3000.0)]
    for b in relevant:
        if point_in_polygon(start, b.poly) or point_in_polygon(goal, b.poly):
            return None
    if not any(segment_blocked(start, goal, b.poly) for b in relevant):
        return [start, goal]
    nodes: list[tuple[float, float]] = [start, goal]
    for b in relevant:
        nodes.extend(b.poly)
    count = len(nodes)
    visible: list[list[int]] = [[] for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            if not any(segment_blocked(nodes[i], nodes[j], b.poly) for b in relevant):
                visible[i].append(j)
                visible[j].append(i)
    dist = [math.inf] * count
    prev = [-1] * count
    dist[0] = 0.0
    heap: list[tuple[float, int]] = [(0.0, 0)]
    done = [False] * count
    while heap:
        d, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if u == 1:
            break
        for v in visible[u]:
            step = math.hypot(nodes[v][0] - nodes[u][0], nodes[v][1] - nodes[u][1])
            if d + step < dist[v] - 1e-9:
                dist[v] = d + step
                prev[v] = u
                heapq.heappush(heap, (dist[v], v))
    if not math.isfinite(dist[1]):
        return None
    path: list[tuple[float, float]] = []
    node = 1
    while node != -1:
        path.append(nodes[node])
        node = prev[node]
    path.reverse()
    return path


# =========================================================================== #
# Atmosphere and the wind triangle                                            #
# =========================================================================== #
def air_density(altitude_m_msl: float, surface_temp_c: float, station_elevation_m: float) -> float:
    """ISA pressure relation with the measured surface temperature carried up at the ISA lapse rate."""
    pressure = 101325.0 * (1.0 - 2.25577e-5 * max(0.0, altitude_m_msl)) ** 5.25588
    temp_k = surface_temp_c - LAPSE_K_PER_M * (altitude_m_msl - station_elevation_m) + 273.15
    return pressure / (287.058 * max(180.0, temp_k))


def density_altitude_m(rho: float) -> float:
    """Inverse of the ISA density relation: the altitude at which ISA has this density."""
    return 44330.77 * (1.0 - (max(rho, 0.05) / RHO_0) ** 0.234969)


class LegSolution(BaseModel):
    ground_speed_mps: float
    heading_deg: float
    headwind_mps: float
    crosswind_mps: float
    wind_correction_deg: float


def wind_triangle(tas: float, track_deg: float, wind_from_deg: float, wind_mps: float) -> LegSolution | None:
    """Solve the wind triangle; None when the crosswind cannot be held or ground speed collapses."""
    wind_to = math.radians((wind_from_deg + 180.0) % 360.0)
    track = math.radians(track_deg)
    delta = wind_to - track
    tailwind = wind_mps * math.cos(delta)
    crosswind = wind_mps * math.sin(delta)
    if abs(crosswind) >= tas:
        return None
    wca = math.asin(-crosswind / tas)
    gs = tas * math.cos(wca) + tailwind
    if gs <= 0.5:
        return None
    return LegSolution(ground_speed_mps=round(gs, 3), heading_deg=round((track_deg + math.degrees(wca)) % 360.0, 2),
                       headwind_mps=round(-tailwind, 3), crosswind_mps=round(crosswind, 3),
                       wind_correction_deg=round(math.degrees(wca), 2))


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class WeatherView(BaseModel):
    hour_utc: int
    wind_speed_mps: float
    wind_from_deg: float
    gust_mps: float
    temperature_c: float
    precipitation_mm_h: float
    visibility_m: int
    density_altitude_m: float
    night: bool


class LegView(BaseModel):
    seq: int
    phase: str
    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    distance_km: float
    track_deg: float
    heading_deg: float
    ground_speed_mps: float
    headwind_mps: float
    crosswind_mps: float
    time_minutes: float
    energy_wh: float


class Waypoint(BaseModel):
    seq: int
    kind: str
    lat: float
    lon: float
    altitude_m_agl: float
    leg_distance_km: float
    ground_speed_mps: float | None
    heading_deg: float | None
    leg_energy_wh: float
    cumulative_energy_wh: float
    remaining_usable_wh: float
    state_of_charge_pct: float
    elapsed_minutes: float


class FeasibilityView(BaseModel):
    mission_id: str
    status: str
    priority: str
    pickup_depot_id: str
    delivery_lat: float
    delivery_lon: float
    payload_mass_kg: float
    payload_band: Literal["LIGHT", "MEDIUM", "HEAVY"]
    distance_band: Literal["SHORT", "MEDIUM", "LONG"]
    window_start_utc: datetime
    window_end_utc: datetime
    planned_hour_utc: int
    verdict: Literal["FEASIBLE", "MARGINAL", "BLOCKED"]
    binding_constraint: str
    binding_detail: str
    straight_line_km: float
    corridor_km: float
    detour_km: float
    cruise_altitude_m_agl: float | None
    best_aircraft_id: str | None
    eligible_aircraft: list[str]
    eligible_aircraft_types: list[str]
    energy_required_wh: float | None
    usable_energy_wh: float | None
    reserve_wh: float | None
    diversion_wh: float | None
    energy_margin_wh: float | None
    energy_margin_pct: float | None
    flight_time_minutes: float | None
    legs: list[LegView]
    airspace_clearances: list[str]
    alternate_site_id: str | None
    alternate_distance_km: float | None
    weather: WeatherView
    feasible_with_other_aircraft: bool
    feasible_at_hour_utc: int | None
    assigned_aircraft_id: str | None
    assigned_departure_utc: datetime | None


class FeasibilityPage(BaseModel):
    planning_day: date
    as_of: datetime
    data: list[FeasibilityView]
    pagination: PageMeta
    summary: dict[str, Any]


class PlanRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["PLAN", "COMMIT"] = "PLAN"
    mission_ids: list[str] | None = Field(default=None, max_length=500)
    depot_id: str | None = Field(default=None, max_length=12)
    priority: list[Literal["MEDICAL", "STANDARD", "SCHEDULED"]] | None = None
    reserve_fraction: float | None = Field(default=None, ge=0.05, le=0.50)
    allow_marginal: bool = True
    not_before_utc: datetime | None = None

    @field_validator("not_before_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "not_before_utc")

    @model_validator(mode="after")
    def _scope(self) -> "PlanRequest":
        if not self.mission_ids and not self.depot_id:
            raise ValueError("provide mission_ids or depot_id")
        return self


class PadReservation(BaseModel):
    depot_id: str
    pad_id: str
    purpose: Literal["LAUNCH", "RECOVERY"]
    mission_id: str
    aircraft_id: str
    start_utc: datetime
    end_utc: datetime


class BenchReservation(BaseModel):
    depot_id: str
    bench_id: str
    mission_id: str
    aircraft_id: str
    start_utc: datetime
    end_utc: datetime


class AirspaceWindow(BaseModel):
    grid_id: str
    mission_id: str
    aircraft_id: str
    authorisation_source: str
    ceiling_m_agl: float
    start_utc: datetime
    end_utc: datetime


class FlightPlan(BaseModel):
    mission_id: str
    priority: str
    verdict: Literal["GO", "NO_GO"]
    reason_code: str
    reason: str
    depot_id: str
    aircraft_id: str
    aircraft_model: str
    airframe: str
    launch_pad_id: str
    recovery_pad_id: str
    payload_mass_kg: float
    takeoff_mass_kg: float
    mtow_kg: float
    block_start_utc: datetime
    departure_utc: datetime
    delivery_utc: datetime
    arrival_utc: datetime
    block_end_utc: datetime
    cruise_altitude_m_agl: float
    straight_line_km: float
    corridor_km: float
    detour_km: float
    flight_time_minutes: float
    energy_required_wh: float
    usable_energy_wh: float
    reserve_wh: float
    diversion_wh: float
    energy_margin_wh: float
    min_remaining_usable_wh: float
    min_state_of_charge_pct: float
    alternate_site_id: str
    alternate_distance_km: float
    airspace_clearances: list[str]
    weather: WeatherView
    waypoints: list[Waypoint]
    legs: list[LegView]
    notes: list[str]


class Rejection(BaseModel):
    mission_id: str
    priority: str
    depot_id: str
    reason_code: str
    reason: str
    stage: int


class DutyEntry(BaseModel):
    mission_id: str
    block_start_utc: datetime
    departure_utc: datetime
    arrival_utc: datetime
    block_end_utc: datetime
    flight_minutes: float
    energy_wh: float


class DutyTimeline(BaseModel):
    aircraft_id: str
    model: str
    depot_id: str
    flights: list[DutyEntry]
    total_flight_minutes: float
    total_block_minutes: float
    total_energy_wh: float
    flight_hours_to_next_inspection_before: float
    flight_hours_to_next_inspection_after: float


class PlanResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["PLAN", "COMMIT"]
    committed: bool
    planning_day: date
    reserve_fraction: float
    flights: list[FlightPlan]
    rejected: list[Rejection]
    aircraft_duty: list[DutyTimeline]
    pad_reservations: list[PadReservation]
    bench_reservations: list[BenchReservation]
    airspace_windows: list[AirspaceWindow]
    summary: dict[str, Any]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Assessment:
    """Outcome of evaluating one airframe against one mission in one hourly slot."""

    __slots__ = ("ok", "stage", "code", "detail", "aircraft", "legs", "waypoints", "energy_wh", "usable_wh",
                 "reserve_wh", "diversion_wh", "margin_wh", "margin_pct", "flight_seconds", "outbound_seconds",
                 "cruise_alt", "alternate", "alternate_km", "clearances", "corridor_km", "detour_km",
                 "route_ll", "min_soc_pct", "max_headwind", "notes")

    def __init__(self, ok: bool, stage: int, code: str, detail: str, aircraft: Aircraft) -> None:
        self.ok = ok
        self.stage = stage
        self.code = code
        self.detail = detail
        self.aircraft = aircraft
        self.legs: list[LegView] = []
        self.waypoints: list[Waypoint] = []
        self.energy_wh = 0.0
        self.usable_wh = 0.0
        self.reserve_wh = 0.0
        self.diversion_wh = 0.0
        self.margin_wh = 0.0
        self.margin_pct = 0.0
        self.flight_seconds = 0.0
        self.outbound_seconds = 0.0
        self.cruise_alt = 0.0
        self.alternate: Alternate | None = None
        self.alternate_km = 0.0
        self.clearances: list[str] = []
        self.corridor_km = 0.0
        self.detour_km = 0.0
        self.route_ll: list[tuple[float, float]] = []
        self.min_soc_pct = 100.0
        self.max_headwind = 0.0
        self.notes: list[str] = []


class RouteContext:
    """Everything about a corridor that does not depend on which airframe flies it."""

    __slots__ = ("path", "path_ll", "cruise_alt", "ceiling", "clearances", "grids", "alternate",
                 "alternate_km", "straight_km", "corridor_km")

    def __init__(self, path: list[tuple[float, float]], path_ll: list[tuple[float, float]], cruise_alt: float,
                 ceiling: float, clearances: list[str], grids: list[ControlledGrid],
                 alternate: "Alternate | None", alternate_km: float, straight_km: float, corridor_km: float) -> None:
        self.path = path
        self.path_ll = path_ll
        self.cruise_alt = cruise_alt
        self.ceiling = ceiling
        self.clearances = clearances
        self.grids = grids
        self.alternate = alternate
        self.alternate_km = alternate_km
        self.straight_km = straight_km
        self.corridor_km = corridor_km


class MissionOutcome(BaseModel):
    verdict: Literal["FEASIBLE", "MARGINAL", "BLOCKED"]
    code: str
    detail: str
    stage: int


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        area = raw.get("service_area")
        if not isinstance(area, dict):
            raise ValueError("dataset is missing the 'service_area' object")
        self.area = area
        self.lock = threading.RLock()
        self.projector = Projector(float(area["centre_lat"]), float(area["centre_lon"]))
        self.utc_offset = timedelta(minutes=int(area["utc_offset_minutes"]))
        self.planning_day = date.fromisoformat(str(area["planning_day"]))
        self.day_start = datetime.combine(self.planning_day, datetime.min.time(), tzinfo=timezone.utc)
        self.twilight_begin = datetime.fromisoformat(str(area["civil_twilight_begin_utc"]).replace("Z", "+00:00"))
        self.twilight_end = datetime.fromisoformat(str(area["civil_twilight_end_utc"]).replace("Z", "+00:00"))

        self.depots: dict[str, Depot] = {d.depot_id: d for d in parse_rows(Depot, raw, "depots")}
        self.aircraft: dict[str, Aircraft] = {a.aircraft_id: a for a in parse_rows(Aircraft, raw, "aircraft")}
        self.alternates: list[Alternate] = parse_rows(Alternate, raw, "alternates")
        weather = parse_rows(WeatherHour, raw, "weather_hourly")
        self.weather: dict[int, WeatherHour] = {w.hour_utc: w for w in weather}
        if len(self.weather) != 24:
            raise ValueError("weather_hourly must cover all 24 hours of the planning day")
        airspace = raw.get("airspace")
        if not isinstance(airspace, dict):
            raise ValueError("dataset is missing the 'airspace' object")
        self.grids = [ControlledGrid.model_validate(g) for g in airspace["controlled_grids"]]
        self.tfrs = [Tfr.model_validate(t) for t in airspace["temporary_flight_restrictions"]]
        self.no_fly = [NoFlyZone.model_validate(z) for z in airspace["no_fly_zones"]]
        self.noise = [NoiseZone.model_validate(z) for z in airspace["noise_zones"]]
        self.obstacles = [Obstacle.model_validate(o) for o in airspace["obstacles"]]

        self.missions: dict[str, Mission] = {}
        for m in parse_rows(Mission, raw, "missions"):
            if m.mission_id in self.missions:
                raise ValueError(f"duplicate mission {m.mission_id}")
            if m.pickup_depot_id not in self.depots:
                raise ValueError(f"{m.mission_id}: unknown depot {m.pickup_depot_id}")
            if m.required_aircraft_id and m.required_aircraft_id not in self.aircraft:
                raise ValueError(f"{m.mission_id}: unknown aircraft {m.required_aircraft_id}")
            self.missions[m.mission_id] = m

        # Projected geometry, buffered once at boot.
        proj = self.projector
        self.nofly_poly = {z.zone_id: [proj.xy(p[0], p[1]) for p in z.polygon] for z in self.no_fly}
        self.tfr_poly = {t.tfr_id: [proj.xy(p[0], p[1]) for p in t.polygon] for t in self.tfrs}
        self.grid_poly = {g.grid_id: [proj.xy(p[0], p[1]) for p in g.polygon] for g in self.grids}
        self.noise_poly = {z.zone_id: [proj.xy(p[0], p[1]) for p in z.polygon] for z in self.noise}
        self.nofly_barriers = [Barrier(z.zone_id, "NO_FLY", buffer_polygon(self.nofly_poly[z.zone_id],
                                                                          settings.no_fly_buffer_m))
                               for z in self.no_fly]
        self.tfr_barriers = {t.tfr_id: Barrier(t.tfr_id, "TFR", buffer_polygon(self.tfr_poly[t.tfr_id],
                                                                               settings.tfr_buffer_m))
                             for t in self.tfrs}
        # A grid is impassable when no authorisation is held, or when its ceiling is below the
        # lowest altitude the service will plan at; such grids are routed around laterally.
        self.grid_barriers = {g.grid_id: Barrier(g.grid_id, "CONTROLLED",
                                                 buffer_polygon(self.grid_poly[g.grid_id], settings.controlled_buffer_m))
                              for g in self.grids
                              if not g.authorisation_held or g.ceiling_m_agl < settings.min_cruise_altitude_m}
        self.obstacle_xy = [(proj.xy(o.lat, o.lon), o) for o in self.obstacles]
        # Obstacles that cannot be overflown below the 400 ft ceiling become lateral barriers
        # (14 CFR 107.51(b) allows 400 ft AGL, or 400 ft above a structure within 400 ft of it;
        # this service takes the conservative reading and routes around them).
        self.obstacle_barriers: list[Barrier] = []
        self.low_obstacles: list[tuple[tuple[float, float], Obstacle]] = []
        for pt, obstacle in self.obstacle_xy:
            if obstacle.height_m_agl + settings.obstacle_clearance_m > settings.max_altitude_agl_m:
                radius = settings.obstacle_lateral_buffer_m
                ring = [(pt[0] + radius * math.cos(k * math.pi / 4), pt[1] + radius * math.sin(k * math.pi / 4))
                        for k in range(8)]
                self.obstacle_barriers.append(Barrier(obstacle.obstacle_id, "OBSTACLE", ring))
            else:
                self.low_obstacles.append((pt, obstacle))
        self.depot_xy = {d.depot_id: proj.xy(d.lat, d.lon) for d in self.depots.values()}
        self.mission_xy = {m.mission_id: proj.xy(m.delivery_lat, m.delivery_lon) for m in self.missions.values()}
        self.depot_aircraft: dict[str, list[Aircraft]] = defaultdict(list)
        for ac in self.aircraft.values():
            self.depot_aircraft[ac.home_depot_id].append(ac)
        for group in self.depot_aircraft.values():
            group.sort(key=lambda a: (a.payload_limit_kg, a.aircraft_id))

        # Mutable booked state (COMMIT only).
        self.booked_aircraft: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.booked_pads: dict[tuple[str, str], list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.booked_benches: dict[tuple[str, str], list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.booked_airspace: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.aircraft_hours_used: dict[str, float] = defaultdict(float)
        self.assignments: dict[str, dict[str, Any]] = {}
        self.booking_version = 0
        # cache key: (mission id, the sorted airspace ids the corridor must respect)
        self._routes: dict[tuple[str, Sequence[str]], tuple[RouteContext | None, tuple[str, str] | None]] = {}
        self._alternates: dict[str, tuple[Alternate | None, float]] = {}

    # ---------------------------------------------------------------- helpers
    def is_night(self, moment: datetime) -> bool:
        return moment < self.twilight_begin or moment > self.twilight_end

    def local_minute(self, moment: datetime) -> int:
        local = moment + self.utc_offset
        return local.hour * 60 + local.minute

    def hour_of(self, moment: datetime) -> int:
        return int(((moment - self.day_start).total_seconds() // 3600) % 24)

    def active_tfrs(self, moment: datetime) -> list[Tfr]:
        hour = self.hour_of(moment)
        return [t for t in self.tfrs if t.start_hour_utc <= hour < t.end_hour_utc]

    @staticmethod
    def quiet_now(zone: NoiseZone, minute: int) -> bool:
        start, end = zone.quiet_start_local_minute, zone.quiet_end_local_minute
        return start <= minute < end if start <= end else (minute >= start or minute < end)

    def barriers_at(self, moment: datetime) -> list[Barrier]:
        out = list(self.nofly_barriers)
        out.extend(self.grid_barriers.values())
        out.extend(self.obstacle_barriers)
        out.extend(self.tfr_barriers[t.tfr_id] for t in self.active_tfrs(moment))
        return out

    def grids_crossed(self, path: list[tuple[float, float]]) -> list[ControlledGrid]:
        hit: list[ControlledGrid] = []
        for grid in self.grids:
            poly = self.grid_poly[grid.grid_id]
            for i in range(len(path) - 1):
                if segment_blocked(path[i], path[i + 1], poly):
                    hit.append(grid)
                    break
        return hit

    def corridor_obstacle_height(self, path: list[tuple[float, float]]) -> float:
        tallest = 0.0
        for pt, obstacle in self.low_obstacles:
            for i in range(len(path) - 1):
                if point_segment_distance(pt, path[i], path[i + 1]) <= settings.corridor_half_width_m:
                    tallest = max(tallest, obstacle.height_m_agl)
                    break
        return tallest

    def nearest_alternate(self, lat: float, lon: float) -> tuple[Alternate | None, float]:
        cache_key = f"{lat:.6f},{lon:.6f}"
        hit = self._alternates.get(cache_key)
        if hit is not None:
            return hit
        best: Alternate | None = None
        best_km = math.inf
        for site in self.alternates:
            km = haversine_km(lat, lon, site.lat, site.lon)
            if km < best_km:
                best, best_km = site, km
        for depot in self.depots.values():
            km = haversine_km(lat, lon, depot.lat, depot.lon)
            if km < best_km:
                best = Alternate(site_id=depot.depot_id, name=depot.name, lat=depot.lat, lon=depot.lon,
                                 site_type="DEPOT_PAD", clear_diameter_m=20.0)
                best_km = km
        result = (best, best_km if best else math.inf)
        self._alternates[cache_key] = result
        return result

    # ------------------------------------------------------------- evaluation
    def mission_block(self, mission: Mission, slot_start: datetime) -> tuple[str, str] | None:
        """Aircraft-independent checks, in the order of CONSTRAINT_STAGE."""
        point = self.mission_xy[mission.mission_id]
        for zone, barrier in zip(self.no_fly, self.nofly_barriers):
            if point_in_polygon(point, barrier.poly):
                return "DELIVERY_IN_NO_FLY_ZONE", f"Delivery point lies inside no-fly zone {zone.zone_id} ({zone.kind})."
        for tfr in self.active_tfrs(slot_start):
            if point_in_polygon(point, self.tfr_barriers[tfr.tfr_id].poly):
                return "TFR_ACTIVE", (f"Delivery point lies inside active {tfr.tfr_id} "
                                      f"({tfr.start_hour_utc:02d}:00Z-{tfr.end_hour_utc:02d}:00Z): {tfr.reason}.")
        for grid in self.grids:
            barrier = self.grid_barriers.get(grid.grid_id)
            if barrier is None or not point_in_polygon(point, barrier.poly):
                continue
            if not grid.authorisation_held:
                return "CONTROLLED_AIRSPACE_NO_AUTH", (
                    f"Delivery point lies in controlled grid {grid.grid_id} with no authorisation "
                    f"({grid.authorisation_source}, ceiling {grid.ceiling_m_agl:.0f} m AGL).")
            return "AIRSPACE_CEILING_BELOW_OBSTACLES", (
                f"Delivery point lies in controlled grid {grid.grid_id} whose {grid.ceiling_m_agl:.0f} m AGL "
                f"ceiling is below the {settings.min_cruise_altitude_m:.0f} m minimum cruise altitude.")
        minute = self.local_minute(slot_start)
        for zone in self.noise:
            if point_in_polygon(point, self.noise_poly[zone.zone_id]) and self.quiet_now(zone, minute):
                return "NOISE_CURFEW", (f"Delivery point is inside {zone.zone_id} during its quiet window "
                                        f"{zone.quiet_start_local_minute // 60:02d}:00-"
                                        f"{zone.quiet_end_local_minute // 60:02d}:00 local.")
        lz = mission.landing_zone
        if not lz.approved:
            return "LANDING_ZONE_UNSUITABLE", "Landing zone is not an approved delivery site."
        if lz.surface.upper() not in GOOD_LZ_SURFACES:
            return "LANDING_ZONE_UNSUITABLE", f"Landing-zone surface {lz.surface} cannot take a delivery touchdown."
        if lz.clear_diameter_m < settings.min_lz_diameter_m:
            return "LANDING_ZONE_UNSUITABLE", (f"Clear diameter {lz.clear_diameter_m:.1f} m is below the "
                                               f"{settings.min_lz_diameter_m:.1f} m minimum.")
        if lz.obstruction_clearance_m < settings.min_lz_obstruction_clearance_m:
            return "LANDING_ZONE_UNSUITABLE", (f"Obstruction clearance {lz.obstruction_clearance_m:.1f} m is below "
                                               f"the {settings.min_lz_obstruction_clearance_m:.1f} m minimum.")
        if lz.slope_pct > settings.max_lz_slope_pct:
            return "LANDING_ZONE_UNSUITABLE", f"Slope {lz.slope_pct:.1f} % exceeds {settings.max_lz_slope_pct:.1f} %."
        wx = self.weather[self.hour_of(slot_start)]
        if wx.visibility_m < settings.min_visibility_m:
            return "VISIBILITY_BELOW_MINIMA", (f"Visibility {wx.visibility_m} m is below the "
                                               f"{settings.min_visibility_m:.0f} m minimum (14 CFR 107.51(c)).")
        return None

    def route_for(self, mission: Mission, slot_start: datetime) -> tuple[list[tuple[float, float]] | None, str]:
        start = self.depot_xy[mission.pickup_depot_id]
        goal = self.mission_xy[mission.mission_id]
        barriers = self.barriers_at(slot_start)
        path = visibility_route(start, goal, barriers)
        if path is not None:
            return path, ""
        for barrier in barriers:
            if point_in_polygon(goal, barrier.poly):
                return None, (f"Delivery point sits inside the {barrier.kind.lower().replace('_', ' ')} buffer of "
                              f"{barrier.barrier_id}.")
            if point_in_polygon(start, barrier.poly):
                return None, (f"Launch pad at {mission.pickup_depot_id} sits inside the buffer of "
                              f"{barrier.barrier_id}.")
        return None, "No obstacle-free corridor exists to the delivery point at this time."

    def route_context(self, mission: Mission, slot_start: datetime) -> tuple[RouteContext | None, tuple[str, str] | None]:
        """Route, cruise altitude, airspace clearances and nearest alternate -- cached per TFR state."""
        key = (mission.mission_id, tuple(sorted(t.tfr_id for t in self.active_tfrs(slot_start))))
        hit = self._routes.get(key)
        if hit is not None:
            return hit
        path, why = self.route_for(mission, slot_start)
        if path is None:
            miss: tuple[RouteContext | None, tuple[str, str] | None] = (None, ("ROUTE_BLOCKED", why))
            self._routes[key] = miss
            return miss
        tallest = self.corridor_obstacle_height(path)
        cruise_alt = max(settings.min_cruise_altitude_m, tallest + settings.obstacle_clearance_m)
        ceiling = settings.max_altitude_agl_m
        clearances: list[str] = []
        grids = self.grids_crossed(path)
        for grid in grids:
            ceiling = min(ceiling, grid.ceiling_m_agl)
            clearances.append(f"{grid.authorisation_source} {grid.grid_id} ceiling {grid.ceiling_m_agl:.0f} m AGL")
        path_ll = [self.projector.ll(p) for p in path]
        corridor_km = sum(haversine_km(path_ll[i][0], path_ll[i][1], path_ll[i + 1][0], path_ll[i + 1][1])
                          for i in range(len(path_ll) - 1))
        depot = self.depots[mission.pickup_depot_id]
        straight_km = haversine_km(depot.lat, depot.lon, mission.delivery_lat, mission.delivery_lon)
        alternate, alt_km = self.nearest_alternate(mission.delivery_lat, mission.delivery_lon)
        ctx = RouteContext(path, path_ll, cruise_alt, ceiling, clearances, grids, alternate, alt_km,
                           straight_km, corridor_km)
        out: tuple[RouteContext | None, tuple[str, str] | None] = (ctx, None)
        self._routes[key] = out
        return out

    def assess(self, mission: Mission, aircraft: Aircraft, slot_start: datetime,
               ctx: RouteContext, reserve_fraction: float) -> Assessment:
        depot = self.depots[mission.pickup_depot_id]
        wx = self.weather[self.hour_of(slot_start)]

        if aircraft.airworthiness_status == "GROUNDED":
            return Assessment(False, CONSTRAINT_STAGE["AIRCRAFT_UNSERVICEABLE"], "AIRCRAFT_UNSERVICEABLE",
                              f"{aircraft.aircraft_id} is grounded.", aircraft)
        if aircraft.flight_hours_to_next_inspection - self.aircraft_hours_used[aircraft.aircraft_id] <= 0:
            return Assessment(False, CONSTRAINT_STAGE["MAINTENANCE_DUE"], "MAINTENANCE_DUE",
                              f"{aircraft.aircraft_id} is due for inspection "
                              f"({aircraft.flight_hours_to_next_inspection:.1f} flight hours remaining).", aircraft)
        if mission.payload_mass_kg > aircraft.payload_limit_kg:
            return Assessment(False, CONSTRAINT_STAGE["PAYLOAD_OVER_LIMIT"], "PAYLOAD_OVER_LIMIT",
                              f"Payload {mission.payload_mass_kg:.2f} kg exceeds the {aircraft.payload_limit_kg:.2f} kg "
                              f"limit of {aircraft.model}.", aircraft)
        takeoff_mass = aircraft.empty_mass_kg + mission.payload_mass_kg
        if takeoff_mass > aircraft.mtow_kg:
            return Assessment(False, CONSTRAINT_STAGE["MTOW_EXCEEDED"], "MTOW_EXCEEDED",
                              f"Take-off mass {takeoff_mass:.2f} kg exceeds MTOW {aircraft.mtow_kg:.2f} kg.", aircraft)
        if self.is_night(slot_start) and not aircraft.night_lighting_equipped:
            return Assessment(False, CONSTRAINT_STAGE["NIGHT_OPERATION_NOT_EQUIPPED"], "NIGHT_OPERATION_NOT_EQUIPPED",
                              f"{aircraft.aircraft_id} has no anti-collision lighting for night operations "
                              f"(14 CFR 107.29).", aircraft)
        if wx.wind_speed_mps > aircraft.max_wind_mps:
            return Assessment(False, CONSTRAINT_STAGE["WIND_LIMIT"], "WIND_LIMIT",
                              f"Steady wind {wx.wind_speed_mps:.1f} m/s exceeds the {aircraft.max_wind_mps:.1f} m/s "
                              f"limit of {aircraft.model}.", aircraft)
        if wx.gust_mps > aircraft.max_gust_mps:
            return Assessment(False, CONSTRAINT_STAGE["GUST_LIMIT"], "GUST_LIMIT",
                              f"Gusts {wx.gust_mps:.1f} m/s exceed the {aircraft.max_gust_mps:.1f} m/s limit of "
                              f"{aircraft.model}.", aircraft)
        if wx.precipitation_mm_h > aircraft.max_precipitation_mm_h:
            return Assessment(False, CONSTRAINT_STAGE["PRECIPITATION_LIMIT"], "PRECIPITATION_LIMIT",
                              f"Rain {wx.precipitation_mm_h:.1f} mm/h exceeds the "
                              f"{aircraft.max_precipitation_mm_h:.1f} mm/h limit of {aircraft.model}.", aircraft)
        required_lz = max(settings.min_lz_diameter_m, aircraft.footprint_m * settings.lz_footprint_factor)
        if mission.landing_zone.clear_diameter_m < required_lz:
            return Assessment(False, CONSTRAINT_STAGE["LANDING_ZONE_TOO_SMALL_FOR_AIRFRAME"],
                              "LANDING_ZONE_TOO_SMALL_FOR_AIRFRAME",
                              f"Landing zone {mission.landing_zone.clear_diameter_m:.1f} m is smaller than the "
                              f"{required_lz:.1f} m needed by {aircraft.model}.", aircraft)

        # --- altitude: obstacle clearance, the 400 ft rule and every grid ceiling on the corridor
        cruise_alt = ctx.cruise_alt
        ceiling = ctx.ceiling
        clearances = ctx.clearances
        if cruise_alt > ceiling:
            return Assessment(False, CONSTRAINT_STAGE["AIRSPACE_CEILING_BELOW_OBSTACLES"],
                              "AIRSPACE_CEILING_BELOW_OBSTACLES",
                              f"Corridor needs {cruise_alt:.0f} m AGL to clear obstacles but the ceiling is "
                              f"{ceiling:.0f} m AGL.", aircraft)

        rho = air_density(depot.elevation_m + cruise_alt, wx.temperature_c, depot.elevation_m)
        d_alt = density_altitude_m(rho)
        if d_alt > aircraft.service_ceiling_density_m:
            return Assessment(False, CONSTRAINT_STAGE["DENSITY_ALTITUDE_ABOVE_CEILING"],
                              "DENSITY_ALTITUDE_ABOVE_CEILING",
                              f"Density altitude {d_alt:.0f} m is above the {aircraft.service_ceiling_density_m:.0f} m "
                              f"service ceiling of {aircraft.model}.", aircraft)

        alternate, alt_km = ctx.alternate, ctx.alternate_km
        if alternate is None:
            return Assessment(False, CONSTRAINT_STAGE["NO_ALTERNATE_IN_RANGE"], "NO_ALTERNATE_IN_RANGE",
                              "No diversion site is published for this service area.", aircraft)

        k_rho_hover = math.sqrt(RHO_0 / rho)
        k_rho_cruise = (RHO_0 / rho) ** (0.5 if aircraft.airframe == "MULTIROTOR" else 0.25)
        loaded_ratio = takeoff_mass / aircraft.empty_mass_kg
        k_hover_loaded = loaded_ratio ** 1.5
        k_cruise_loaded = loaded_ratio ** aircraft.mass_exponent
        usable_wh = aircraft.battery_capacity_wh * aircraft.usable_depth_of_discharge

        climb_s = cruise_alt / aircraft.climb_rate_mps
        descent_s = cruise_alt / aircraft.descent_rate_mps
        e_climb_loaded = aircraft.climb_power_w * k_hover_loaded * k_rho_hover * climb_s / 3600.0
        e_climb_empty = aircraft.climb_power_w * k_rho_hover * climb_s / 3600.0
        e_desc_loaded = aircraft.hover_power_w * settings.descent_power_fraction * k_hover_loaded * k_rho_hover * descent_s / 3600.0
        e_desc_empty = aircraft.hover_power_w * settings.descent_power_fraction * k_rho_hover * descent_s / 3600.0
        e_hover_delivery = aircraft.hover_power_w * k_hover_loaded * k_rho_hover * settings.delivery_hover_seconds / 3600.0
        e_hover_depot = aircraft.hover_power_w * k_rho_hover * settings.depot_hover_seconds / 3600.0

        path_ll = ctx.path_ll
        outbound_ll = path_ll
        return_ll = list(reversed(path_ll))

        legs: list[LegView] = []
        waypoints: list[Waypoint] = []
        cumulative = 0.0
        elapsed = 0.0
        max_headwind = 0.0
        seq = 0

        def push(kind: str, lat: float, lon: float, alt: float, leg_km: float, energy: float,
                 gs: float | None, hdg: float | None, seconds: float) -> None:
            nonlocal cumulative, elapsed, seq
            cumulative += energy
            elapsed += seconds
            waypoints.append(Waypoint(seq=seq, kind=kind, lat=lat, lon=lon, altitude_m_agl=round(alt, 1),
                                      leg_distance_km=round(leg_km, 4), ground_speed_mps=gs, heading_deg=hdg,
                                      leg_energy_wh=round(energy, 2), cumulative_energy_wh=round(cumulative, 2),
                                      remaining_usable_wh=round(usable_wh - cumulative, 2),
                                      state_of_charge_pct=round(100.0 * (aircraft.battery_capacity_wh - cumulative)
                                                                / aircraft.battery_capacity_wh, 2),
                                      elapsed_minutes=round(elapsed / 60.0, 2)))
            seq += 1

        push("DEPOT_LAUNCH", depot.lat, depot.lon, 0.0, 0.0, 0.0, None, None, 0.0)
        push("CLIMB_OUT", depot.lat, depot.lon, cruise_alt, 0.0, e_climb_loaded, None, None, climb_s)

        def fly(points: list[tuple[float, float]], loaded: bool, phase: str) -> bool:
            nonlocal max_headwind
            k_mass = k_cruise_loaded if loaded else 1.0
            for i in range(len(points) - 1):
                a, b = points[i], points[i + 1]
                km = haversine_km(a[0], a[1], b[0], b[1])
                if km <= 1e-6:
                    continue
                track = bearing_deg(a[0], a[1], b[0], b[1])
                sol = wind_triangle(aircraft.cruise_speed_mps, track, wx.wind_from_deg, wx.wind_speed_mps)
                if sol is None:
                    return False
                max_headwind = max(max_headwind, sol.headwind_mps)
                seconds = km * 1000.0 / sol.ground_speed_mps
                energy = aircraft.cruise_power_w * k_mass * k_rho_cruise * seconds / 3600.0
                legs.append(LegView(seq=len(legs), phase=phase, from_lat=a[0], from_lon=a[1], to_lat=b[0], to_lon=b[1],
                                    distance_km=round(km, 4), track_deg=round(track, 2), heading_deg=sol.heading_deg,
                                    ground_speed_mps=sol.ground_speed_mps, headwind_mps=sol.headwind_mps,
                                    crosswind_mps=sol.crosswind_mps, time_minutes=round(seconds / 60.0, 2),
                                    energy_wh=round(energy, 2)))
                push("CRUISE" if i < len(points) - 2 else ("OVER_DELIVERY" if loaded else "OVER_DEPOT"),
                     b[0], b[1], cruise_alt, km, energy, sol.ground_speed_mps, sol.heading_deg, seconds)
            return True

        if not fly(outbound_ll, True, "OUTBOUND"):
            return Assessment(False, CONSTRAINT_STAGE["CROSSWIND_UNFLYABLE"], "CROSSWIND_UNFLYABLE",
                              f"Crosswind {wx.wind_speed_mps:.1f} m/s cannot be held at "
                              f"{aircraft.cruise_speed_mps:.1f} m/s true airspeed.", aircraft)
        outbound_seconds = elapsed
        push("DELIVERY", mission.delivery_lat, mission.delivery_lon, 0.0, 0.0, e_desc_loaded + e_hover_delivery,
             None, None, descent_s + settings.delivery_hover_seconds)
        push("CLIMB_RETURN", mission.delivery_lat, mission.delivery_lon, cruise_alt, 0.0, e_climb_empty,
             None, None, climb_s)
        if not fly(return_ll, False, "RETURN"):
            return Assessment(False, CONSTRAINT_STAGE["CROSSWIND_UNFLYABLE"], "CROSSWIND_UNFLYABLE",
                              f"Crosswind {wx.wind_speed_mps:.1f} m/s cannot be held on the return leg.", aircraft)
        push("DEPOT_LAND", depot.lat, depot.lon, 0.0, 0.0, e_desc_empty + e_hover_depot, None, None,
             descent_s + settings.depot_hover_seconds)

        # Diversion allowance: climb, cruise to the nearest alternate against the worst-case
        # headwind, descend and land -- flown empty, after the payload has been released.
        div_gs = max(0.35 * aircraft.cruise_speed_mps, aircraft.cruise_speed_mps - wx.wind_speed_mps)
        div_seconds = alt_km * 1000.0 / div_gs
        diversion_wh = (e_climb_empty + e_desc_empty + e_hover_depot
                        + aircraft.cruise_power_w * k_rho_cruise * div_seconds / 3600.0)
        reserve_wh = reserve_fraction * usable_wh + diversion_wh
        energy_wh = cumulative
        margin_wh = usable_wh - reserve_wh - energy_wh

        corridor_km = ctx.corridor_km
        straight_km = ctx.straight_km
        if margin_wh < 0:
            out = Assessment(False, CONSTRAINT_STAGE["ENERGY_RESERVE"], "ENERGY_RESERVE",
                             f"Needs {energy_wh:.0f} Wh plus a {reserve_wh:.0f} Wh reserve but only {usable_wh:.0f} Wh "
                             f"is usable on {aircraft.model} ({margin_wh:.0f} Wh short).", aircraft)
        elif alt_km > settings.max_alternate_distance_km:
            out = Assessment(False, CONSTRAINT_STAGE["NO_ALTERNATE_IN_RANGE"], "NO_ALTERNATE_IN_RANGE",
                             f"Nearest diversion site {alternate.site_id} is {alt_km:.2f} km from the delivery point, "
                             f"beyond the {settings.max_alternate_distance_km:.1f} km allowance.", aircraft)
        else:
            out = Assessment(True, CONSTRAINT_STAGE["FEASIBLE"], "FEASIBLE", "Within every modelled limit.", aircraft)
        out.legs = legs
        out.waypoints = waypoints
        out.energy_wh = round(energy_wh, 2)
        out.usable_wh = round(usable_wh, 2)
        out.reserve_wh = round(reserve_wh, 2)
        out.diversion_wh = round(diversion_wh, 2)
        out.margin_wh = round(margin_wh, 2)
        out.margin_pct = round(100.0 * margin_wh / usable_wh, 2)
        out.flight_seconds = elapsed
        out.outbound_seconds = outbound_seconds
        out.cruise_alt = round(cruise_alt, 1)
        out.alternate = alternate
        out.alternate_km = round(alt_km, 3)
        out.clearances = clearances
        out.corridor_km = round(corridor_km, 3)
        out.detour_km = round(max(0.0, corridor_km - straight_km), 3)
        out.route_ll = path_ll
        out.min_soc_pct = waypoints[-1].state_of_charge_pct
        out.max_headwind = round(max_headwind, 2)
        return out

    def candidates(self, mission: Mission) -> list[Aircraft]:
        if mission.required_aircraft_id:
            return [self.aircraft[mission.required_aircraft_id]]
        return list(self.depot_aircraft.get(mission.pickup_depot_id, []))

    def evaluate(self, mission: Mission, slot_start: datetime, reserve_fraction: float,
                 fleet: list[Aircraft] | None = None) -> tuple[list[Assessment], tuple[str, str] | None]:
        block = self.mission_block(mission, slot_start)
        if block is not None:
            return [], block
        ctx, route_block = self.route_context(mission, slot_start)
        if ctx is None or route_block is not None:
            return [], route_block or ("ROUTE_BLOCKED", "No corridor available.")
        pool = fleet if fleet is not None else self.candidates(mission)
        if not pool:
            return [], ("NO_CANDIDATE_AIRCRAFT", f"No airframe is based at {mission.pickup_depot_id}.")
        return [self.assess(mission, ac, slot_start, ctx, reserve_fraction) for ac in pool], None

    def verdict_for(self, results: list[Assessment], block: tuple[str, str] | None,
                    slot_start: datetime) -> MissionOutcome:
        if block is not None:
            return MissionOutcome(verdict="BLOCKED", code=block[0], detail=block[1],
                                  stage=CONSTRAINT_STAGE.get(block[0], 0))
        passing = [r for r in results if r.ok]
        if not passing:
            worst = max(results, key=lambda r: (r.stage, r.aircraft.aircraft_id))
            return MissionOutcome(verdict="BLOCKED", code=worst.code, detail=worst.detail, stage=worst.stage)
        best = max(passing, key=lambda r: r.margin_wh)
        ac = best.aircraft
        wx = self.weather[self.hour_of(slot_start)]
        marginal: list[tuple[str, str]] = []
        if best.margin_pct < settings.marginal_energy_margin_pct:
            marginal.append(("ENERGY_RESERVE", f"Only {best.margin_pct:.1f} % of usable energy remains above the "
                                               f"reserve on {ac.model}."))
        if best.max_headwind >= settings.marginal_headwind_fraction * ac.cruise_speed_mps:
            marginal.append(("HEADWIND_MARGIN", f"Headwind {best.max_headwind:.1f} m/s is "
                                                f"{100 * best.max_headwind / ac.cruise_speed_mps:.0f} % of the "
                                                f"{ac.cruise_speed_mps:.0f} m/s cruise airspeed."))
        if wx.gust_mps >= settings.marginal_wind_fraction * ac.max_gust_mps:
            marginal.append(("GUST_MARGIN", f"Gusts {wx.gust_mps:.1f} m/s are within "
                                            f"{100 * (1 - settings.marginal_wind_fraction):.0f} % of the "
                                            f"{ac.max_gust_mps:.1f} m/s limit of {ac.model}."))
        if wx.wind_speed_mps >= settings.marginal_wind_fraction * ac.max_wind_mps:
            marginal.append(("WIND_MARGIN", f"Steady wind {wx.wind_speed_mps:.1f} m/s is within "
                                            f"{100 * (1 - settings.marginal_wind_fraction):.0f} % of the "
                                            f"{ac.max_wind_mps:.1f} m/s limit of {ac.model}."))
        if marginal:
            code, detail = marginal[0]
            return MissionOutcome(verdict="MARGINAL", code=code, detail=detail, stage=CONSTRAINT_STAGE["FEASIBLE"])
        return MissionOutcome(verdict="FEASIBLE", code="FEASIBLE", detail="Within every modelled limit.",
                              stage=CONSTRAINT_STAGE["FEASIBLE"])


def slot_hours(engine: Engine, mission: Mission) -> list[datetime]:
    """Hourly slots whose hour overlaps the service window, clipped to the planning day."""
    start = max(mission.window_start_utc, engine.day_start)
    end = min(mission.window_end_utc, engine.day_start + timedelta(hours=24))
    if end <= start:
        end = start + timedelta(minutes=1)
    first = int((start - engine.day_start).total_seconds() // 3600)
    last = int(math.ceil((end - engine.day_start).total_seconds() / 3600)) - 1
    return [engine.day_start + timedelta(hours=h) for h in range(max(0, first), min(23, last) + 1)]


def weather_view(engine: Engine, slot: datetime, depot: Depot, cruise_alt: float) -> WeatherView:
    wx = engine.weather[engine.hour_of(slot)]
    rho = air_density(depot.elevation_m + cruise_alt, wx.temperature_c, depot.elevation_m)
    return WeatherView(hour_utc=wx.hour_utc, wind_speed_mps=wx.wind_speed_mps, wind_from_deg=wx.wind_from_deg,
                       gust_mps=wx.gust_mps, temperature_c=wx.temperature_c,
                       precipitation_mm_h=wx.precipitation_mm_h, visibility_m=wx.visibility_m,
                       density_altitude_m=round(density_altitude_m(rho), 1), night=engine.is_night(slot))


def payload_band(kg: float) -> str:
    return "LIGHT" if kg < 1.5 else ("MEDIUM" if kg < 3.5 else "HEAVY")


def distance_band(km: float) -> str:
    return "SHORT" if km < 5.0 else ("MEDIUM" if km < 12.0 else "LONG")


def build_feasibility(engine: Engine, mission: Mission, reserve_fraction: float) -> FeasibilityView:
    slots = slot_hours(engine, mission)
    slot = slots[0]
    depot = engine.depots[mission.pickup_depot_id]
    results, block = engine.evaluate(mission, slot, reserve_fraction)
    outcome = engine.verdict_for(results, block, slot)
    passing = [r for r in results if r.ok]
    best = max(passing, key=lambda r: r.margin_wh) if passing else None
    straight = haversine_km(depot.lat, depot.lon, mission.delivery_lat, mission.delivery_lon)

    other_aircraft = False
    later_hour: int | None = None
    if outcome.verdict != "FEASIBLE":
        if not passing:
            fleet = [a for a in engine.aircraft.values() if a.aircraft_id not in
                     {c.aircraft_id for c in engine.candidates(mission)}]
            alt_results, alt_block = engine.evaluate(mission, slot, reserve_fraction, fleet=fleet)
            other_aircraft = any(r.ok for r in alt_results) and alt_block is None
        horizon = [s for s in slots[1:]]
        extra = slots[-1]
        for step in range(1, settings.later_slot_search_hours + 1):
            nxt = extra + timedelta(hours=step)
            if nxt >= engine.day_start + timedelta(hours=24):
                break
            horizon.append(nxt)
        for cand in horizon:
            cand_results, cand_block = engine.evaluate(mission, cand, reserve_fraction)
            cand_outcome = engine.verdict_for(cand_results, cand_block, cand)
            if cand_outcome.verdict == "FEASIBLE":
                later_hour = engine.hour_of(cand)
                break

    assignment = engine.assignments.get(mission.mission_id)
    return FeasibilityView(
        mission_id=mission.mission_id, status=mission.status, priority=mission.priority,
        pickup_depot_id=mission.pickup_depot_id, delivery_lat=mission.delivery_lat, delivery_lon=mission.delivery_lon,
        payload_mass_kg=mission.payload_mass_kg, payload_band=payload_band(mission.payload_mass_kg),  # type: ignore[arg-type]
        distance_band=distance_band(straight),  # type: ignore[arg-type]
        window_start_utc=mission.window_start_utc, window_end_utc=mission.window_end_utc,
        planned_hour_utc=engine.hour_of(slot), verdict=outcome.verdict, binding_constraint=outcome.code,
        binding_detail=outcome.detail, straight_line_km=round(straight, 3),
        corridor_km=best.corridor_km if best else (results[0].corridor_km if results and results[0].legs else 0.0),
        detour_km=best.detour_km if best else (results[0].detour_km if results and results[0].legs else 0.0),
        cruise_altitude_m_agl=best.cruise_alt if best else None,
        best_aircraft_id=best.aircraft.aircraft_id if best else None,
        eligible_aircraft=[r.aircraft.aircraft_id for r in passing],
        eligible_aircraft_types=sorted({r.aircraft.model for r in passing}),
        energy_required_wh=best.energy_wh if best else None, usable_energy_wh=best.usable_wh if best else None,
        reserve_wh=best.reserve_wh if best else None, diversion_wh=best.diversion_wh if best else None,
        energy_margin_wh=best.margin_wh if best else None, energy_margin_pct=best.margin_pct if best else None,
        flight_time_minutes=round(best.flight_seconds / 60.0, 2) if best else None,
        legs=best.legs if best else [], airspace_clearances=best.clearances if best else [],
        alternate_site_id=best.alternate.site_id if best and best.alternate else None,
        alternate_distance_km=best.alternate_km if best else None,
        weather=weather_view(engine, slot, depot, best.cruise_alt if best else settings.min_cruise_altitude_m),
        feasible_with_other_aircraft=other_aircraft, feasible_at_hour_utc=later_hour,
        assigned_aircraft_id=assignment["aircraft_id"] if assignment else None,
        assigned_departure_utc=assignment["departure_utc"] if assignment else None)


# =========================================================================== #
# Scheduling                                                                  #
# =========================================================================== #
class Ledger:
    """Resource reservations, seeded from committed state and extended by a plan."""

    def __init__(self, engine: Engine) -> None:
        self.aircraft: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.pads: dict[tuple[str, str], list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.benches: dict[tuple[str, str], list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.airspace: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
        self.hours: dict[str, float] = defaultdict(float)
        for key, value in engine.booked_aircraft.items():
            self.aircraft[key] = list(value)
        for pad_key, value in engine.booked_pads.items():
            self.pads[pad_key] = list(value)
        for bench_key, value in engine.booked_benches.items():
            self.benches[bench_key] = list(value)
        for grid_key, value in engine.booked_airspace.items():
            self.airspace[grid_key] = list(value)
        for ac_id, used in engine.aircraft_hours_used.items():
            self.hours[ac_id] = used

    @staticmethod
    def _free(rows: list[tuple[datetime, datetime, str]], start: datetime, end: datetime) -> bool:
        return all(end <= s or start >= e for s, e, _ in rows)

    def free_pad(self, depot: Depot, start: datetime, end: datetime) -> str | None:
        for index in range(depot.pad_count):
            pad_id = f"{depot.depot_id}-PAD-{index + 1:02d}"
            if self._free(self.pads[(depot.depot_id, pad_id)], start, end):
                return pad_id
        return None

    def free_bench(self, depot: Depot, start: datetime, end: datetime) -> str | None:
        for index in range(depot.battery_swap_benches):
            bench_id = f"{depot.depot_id}-BENCH-{index + 1:02d}"
            if self._free(self.benches[(depot.depot_id, bench_id)], start, end):
                return bench_id
        return None

    def grid_has_room(self, grid: ControlledGrid, start: datetime, end: datetime) -> bool:
        overlapping = sum(1 for s, e, _ in self.airspace[grid.grid_id] if not (end <= s or start >= e))
        return overlapping < grid.max_concurrent_operations


def plan_missions(engine: Engine, missions: list[Mission], reserve_fraction: float, allow_marginal: bool,
                  not_before: datetime | None) -> tuple[list[FlightPlan], list[Rejection], Ledger,
                                                        list[PadReservation], list[BenchReservation],
                                                        list[AirspaceWindow]]:
    """Greedy priority-ordered assignment: medical first, then earliest service window."""
    ledger = Ledger(engine)
    flights: list[FlightPlan] = []
    rejections: list[Rejection] = []
    pads: list[PadReservation] = []
    benches: list[BenchReservation] = []
    windows: list[AirspaceWindow] = []
    ordered = sorted(missions, key=lambda m: (PRIORITY_RANK[m.priority], m.window_start_utc, m.mission_id))
    step = timedelta(minutes=settings.schedule_step_minutes)

    for mission in ordered:
        if mission.status != "PENDING":
            rejections.append(Rejection(mission_id=mission.mission_id, priority=mission.priority,
                                        depot_id=mission.pickup_depot_id, reason_code="MISSION_NOT_PENDING",
                                        reason=f"Mission status is {mission.status}.",
                                        stage=CONSTRAINT_STAGE["MISSION_NOT_PENDING"]))
            continue
        depot = engine.depots[mission.pickup_depot_id]
        prep = timedelta(minutes=depot.pad_prep_minutes)
        turn = timedelta(minutes=depot.turnaround_minutes)
        swap = timedelta(minutes=depot.battery_swap_minutes)
        hold = timedelta(minutes=settings.pad_launch_hold_minutes)
        best_fail: tuple[int, str, str] = (0, "NO_SLOT_IN_WINDOW", "No hourly slot in the service window works.")
        chosen: dict[str, Any] | None = None

        for slot in slot_hours(engine, mission):
            results, block = engine.evaluate(mission, slot, reserve_fraction)
            if block is not None:
                stage = CONSTRAINT_STAGE.get(block[0], 0)
                if stage > best_fail[0]:
                    best_fail = (stage, block[0], block[1])
                continue
            options: list[tuple[datetime, int, Assessment, str, str, str]] = []
            any_airworthy = False
            for index, result in enumerate(results):
                if not result.ok:
                    if result.stage > best_fail[0]:
                        best_fail = (result.stage, result.code, result.detail)
                    continue
                any_airworthy = True
                if not allow_marginal and result.margin_pct < settings.marginal_energy_margin_pct:
                    if CONSTRAINT_STAGE["ENERGY_RESERVE"] > best_fail[0]:
                        best_fail = (CONSTRAINT_STAGE["ENERGY_RESERVE"], "ENERGY_RESERVE",
                                     f"Energy margin {result.margin_pct:.1f} % is below the marginal threshold.")
                    continue
                ac = result.aircraft
                flight_hours = result.flight_seconds / 3600.0
                if ledger.hours[ac.aircraft_id] + flight_hours > ac.flight_hours_to_next_inspection:
                    if CONSTRAINT_STAGE["MAINTENANCE_DUE"] > best_fail[0]:
                        best_fail = (CONSTRAINT_STAGE["MAINTENANCE_DUE"], "MAINTENANCE_DUE",
                                     f"{ac.aircraft_id} would exceed its inspection interval on this flight.")
                    continue
                earliest = max(slot, mission.window_start_utc, engine.day_start)
                if not_before is not None:
                    earliest = max(earliest, not_before)
                slot_end = slot + timedelta(hours=1)
                latest = min(slot_end, mission.window_end_utc - timedelta(seconds=result.outbound_seconds))
                moment = earliest
                while moment <= latest:
                    arrival = moment + timedelta(seconds=result.flight_seconds)
                    block_start = moment - prep
                    block_end = arrival + turn + swap
                    if not Ledger._free(ledger.aircraft[ac.aircraft_id], block_start, block_end):
                        moment += step
                        continue
                    launch_pad = ledger.free_pad(depot, block_start, moment + hold)
                    if launch_pad is None:
                        moment += step
                        continue
                    ledger.pads[(depot.depot_id, launch_pad)].append((block_start, moment + hold, "probe"))
                    recovery_pad = ledger.free_pad(depot, arrival, block_end)
                    ledger.pads[(depot.depot_id, launch_pad)].pop()
                    if recovery_pad is None:
                        moment += step
                        continue
                    bench = ledger.free_bench(depot, arrival + turn, block_end)
                    if bench is None:
                        moment += step
                        continue
                    grids = [g for g in engine.grids_crossed([engine.projector.xy(p[0], p[1]) for p in result.route_ll])
                             if g.authorisation_required]
                    if any(not ledger.grid_has_room(g, moment, arrival) for g in grids):
                        moment += step
                        continue
                    options.append((moment, index, result, launch_pad, recovery_pad, bench))
                    break
            if options:
                options.sort(key=lambda o: (o[0], o[1]))
                moment, _, result, launch_pad, recovery_pad, bench = options[0]
                chosen = {"slot": slot, "departure": moment, "result": result, "launch_pad": launch_pad,
                          "recovery_pad": recovery_pad, "bench": bench}
                break
            if any_airworthy and best_fail[0] < CONSTRAINT_STAGE["NO_AIRCRAFT_AVAILABLE"]:
                best_fail = (CONSTRAINT_STAGE["NO_AIRCRAFT_AVAILABLE"], "NO_AIRCRAFT_AVAILABLE",
                             "Every suitable airframe, pad or airspace window is already booked inside the "
                             "service window.")

        if chosen is None:
            rejections.append(Rejection(mission_id=mission.mission_id, priority=mission.priority,
                                        depot_id=mission.pickup_depot_id, reason_code=best_fail[1],
                                        reason=best_fail[2], stage=best_fail[0]))
            continue

        result: Assessment = chosen["result"]
        ac = result.aircraft
        departure: datetime = chosen["departure"]
        arrival = departure + timedelta(seconds=result.flight_seconds)
        delivery = departure + timedelta(seconds=result.outbound_seconds)
        block_start = departure - prep
        block_end = arrival + turn + swap
        launch_pad = chosen["launch_pad"]
        recovery_pad = chosen["recovery_pad"]
        bench = chosen["bench"]
        ledger.aircraft[ac.aircraft_id].append((block_start, block_end, mission.mission_id))
        ledger.pads[(depot.depot_id, launch_pad)].append((block_start, departure + hold, mission.mission_id))
        ledger.pads[(depot.depot_id, recovery_pad)].append((arrival, block_end, mission.mission_id))
        ledger.benches[(depot.depot_id, bench)].append((arrival + turn, block_end, mission.mission_id))
        ledger.hours[ac.aircraft_id] += result.flight_seconds / 3600.0
        pads.append(PadReservation(depot_id=depot.depot_id, pad_id=launch_pad, purpose="LAUNCH",
                                   mission_id=mission.mission_id, aircraft_id=ac.aircraft_id,
                                   start_utc=block_start, end_utc=departure + hold))
        pads.append(PadReservation(depot_id=depot.depot_id, pad_id=recovery_pad, purpose="RECOVERY",
                                   mission_id=mission.mission_id, aircraft_id=ac.aircraft_id,
                                   start_utc=arrival, end_utc=block_end))
        benches.append(BenchReservation(depot_id=depot.depot_id, bench_id=bench, mission_id=mission.mission_id,
                                        aircraft_id=ac.aircraft_id, start_utc=arrival + turn, end_utc=block_end))
        for grid in engine.grids_crossed([engine.projector.xy(p[0], p[1]) for p in result.route_ll]):
            if not grid.authorisation_required:
                continue
            ledger.airspace[grid.grid_id].append((departure, arrival, mission.mission_id))
            windows.append(AirspaceWindow(grid_id=grid.grid_id, mission_id=mission.mission_id,
                                          aircraft_id=ac.aircraft_id, authorisation_source=grid.authorisation_source,
                                          ceiling_m_agl=grid.ceiling_m_agl, start_utc=departure, end_utc=arrival))
        notes = list(result.notes)
        if result.detour_km > 0.01:
            notes.append(f"Routed {result.detour_km:.2f} km around restricted airspace.")
        if result.margin_pct < settings.marginal_energy_margin_pct:
            notes.append(f"Marginal energy: {result.margin_pct:.1f} % of usable energy above the reserve.")
        if engine.is_night(departure) or engine.is_night(arrival):
            notes.append("Night operation: anti-collision lighting required (14 CFR 107.29).")
        flights.append(FlightPlan(
            mission_id=mission.mission_id, priority=mission.priority, verdict="GO", reason_code="GO",
            reason="Assigned within every modelled limit.", depot_id=depot.depot_id, aircraft_id=ac.aircraft_id,
            aircraft_model=ac.model, airframe=ac.airframe, launch_pad_id=launch_pad, recovery_pad_id=recovery_pad,
            payload_mass_kg=mission.payload_mass_kg,
            takeoff_mass_kg=round(ac.empty_mass_kg + mission.payload_mass_kg, 3), mtow_kg=ac.mtow_kg,
            block_start_utc=block_start, departure_utc=departure, delivery_utc=delivery, arrival_utc=arrival,
            block_end_utc=block_end, cruise_altitude_m_agl=result.cruise_alt,
            straight_line_km=round(haversine_km(depot.lat, depot.lon, mission.delivery_lat, mission.delivery_lon), 3),
            corridor_km=result.corridor_km, detour_km=result.detour_km,
            flight_time_minutes=round(result.flight_seconds / 60.0, 2), energy_required_wh=result.energy_wh,
            usable_energy_wh=result.usable_wh, reserve_wh=result.reserve_wh, diversion_wh=result.diversion_wh,
            energy_margin_wh=result.margin_wh,
            min_remaining_usable_wh=round(result.usable_wh - result.energy_wh, 2),
            min_state_of_charge_pct=result.min_soc_pct,
            alternate_site_id=result.alternate.site_id if result.alternate else "",
            alternate_distance_km=result.alternate_km, airspace_clearances=result.clearances,
            weather=weather_view(engine, chosen["slot"], depot, result.cruise_alt),
            waypoints=result.waypoints, legs=result.legs, notes=notes))
    return flights, rejections, ledger, pads, benches, windows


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
    logger.info("Loaded %d missions, %d aircraft, %d depots for planning day %s", len(state.engine.missions),
                len(state.engine.aircraft), len(state.engine.depots), state.engine.planning_day)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    age = (utcnow().date() - engine.planning_day).days
    return {"status": "ok", "version": settings.app_version, "missions": len(engine.missions),
            "aircraft": len(engine.aircraft), "depots": len(engine.depots),
            "planning_day": engine.planning_day.isoformat(), "data_age_days": age,
            "committed_flights": len(engine.assignments),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/missions/feasibility", response_model=FeasibilityPage, tags=["missions"])
def mission_feasibility(
    _: Annotated[str, Depends(require_api_key)],
    status: Annotated[list[Literal["PENDING", "HELD", "CANCELLED", "COMMITTED"]] | None, Query()] = None,
    priority: Annotated[list[Literal["MEDICAL", "STANDARD", "SCHEDULED"]] | None, Query()] = None,
    depot_id: Annotated[str | None, Query(max_length=12)] = None,
    verdict: Annotated[list[Literal["FEASIBLE", "MARGINAL", "BLOCKED"]] | None, Query()] = None,
    constraint: Annotated[list[str] | None, Query()] = None,
    payload_band_filter: Annotated[Literal["LIGHT", "MEDIUM", "HEAVY"] | None, Query(alias="payload_band")] = None,
    distance_band_filter: Annotated[Literal["SHORT", "MEDIUM", "LONG"] | None, Query(alias="distance_band")] = None,
    hour_from: Annotated[int | None, Query(ge=0, le=23)] = None,
    hour_to: Annotated[int | None, Query(ge=0, le=23)] = None,
    reserve_fraction: Annotated[float | None, Query(ge=0.05, le=0.5)] = None,
    include_legs: Annotated[bool, Query()] = True,
    sort_by: Annotated[Literal["priority", "distance", "payload", "window_start", "energy_margin", "verdict"],
                       Query()] = "priority",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> FeasibilityPage:
    engine = state.engine
    if depot_id is not None and depot_id not in engine.depots:
        raise api_error(404, "DEPOT_NOT_FOUND", "Unknown depot id.", {"known": sorted(engine.depots)})
    if hour_from is not None and hour_to is not None and hour_from > hour_to:
        raise api_error(422, "INVALID_HOUR_RANGE", "hour_from must not be after hour_to.",
                        {"hour_from": hour_from, "hour_to": hour_to})
    reserve = reserve_fraction if reserve_fraction is not None else settings.reserve_fraction
    statuses = set(status) if status else None
    priorities = set(priority) if priority else None
    verdicts = set(verdict) if verdict else None
    constraints = {c.upper() for c in constraint} if constraint else None
    rows: list[FeasibilityView] = []
    with engine.lock:
        for mission in engine.missions.values():
            if statuses and mission.status not in statuses:
                continue
            if priorities and mission.priority not in priorities:
                continue
            if depot_id and mission.pickup_depot_id != depot_id:
                continue
            if payload_band_filter and payload_band(mission.payload_mass_kg) != payload_band_filter:
                continue
            start_hour = engine.hour_of(max(mission.window_start_utc, engine.day_start))
            if hour_from is not None and start_hour < hour_from:
                continue
            if hour_to is not None and start_hour > hour_to:
                continue
            view = build_feasibility(engine, mission, reserve)
            if distance_band_filter and view.distance_band != distance_band_filter:
                continue
            if verdicts and view.verdict not in verdicts:
                continue
            if constraints and view.binding_constraint not in constraints:
                continue
            rows.append(view)
    keys = {
        "priority": lambda v: (PRIORITY_RANK[v.priority], v.window_start_utc, v.mission_id),
        "distance": lambda v: (-v.straight_line_km, v.mission_id),
        "payload": lambda v: (-v.payload_mass_kg, v.mission_id),
        "window_start": lambda v: (v.window_start_utc, v.mission_id),
        "energy_margin": lambda v: (v.energy_margin_pct if v.energy_margin_pct is not None else -1e9, v.mission_id),
        "verdict": lambda v: ({"BLOCKED": 0, "MARGINAL": 1, "FEASIBLE": 2}[v.verdict], v.mission_id),
    }
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)
    if not include_legs:
        window = [v.model_copy(update={"legs": []}) for v in window]

    blocked_by_reason: dict[str, int] = defaultdict(int)
    for v in rows:
        if v.verdict == "BLOCKED":
            blocked_by_reason[v.binding_constraint] += 1
    flight_minutes = sum(v.flight_time_minutes or 0.0 for v in rows)
    energy = sum(v.energy_required_wh or 0.0 for v in rows)
    fleet_minutes = len(engine.aircraft) * 24 * 60
    summary = {
        "missions": len(rows),
        "by_verdict": {name: sum(v.verdict == name for v in rows) for name in ("FEASIBLE", "MARGINAL", "BLOCKED")},
        "blocked_by_reason": dict(sorted(blocked_by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_priority": {name: sum(v.priority == name for v in rows) for name in PRIORITY_RANK},
        "total_flight_time_minutes": round(flight_minutes, 1),
        "total_energy_wh": round(energy, 1),
        "mean_detour_km": round(statistics.fmean([v.detour_km for v in rows]), 3) if rows else 0.0,
        "missions_needing_detour": sum(v.detour_km > 0.01 for v in rows),
        "fleet_utilisation_potential_pct": round(100.0 * flight_minutes / fleet_minutes, 2) if fleet_minutes else 0.0,
        "would_fly_with_other_aircraft": sum(v.feasible_with_other_aircraft for v in rows),
        "would_fly_in_a_later_slot": sum(v.feasible_at_hour_utc is not None for v in rows),
        "reserve_fraction": reserve,
    }
    return FeasibilityPage(planning_day=engine.planning_day, as_of=utcnow(), data=window, pagination=meta,
                           summary=summary)


@app.post("/api/v1/flights/plan", response_model=PlanResponse, tags=["flights"])
def flights_plan(req: PlanRequest, actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
    engine = state.engine
    fingerprint = hashlib.sha256(req.model_dump_json(exclude={"request_id"}).encode()).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        stored_fingerprint, response = cached
        if stored_fingerprint != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": str(req.request_id)})
        return response.model_copy(update={"idempotent_replay": True})

    reserve = req.reserve_fraction if req.reserve_fraction is not None else settings.reserve_fraction
    with engine.lock:
        if req.mission_ids:
            unknown = [m for m in req.mission_ids if m not in engine.missions]
            if unknown:
                raise api_error(404, "MISSION_NOT_FOUND", "Unknown mission ids.", {"unknown": unknown[:20]})
            targets = [engine.missions[m] for m in dict.fromkeys(req.mission_ids)]
        else:
            if req.depot_id not in engine.depots:
                raise api_error(404, "DEPOT_NOT_FOUND", "Unknown depot id.", {"known": sorted(engine.depots)})
            targets = [m for m in engine.missions.values() if m.pickup_depot_id == req.depot_id]
        if req.priority:
            wanted = set(req.priority)
            targets = [m for m in targets if m.priority in wanted]
        if not targets:
            raise api_error(404, "NO_MISSIONS", "No mission matches the requested scope.",
                            {"depot_id": req.depot_id, "priority": req.priority})
        if len(targets) > settings.max_plan_missions:
            raise api_error(413, "TOO_MANY_MISSIONS",
                            f"At most {settings.max_plan_missions} missions per planning request.",
                            {"requested": len(targets), "limit": settings.max_plan_missions})
        if req.mode == "COMMIT":
            already = [m.mission_id for m in targets if m.mission_id in engine.assignments]
            if already:
                raise api_error(409, "MISSION_ALREADY_COMMITTED", "Some missions are already booked.",
                                {"missions": already[:20]})

        flights, rejections, ledger, pads, benches, windows = plan_missions(
            engine, targets, reserve, req.allow_marginal, req.not_before_utc)

        duty: list[DutyTimeline] = []
        by_aircraft: dict[str, list[FlightPlan]] = defaultdict(list)
        for flight in flights:
            by_aircraft[flight.aircraft_id].append(flight)
        for ac_id in sorted(by_aircraft):
            ac = engine.aircraft[ac_id]
            group = sorted(by_aircraft[ac_id], key=lambda f: f.departure_utc)
            total_flight = sum(f.flight_time_minutes for f in group)
            before = round(ac.flight_hours_to_next_inspection - engine.aircraft_hours_used[ac_id], 2)
            duty.append(DutyTimeline(
                aircraft_id=ac_id, model=ac.model, depot_id=ac.home_depot_id,
                flights=[DutyEntry(mission_id=f.mission_id, block_start_utc=f.block_start_utc,
                                   departure_utc=f.departure_utc, arrival_utc=f.arrival_utc,
                                   block_end_utc=f.block_end_utc, flight_minutes=f.flight_time_minutes,
                                   energy_wh=f.energy_required_wh) for f in group],
                total_flight_minutes=round(total_flight, 2),
                total_block_minutes=round(sum((f.block_end_utc - f.block_start_utc).total_seconds() / 60.0
                                              for f in group), 2),
                total_energy_wh=round(sum(f.energy_required_wh for f in group), 2),
                flight_hours_to_next_inspection_before=before,
                flight_hours_to_next_inspection_after=round(before - total_flight / 60.0, 2)))

        committed = False
        if req.mode == "COMMIT":
            engine.booked_aircraft = defaultdict(list, {k: list(v) for k, v in ledger.aircraft.items()})
            engine.booked_pads = defaultdict(list, {k: list(v) for k, v in ledger.pads.items()})
            engine.booked_benches = defaultdict(list, {k: list(v) for k, v in ledger.benches.items()})
            engine.booked_airspace = defaultdict(list, {k: list(v) for k, v in ledger.airspace.items()})
            engine.aircraft_hours_used = defaultdict(float, dict(ledger.hours))
            for flight in flights:
                engine.assignments[flight.mission_id] = {
                    "aircraft_id": flight.aircraft_id, "departure_utc": flight.departure_utc,
                    "arrival_utc": flight.arrival_utc, "launch_pad_id": flight.launch_pad_id,
                    "recovery_pad_id": flight.recovery_pad_id, "request_id": str(req.request_id)}
                mission = engine.missions[flight.mission_id]
                engine.missions[flight.mission_id] = mission.model_copy(update={"status": "COMMITTED"})
            engine.booking_version += 1
            committed = True

    medical = [f for f in flights if f.priority == "MEDICAL"]
    medical_total = sum(1 for m in targets if m.priority == "MEDICAL")
    reason_counts: dict[str, int] = defaultdict(int)
    for rejection in rejections:
        reason_counts[rejection.reason_code] += 1
    summary = {
        "missions_requested": len(targets),
        "go": len(flights),
        "no_go": len(rejections),
        "rejected_by_reason": dict(sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "medical_requested": medical_total,
        "medical_go": len(medical),
        "aircraft_used": len(duty),
        "pads_used": len({(p.depot_id, p.pad_id) for p in pads}),
        "airspace_windows": len(windows),
        "total_flight_minutes": round(sum(f.flight_time_minutes for f in flights), 2),
        "total_energy_wh": round(sum(f.energy_required_wh for f in flights), 2),
        "total_detour_km": round(sum(f.detour_km for f in flights), 3),
        "min_state_of_charge_pct": round(min((f.min_state_of_charge_pct for f in flights), default=100.0), 2),
        "advisory": "Planning aid only. Flight requires the civil aviation authority's authorisation.",
    }
    response = PlanResponse(request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
                            planning_day=engine.planning_day, reserve_fraction=reserve, flights=flights,
                            rejected=sorted(rejections, key=lambda r: (PRIORITY_RANK[r.priority], r.mission_id)),
                            aircraft_duty=duty, pad_reservations=pads, bench_reservations=benches,
                            airspace_windows=windows, summary=summary)
    state.idempotency.put(str(req.request_id), (fingerprint, response))
    logger.info("plan %s mode=%s missions=%d go=%d no_go=%d medical=%d/%d committed=%s actor=%s",
                req.request_id, req.mode, len(targets), len(flights), len(rejections), len(medical), medical_total,
                committed, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
