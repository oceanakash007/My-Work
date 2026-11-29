"""
app.py -- Hospital Blood Bank Inventory & Crossmatch
===================================================

FastAPI + Pydantic v2 transfusion-service engine over a synthetic blood bank
inventory of red cells, apheresis platelets, plasma and cryoprecipitate.

* **Dating periods.** Every unit's expiry is recomputed from its collection,
  irradiation, thaw and wash timestamps rather than trusted from the label:
  red cells 42 days in an additive solution and 35 days in CPDA-1, apheresis
  platelets 5 days (7 with an FDA-cleared bacterial-risk-control strategy),
  frozen plasma 1 year, thawed plasma 24 hours as FFP or 5 days once
  relabelled, thawed cryoprecipitate 6 hours, washed components 24 hours, and
  irradiated red cells 28 days from irradiation *or* the original expiry,
  whichever is sooner. The binding rule is reported per unit. The periods
  follow FDA 21 CFR 610.53 and the AABB Standards for Blood Banks and
  Transfusion Services / AABB Circular of Information.

* **Compatibility.** The real donor-to-recipient matrices, in the right
  direction per component: red cells travel donor antigen to recipient
  antibody (group O to anyone, AB from anyone), while plasma, platelets and
  cryoprecipitate travel the opposite way (group AB plasma to anyone, O
  recipients take any plasma). RhD is enforced for cellular components only:
  a D-positive red cell unit is never issued to a D-negative recipient outside
  an attested emergency release, and never to a recipient of childbearing
  potential. Platelets that are plasma-ABO-incompatible are issued only when
  the donor is tested low-titre anti-A,B or the unit is plasma-reduced.

* **Antibodies and special requirements.** Antigen-negative units are selected
  for every clinically significant alloantibody on record, current or historic
  (AABB Standard 5.14 honours antibody history even once the antibody has
  evanesced). Irradiation, CMV-safe, washed, leucocyte-reduced,
  haemoglobin-S-negative, fresher-unit and prophylactic C/E/K phenotype
  requirements are derived from the patient's age, diagnosis, immune status,
  CMV serology, IgA status and reaction history, then unioned with the
  requirements already on file.

* **Issue policy.** Within the compatible pool, units are issued
  first-expiring-first-out, with autologous and directed units used first and
  a scarcity penalty that keeps O-negative red cells for O-negative
  recipients. Electronic crossmatch is offered only with a negative antibody
  screen, no history of a clinically significant antibody, two concordant ABO
  determinations and receipt-confirmed donor units; otherwise an
  immediate-spin or full antiglobulin crossmatch is required. Orders are
  checked against the maximum surgical blood order schedule, massive
  transfusion protocol packs are assembled from the pack definitions, and
  emergency release of uncrossmatched group O units requires a physician
  attestation (FDA 21 CFR 606.151(e)).

This is a prototype on synthetic data. It is not a licensed blood
establishment computer software system.

Endpoints
---------
GET  /api/v1/inventory/units      Inventory, outdate and shortage picture with a suggested order.
POST /api/v1/orders/crossmatch    Fill a clinical order: compatibility, requirements, reservation.
GET  /health                      Liveness and readiness.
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
DEV_API_KEY = "dev-bloodbank-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``BLOODBANK_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="BLOODBANK_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set BLOODBANK_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Hospital Blood Bank Inventory & Crossmatch"
    dataset_path: Path = BASE_DIR / "blood_bank_inventory.json"
    # Inventory policy
    expiry_warning_hours: int = Field(default=72, ge=1, le=720)
    demand_ewma_alpha: float = Field(default=0.12, gt=0, le=1)
    surplus_days_of_supply: float = Field(default=9.0, gt=1, le=120)
    critical_days_of_supply: float = Field(default=3.0, gt=0, le=30)
    o_negative_target_fraction: float = Field(default=0.12, gt=0, le=1)
    # Crossmatch policy
    reservation_hours: int = Field(default=72, ge=1, le=336)
    sample_validity_hours_recent_exposure: int = Field(default=72, ge=1, le=336)
    sample_validity_hours_default: int = Field(default=336, ge=1, le=2160)
    neonatal_age_days: int = Field(default=120, ge=1, le=365)
    neonatal_exchange_max_unit_age_days: int = Field(default=5, ge=1, le=35)
    neonatal_top_up_max_unit_age_days: int = Field(default=7, ge=1, le=35)
    cmv_safe_accepts_leucoreduction: bool = True
    cmv_seronegative_required_for_neonates: bool = True
    cryo_abo_exception_min_weight_kg: float = Field(default=20.0, gt=0, le=200)
    max_units_per_order: int = Field(default=40, ge=1, le=200)
    max_rejected_detail: int = Field(default=60, ge=1, le=500)


settings = Settings()
logger = configure_logging("bloodbank")

# =========================================================================== #
# Reference tables                                                            #
# =========================================================================== #
# Red cells: the donor ABO groups whose cells a recipient's plasma will not
# attack (recipient -> acceptable donor groups).
RBC_DONOR_FOR_RECIPIENT: dict[str, list[str]] = {
    "O": ["O"], "A": ["A", "O"], "B": ["B", "O"], "AB": ["AB", "A", "B", "O"]}
# Plasma-bearing components run the other way: the donor's isohaemagglutinins
# must not attack the recipient's red cells (recipient -> acceptable donors).
PLASMA_DONOR_FOR_RECIPIENT: dict[str, list[str]] = {
    "O": ["O", "A", "B", "AB"], "A": ["A", "AB"], "B": ["B", "AB"], "AB": ["AB"]}

ANTIGENS = ["C", "c", "E", "e", "K", "Fya", "Fyb", "Jka", "Jkb", "S", "s"]
ANTIBODY_TO_ANTIGEN: dict[str, str] = {
    "anti-C": "C", "anti-c": "c", "anti-E": "E", "anti-e": "e", "anti-K": "K",
    "anti-Fya": "Fya", "anti-Fyb": "Fyb", "anti-Jka": "Jka", "anti-Jkb": "Jkb",
    "anti-S": "S", "anti-s": "s"}
# Rh, Kell, Duffy, Kidd and MNS S/s antibodies are clinically significant and
# always demand antigen-negative red cells. Cold-reacting specificities only
# matter if they are reactive at 37 C.
ALWAYS_SIGNIFICANT = set(ANTIBODY_TO_ANTIGEN)
CELLULAR_CLASSES = ["RED_CELLS", "PLATELETS"]
PHENOTYPE_MATCH_ANTIGENS = ["C", "E", "K"]
IRRADIATION_DIAGNOSES = {"HSCT_RECIPIENT", "HODGKIN_LYMPHOMA", "CONGENITAL_IMMUNODEFICIENCY",
                         "ACUTE_LEUKAEMIA_INDUCTION"}
PHENOTYPE_DIAGNOSES = {"SICKLE_CELL_DISEASE", "THALASSAEMIA_MAJOR"}
CMV_RISK_DIAGNOSES = {"HSCT_RECIPIENT", "CONGENITAL_IMMUNODEFICIENCY"}
RELATED_DONOR_RELATIONSHIPS = {"FIRST_DEGREE_RELATIVE", "SECOND_DEGREE_RELATIVE"}
OPEN_EXCURSION_DISPOSITIONS = {"PENDING_REVIEW", "QUARANTINED", "DISCARDED"}

REQUIREMENT_REFERENCE: dict[str, str] = {
    "IRRADIATED": "AABB Standards 5.19.4 -- irradiation of cellular components to prevent TA-GVHD",
    "CMV_NEGATIVE": "AABB Standards 5.19.3 -- CMV-reduced-risk cellular components",
    "LEUCOCYTE_REDUCED": "AABB Standards 5.19.2 / FDA leucocyte-reduction labelling (< 5 x 10^6 residual)",
    "WASHED": "AABB Circular of Information -- washed components for IgA deficiency and severe allergy",
    "HBS_NEGATIVE": "AABB Standards 5.19.6 -- haemoglobin S negative red cells for neonatal use",
    "PHENOTYPE_MATCHED_CEK": "AABB Standards 5.19.7 -- prophylactic Rh/K matching for chronic transfusion",
    "ANTIGEN_NEGATIVE": "AABB Standards 5.14.1 -- antigen-negative units for clinically significant antibodies",
    "FRESH_UNIT": "AABB Circular of Information -- fresher red cells for neonatal exchange (potassium load)",
    "GROUP_O_RED_CELLS": "AABB Standards 5.26 -- group O red cells for neonatal transfusion",
}


class ComponentClass(str, Enum):
    RED_CELLS = "RED_CELLS"
    PLATELETS = "PLATELETS"
    PLASMA = "PLASMA"
    CRYOPRECIPITATE = "CRYOPRECIPITATE"


class UnitStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    RESERVED = "RESERVED"
    ISSUED = "ISSUED"
    QUARANTINED = "QUARANTINED"
    DISCARDED = "DISCARDED"
    EXPIRED = "EXPIRED"


class Requirement(str, Enum):
    IRRADIATED = "IRRADIATED"
    CMV_NEGATIVE = "CMV_NEGATIVE"
    LEUCOCYTE_REDUCED = "LEUCOCYTE_REDUCED"
    WASHED = "WASHED"
    HBS_NEGATIVE = "HBS_NEGATIVE"
    PHENOTYPE_MATCHED_CEK = "PHENOTYPE_MATCHED_CEK"
    ANTIGEN_NEGATIVE = "ANTIGEN_NEGATIVE"
    FRESH_UNIT = "FRESH_UNIT"
    GROUP_O_RED_CELLS = "GROUP_O_RED_CELLS"


class CrossmatchMethod(str, Enum):
    ELECTRONIC = "ELECTRONIC"
    IMMEDIATE_SPIN = "IMMEDIATE_SPIN"
    SEROLOGIC_AHG = "SEROLOGIC_AHG"
    NOT_REQUIRED = "NOT_REQUIRED"
    UNCROSSMATCHED_EMERGENCY_RELEASE = "UNCROSSMATCHED_EMERGENCY_RELEASE"


TURNAROUND_MINUTES = {CrossmatchMethod.ELECTRONIC: 5, CrossmatchMethod.IMMEDIATE_SPIN: 20,
                      CrossmatchMethod.SEROLOGIC_AHG: 45, CrossmatchMethod.NOT_REQUIRED: 10,
                      CrossmatchMethod.UNCROSSMATCHED_EMERGENCY_RELEASE: 0}


class SupplyStatus(str, Enum):
    CRITICAL = "CRITICAL"
    LOW = "LOW"
    ADEQUATE = "ADEQUATE"
    SURPLUS = "SURPLUS"


class OrderType(str, Enum):
    ROUTINE = "ROUTINE"
    MTP = "MTP"
    EMERGENCY_RELEASE = "EMERGENCY_RELEASE"


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
def _check_phenotype(value: dict[str, bool]) -> dict[str, bool]:
    missing = [antigen for antigen in ANTIGENS if antigen not in value]
    if missing:
        raise ValueError(f"phenotype is missing antigens: {missing}")
    extra = [key for key in value if key not in ANTIGENS]
    if extra:
        raise ValueError(f"phenotype has unknown antigens: {extra}")
    return value


class TemperatureExcursion(StrictModel):
    started_utc: datetime
    duration_minutes: int = Field(ge=0, le=100000)
    max_temp_c: float = Field(ge=-80, le=80)
    disposition: Literal["RETURNED_TO_INVENTORY", "PENDING_REVIEW", "QUARANTINED", "DISCARDED"]


class BloodUnit(StrictModel):
    unit_id: str = Field(pattern=r"^BU-\d{5}$")
    din: str = Field(min_length=8, max_length=24)
    collection_facility: str
    component: str
    component_class: ComponentClass
    isbt_product_code: str
    component_description: str
    abo: Literal["A", "B", "AB", "O"]
    rh_d: Literal["POS", "NEG"]
    abo_confirmed_on_receipt: bool
    phenotype: dict[str, bool]
    cmv_negative: bool
    leucocyte_reduced: bool
    irradiated: bool
    washed: bool
    pathogen_reduced: bool
    plasma_reduced: bool
    low_titre_anti_a_b: bool
    iga_deficient_donor: bool
    haemoglobin_s_status: Literal["NEGATIVE", "POSITIVE", "NOT_SCREENED"]
    anticoagulant: str
    volume_ml: int = Field(gt=0, le=1000)
    collection_datetime_utc: datetime
    irradiation_datetime_utc: datetime | None = None
    thaw_datetime_utc: datetime | None = None
    wash_datetime_utc: datetime | None = None
    relabeled_thawed_plasma: bool
    labeled_expiry_utc: datetime
    storage_site: str
    storage_device: str
    storage_device_name: str
    storage_temp_c: float = Field(ge=-80, le=50)
    temperature_excursions: list[TemperatureExcursion]
    status: UnitStatus
    reserved_for_patient_id: str | None = None
    reserved_until_utc: datetime | None = None
    issued_to_patient_id: str | None = None
    autologous_for_patient_id: str | None = None
    directed_for_patient_id: str | None = None
    directed_donor_relationship: str | None = None
    unit_cost: Decimal = Field(gt=0)
    synthetic_scenario: str

    @field_validator("phenotype")
    @classmethod
    def _phenotype_complete(cls, value: dict[str, bool]) -> dict[str, bool]:
        return _check_phenotype(value)

    @field_validator("collection_datetime_utc", "irradiation_datetime_utc", "thaw_datetime_utc",
                     "wash_datetime_utc", "labeled_expiry_utc", "reserved_until_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "unit timestamp")


class Alloantibody(StrictModel):
    specificity: str
    identified_date: date
    reactive_at_37c: bool
    current_titre: str
    status: Literal["CURRENT", "HISTORIC"]


class TransfusionReaction(StrictModel):
    reaction_date: date
    reaction_type: str
    severity: Literal["MILD", "MODERATE", "SEVERE"]


class ClinicalOrder(StrictModel):
    indication: str
    component_class: ComponentClass
    units: int = Field(ge=1, le=60)
    procedure: str | None = None


class Patient(StrictModel):
    patient_id: str = Field(pattern=r"^PT-\d{4}$")
    mrn: str
    name: str
    sex: Literal["F", "M"]
    age_years: int = Field(ge=0, le=120)
    age_days: int | None = Field(default=None, ge=0, le=400)
    birth_weight_grams: int | None = Field(default=None, ge=300, le=6000)
    weight_kg: float = Field(gt=0, le=400)
    abo: Literal["A", "B", "AB", "O"]
    rh_d: Literal["POS", "NEG"]
    abo_determinations: int = Field(ge=1, le=4)
    abo_determinations_concordant: bool
    historic_record_on_file: bool
    antibody_screen: Literal["NEGATIVE", "POSITIVE"]
    alloantibodies: list[Alloantibody]
    transfusion_reactions: list[TransfusionReaction]
    diagnosis: str
    immunocompromised: bool
    purine_analogue_therapy: bool
    iga_deficient_with_anti_iga: bool
    hla_matched_platelets_required: bool
    cmv_status: Literal["SEROPOSITIVE", "SERONEGATIVE", "UNKNOWN"]
    pregnant: bool
    childbearing_potential: bool
    phenotype: dict[str, bool] | None = None
    special_requirements_on_file: list[str]
    sample_collected_utc: datetime
    transfused_or_pregnant_last_3_months: bool
    clinical_order: ClinicalOrder
    synthetic_scenario: str

    @field_validator("phenotype")
    @classmethod
    def _phenotype_complete(cls, value: dict[str, bool] | None) -> dict[str, bool] | None:
        return None if value is None else _check_phenotype(value)

    @field_validator("sample_collected_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "sample_collected_utc")


class ParLevel(StrictModel):
    component_class: ComponentClass
    abo: Literal["A", "B", "AB", "O"] | None = None
    rh_d: Literal["POS", "NEG"] | None = None
    mean_daily_issues: float = Field(ge=0, le=10000)
    par_units: int = Field(ge=0, le=100000)
    critical_units: int = Field(ge=0, le=100000)


class MtpPack(StrictModel):
    pack_id: str
    sequence: int = Field(ge=1, le=20)
    protocol: str
    red_cells: int = Field(ge=0, le=60)
    plasma: int = Field(ge=0, le=60)
    apheresis_platelets: int = Field(ge=0, le=20)
    cryoprecipitate_pools: int = Field(ge=0, le=20)


class MsbosEntry(StrictModel):
    procedure: str
    red_cells_units: int = Field(ge=0, le=60)
    type_and_screen_only: bool


class Supplier(StrictModel):
    supplier_id: str
    name: str
    routine_lead_time_hours: int = Field(gt=0, le=240)
    urgent_lead_time_hours: int = Field(gt=0, le=240)
    stat_lead_time_hours: int = Field(gt=0, le=240)
    order_cutoff_hour_utc: int = Field(ge=0, le=23)
    minimum_order_units: int = Field(ge=0, le=1000)
    delivery_days: list[str]


class DemandDay(StrictModel):
    date: date
    weekday: str
    red_cells_by_group: dict[str, int]
    by_component_class: dict[str, int]
    by_service_line: dict[str, int]


class Hospital(StrictModel):
    facility_id: str
    name: str
    isbt_facility_code: str
    transfusion_service_licence: str
    demand_history_days: int = Field(ge=7, le=400)
    demand_history: list[DemandDay] = Field(min_length=7)
    par_levels: list[ParLevel] = Field(min_length=1)
    mtp_packs: list[MtpPack] = Field(min_length=1)
    msbos: list[MsbosEntry] = Field(min_length=1)
    supplier: Supplier
    antigen_frequency: dict[str, float]
    component_dating_periods: dict[str, int]


# =========================================================================== #
# Expiry arithmetic                                                           #
# =========================================================================== #
BASE_SHELF_DAYS = {"RED_CELLS_AS": 42, "RED_CELLS_CPDA1": 35, "PLASMA_FFP": 365, "CRYOPRECIPITATE": 365}


def effective_expiry(unit: BloodUnit) -> tuple:
    """Earliest expiry across every dating rule that applies, with the binding rule's name.

    FDA 21 CFR 610.53 sets the dating periods; the AABB Standards for Blood Banks and
    Transfusion Services add the post-manipulation limits (irradiation, washing, thawing).
    """
    collection = unit.collection_datetime_utc
    if unit.component_class == ComponentClass.PLATELETS:
        days = 7 if unit.pathogen_reduced else 5
        limits = [(collection + timedelta(days=days),
                   f"COLLECTION_PLUS_{days}D" + ("_PATHOGEN_REDUCED" if unit.pathogen_reduced else ""))]
    else:
        days = BASE_SHELF_DAYS.get(unit.component, 35)
        limits = [(collection + timedelta(days=days), f"COLLECTION_PLUS_{days}D")]
    if unit.irradiation_datetime_utc is not None and unit.component_class == ComponentClass.RED_CELLS:
        # 28 days from irradiation, or the original expiry, whichever comes first.
        limits.append((unit.irradiation_datetime_utc + timedelta(days=28), "IRRADIATION_PLUS_28D"))
    if unit.thaw_datetime_utc is not None:
        if unit.component_class == ComponentClass.PLASMA:
            if unit.relabeled_thawed_plasma:
                limits.append((unit.thaw_datetime_utc + timedelta(days=5), "THAW_PLUS_5D_THAWED_PLASMA"))
            else:
                limits.append((unit.thaw_datetime_utc + timedelta(hours=24), "THAW_PLUS_24H_FFP"))
        elif unit.component_class == ComponentClass.CRYOPRECIPITATE:
            limits.append((unit.thaw_datetime_utc + timedelta(hours=6), "THAW_PLUS_6H"))
    if unit.wash_datetime_utc is not None:
        limits.append((unit.wash_datetime_utc + timedelta(hours=24), "WASH_PLUS_24H_OPEN_SYSTEM"))
    limits.sort(key=lambda item: item[0])
    return limits[0]


def has_open_excursion(unit: BloodUnit) -> bool:
    """A temperature excursion that has not been cleared bars the unit from issue."""
    return any(excursion.disposition in OPEN_EXCURSION_DISPOSITIONS
               for excursion in unit.temperature_excursions)


def unit_age_days(unit: BloodUnit, now: datetime) -> float:
    return (now - unit.collection_datetime_utc).total_seconds() / 86400.0


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class UnitView(BaseModel):
    unit_id: str
    din: str
    component: str
    component_class: ComponentClass
    isbt_product_code: str
    abo: str
    rh_d: str
    group: str
    phenotype: dict[str, bool]
    cmv_negative: bool
    irradiated: bool
    leucocyte_reduced: bool
    washed: bool
    pathogen_reduced: bool
    haemoglobin_s_status: str
    collection_datetime_utc: datetime
    labeled_expiry_utc: datetime
    effective_expiry_utc: datetime
    expiry_rule: str
    unit_age_days: float
    hours_to_expiry: float
    days_to_expiry: float
    expired: bool
    expiring_within_window: bool
    issuable: bool
    outdate_risk: bool
    status: UnitStatus
    storage_site: str
    storage_device: str
    storage_temp_c: float
    open_temperature_excursion: bool
    reserved_for_patient_id: str | None
    reserved_until_utc: datetime | None
    autologous_for_patient_id: str | None
    directed_for_patient_id: str | None
    volume_ml: int
    unit_cost: Decimal


class UnitPage(BaseModel):
    as_of_utc: datetime
    data: list[UnitView]
    pagination: PageMeta
    summary: dict[str, Any]


class EmergencyAttestation(StrictModel):
    physician_id: str = Field(pattern=r"^DR-\d{4}$")
    physician_name: str = Field(min_length=2, max_length=120)
    clinical_justification: str = Field(min_length=15, max_length=600)
    acknowledged_uncrossmatched: bool

    @model_validator(mode="after")
    def _acknowledged(self) -> "EmergencyAttestation":
        if not self.acknowledged_uncrossmatched:
            raise ValueError("the requesting physician must acknowledge that the units are uncrossmatched")
        return self


class CrossmatchRequest(StrictModel):
    request_id: uuid.UUID
    patient_id: str = Field(pattern=r"^PT-\d{4}$")
    order_type: OrderType = OrderType.ROUTINE
    component_class: ComponentClass | None = None
    units_requested: int | None = Field(default=None, ge=1, le=60)
    indication: str | None = Field(default=None, max_length=60)
    procedure: str | None = Field(default=None, max_length=80)
    mtp_pack_id: str | None = Field(default=None, max_length=40)
    msbos_override_reason: str | None = Field(default=None, min_length=10, max_length=300)
    emergency_attestation: EmergencyAttestation | None = None
    allow_abo_substitution: bool = True
    allow_duplicate_order: bool = False
    required_by_utc: datetime | None = None
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    notes: str | None = Field(default=None, max_length=500)

    @field_validator("required_by_utc")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "required_by_utc")

    @model_validator(mode="after")
    def _coherent(self) -> "CrossmatchRequest":
        if self.order_type is OrderType.MTP:
            if not self.mtp_pack_id:
                raise ValueError("mtp_pack_id is required for an MTP activation")
            if self.emergency_attestation is None:
                raise ValueError("an MTP activation requires a physician attestation")
            if self.component_class is not None or self.units_requested is not None:
                raise ValueError("MTP composition comes from the pack definition, not component_class/units")
        else:
            if self.mtp_pack_id is not None:
                raise ValueError("mtp_pack_id is only valid when order_type is MTP")
        if self.order_type is OrderType.EMERGENCY_RELEASE:
            if self.emergency_attestation is None:
                raise ValueError("emergency release requires a physician attestation")
            if self.component_class not in (None, ComponentClass.RED_CELLS):
                raise ValueError("emergency release covers group O red cells only")
        return self


class AppliedRequirement(BaseModel):
    requirement: Requirement
    basis: str
    reference: str
    detail: str | None = None


class SelectedUnit(BaseModel):
    unit_id: str
    din: str
    component: str
    component_class: ComponentClass
    abo: str
    rh_d: str
    effective_expiry_utc: datetime
    expiry_rule: str
    days_to_expiry: float
    unit_age_days: float
    selection_rank: int
    allocation_tier: int
    reasons: list[str]
    substitution: bool
    substitution_notes: list[str]
    warnings: list[str]
    unit_cost: Decimal


class RejectedUnit(BaseModel):
    unit_id: str
    component_class: ComponentClass
    abo: str
    rh_d: str
    reason_code: str
    reason: str


class Fill(BaseModel):
    component_class: ComponentClass
    units_requested: int
    units_selected: int
    shortfall: int
    compatible_pool: int


class ShortfallRemedy(BaseModel):
    component_class: ComponentClass
    shortfall: int
    units_after_manipulation: int
    actions: list[str]
    note: str


class MsbosCheck(BaseModel):
    procedure: str
    schedule_units: int
    type_and_screen_only: bool
    units_requested: int
    exceeded: bool
    override_reason: str | None


class CrossmatchEligibility(BaseModel):
    method: CrossmatchMethod
    electronic_eligible: bool
    blocking_reasons: list[str]
    estimated_turnaround_minutes: int
    sample_collected_utc: datetime
    sample_valid_until_utc: datetime
    sample_valid: bool
    sample_validity_hours: int


class CrossmatchResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["DRY_RUN", "COMMIT"]
    committed: bool
    decided_at_utc: datetime
    patient_id: str
    patient_group: str
    order_type: OrderType
    indication: str
    crossmatch: CrossmatchEligibility
    requirements_applied: list[AppliedRequirement]
    antigens_to_avoid: list[str]
    fills: list[Fill]
    selected_units: list[SelectedUnit]
    rejected_units: list[RejectedUnit]
    rejection_counts: dict[str, int]
    total_requested: int
    total_selected: int
    total_shortfall: int
    substitutions: list[str]
    requires_blood_bank_approval: bool
    approval_reasons: list[str]
    shortfall_remedies: list[ShortfallRemedy]
    msbos: MsbosCheck | None
    mtp_pack: MtpPack | None
    emergency_release: bool
    reservation_expires_utc: datetime | None
    total_cost: Decimal
    warnings: list[str]


# =========================================================================== #
# Selection context and screening                                             #
# =========================================================================== #
class SelectionContext(BaseModel):
    now: datetime
    component_class: ComponentClass
    order_type: OrderType
    requirements: list[Requirement]
    antigens_to_avoid: list[str]
    allow_abo_substitution: bool
    required_by_utc: datetime | None
    neonate: bool
    max_unit_age_days: float | None
    emergency: bool


def clinically_significant(antibody: Alloantibody) -> bool:
    """Rh, Kell, Duffy, Kidd and S/s specificities always matter; cold ones only at 37 C."""
    if antibody.specificity in ALWAYS_SIGNIFICANT:
        return True
    return antibody.reactive_at_37c


def derive_requirements(patient: Patient, indication: str, component_class: ComponentClass,
                        order_type: OrderType) -> tuple:
    """Union of the requirements on file and those derived from the clinical record.

    Returns (requirements, antigens_to_avoid, max_unit_age_days, warnings).
    """
    applied: "OrderedDict[Requirement, AppliedRequirement]" = OrderedDict()
    warnings: list[str] = []

    def add(requirement: Requirement, basis: str, detail: str | None = None) -> None:
        if requirement not in applied:
            applied[requirement] = AppliedRequirement(requirement=requirement, basis=basis,
                                                      reference=REQUIREMENT_REFERENCE[requirement.value],
                                                      detail=detail)

    cellular = component_class.value in CELLULAR_CLASSES
    neonate = patient.age_days is not None and patient.age_days <= settings.neonatal_age_days
    exchange = indication in ("NEONATAL_EXCHANGE", "INTRAUTERINE_TRANSFUSION")
    max_age: float | None = None

    # --- Neonatal and intrauterine rules (AABB Standards 5.26, Circular of Information).
    if neonate:
        if component_class is ComponentClass.RED_CELLS:
            add(Requirement.GROUP_O_RED_CELLS, "recipient is under 4 months of age")
            add(Requirement.HBS_NEGATIVE, "recipient is under 4 months of age")
            max_age = float(settings.neonatal_exchange_max_unit_age_days if exchange
                            else settings.neonatal_top_up_max_unit_age_days)
            add(Requirement.FRESH_UNIT, "neonatal transfusion limits the potassium and 2,3-DPG load",
                f"unit must be at most {max_age:.0f} days old")
        if cellular:
            add(Requirement.LEUCOCYTE_REDUCED, "recipient is under 4 months of age")
            if exchange or (patient.birth_weight_grams is not None and patient.birth_weight_grams < 1200):
                add(Requirement.IRRADIATED, "neonatal exchange or birth weight under 1200 g")
            if patient.cmv_status in ("SERONEGATIVE", "UNKNOWN"):
                add(Requirement.CMV_NEGATIVE, "neonate without documented CMV seropositivity")

    # --- Irradiation (AABB Standards 5.19.4).
    if cellular:
        if patient.diagnosis in IRRADIATION_DIAGNOSES:
            add(Requirement.IRRADIATED, f"diagnosis {patient.diagnosis} carries TA-GVHD risk")
        if patient.immunocompromised:
            add(Requirement.IRRADIATED, "documented cellular immunodeficiency")
        if patient.purine_analogue_therapy:
            add(Requirement.IRRADIATED, "purine analogue (for example fludarabine) therapy")
        if patient.hla_matched_platelets_required and component_class is ComponentClass.PLATELETS:
            add(Requirement.IRRADIATED, "HLA-matched or crossmatch-compatible platelets")

    # --- CMV-reduced-risk components (AABB Standards 5.19.3).
    if cellular and patient.cmv_status == "SERONEGATIVE":
        if patient.diagnosis in CMV_RISK_DIAGNOSES:
            add(Requirement.CMV_NEGATIVE, f"CMV-seronegative recipient with {patient.diagnosis}")
        elif patient.pregnant:
            add(Requirement.CMV_NEGATIVE, "CMV-seronegative pregnant recipient")

    # --- Washed / IgA-deficient components.
    severe_allergic = [r for r in patient.transfusion_reactions
                       if r.reaction_type == "ALLERGIC_URTICARIAL" and r.severity == "SEVERE"]
    anaphylaxis = [r for r in patient.transfusion_reactions if r.reaction_type == "ANAPHYLACTIC"]
    if patient.iga_deficient_with_anti_iga:
        add(Requirement.WASHED, "IgA deficiency with demonstrable anti-IgA")
    if anaphylaxis:
        add(Requirement.WASHED, "history of an anaphylactic transfusion reaction")
    elif len(severe_allergic) >= 2:
        add(Requirement.WASHED, "two or more severe allergic transfusion reactions")

    # --- Leucocyte reduction for recurrent febrile reactions.
    febrile = [r for r in patient.transfusion_reactions if r.reaction_type == "FEBRILE_NON_HAEMOLYTIC"]
    if cellular and len(febrile) >= 2:
        add(Requirement.LEUCOCYTE_REDUCED, "two or more febrile non-haemolytic reactions")

    # --- Prophylactic Rh/K matching for chronically transfused patients.
    if component_class is ComponentClass.RED_CELLS and patient.diagnosis in PHENOTYPE_DIAGNOSES:
        add(Requirement.PHENOTYPE_MATCHED_CEK, f"chronic transfusion for {patient.diagnosis}")
        if patient.diagnosis == "SICKLE_CELL_DISEASE":
            add(Requirement.HBS_NEGATIVE, "sickle cell disease: avoid haemoglobin S positive donors")
        if patient.phenotype is None:
            warnings.append("PHENOTYPE_NOT_ON_FILE: C/E/K matching falls back to C-, E-, K-negative units")

    # --- Antigen-negative units for every significant antibody, current or historic.
    antigens: list[str] = []
    for antibody in patient.alloantibodies:
        antigen = ANTIBODY_TO_ANTIGEN.get(antibody.specificity)
        if antigen is None:
            if clinically_significant(antibody):
                warnings.append(f"ANTIBODY_WITHOUT_ANTIGEN_RULE: {antibody.specificity} needs manual review")
            else:
                warnings.append(f"ANTIBODY_NOT_CLINICALLY_SIGNIFICANT: {antibody.specificity} "
                                "(not reactive at 37 C); no antigen-negative units required")
            continue
        if not clinically_significant(antibody):
            continue
        if antigen not in antigens:
            antigens.append(antigen)
    if antigens:
        if component_class is ComponentClass.RED_CELLS:
            add(Requirement.ANTIGEN_NEGATIVE, "identified clinically significant alloantibodies",
                ", ".join(f"{antigen}-negative" for antigen in sorted(antigens)))
        else:
            warnings.append("ANTIGEN_MATCHING_NOT_APPLICABLE: " + component_class.value +
                            " carries no significant red cell antigen load")
            antigens = []

    # --- Requirements already standing on the patient's record.
    for name in patient.special_requirements_on_file:
        try:
            requirement = Requirement(name)
        except ValueError:
            warnings.append(f"UNKNOWN_REQUIREMENT_ON_FILE: {name}")
            continue
        if requirement is Requirement.IRRADIATED and not cellular:
            continue
        add(requirement, "standing requirement on the patient's record")

    # --- Non-unit-selection advisories.
    if any(r.reaction_type == "TACO" for r in patient.transfusion_reactions):
        warnings.append("TACO_HISTORY: transfuse slowly and consider diuresis; volume per unit is not restricted")
    if any(r.reaction_type == "TRALI" for r in patient.transfusion_reactions):
        warnings.append("TRALI_HISTORY: notify the blood centre so the implicated donor can be deferred")
    if order_type is not OrderType.ROUTINE:
        warnings.append("EMERGENCY_PATHWAY: crossmatch and antibody identification continue retrospectively")
    return list(applied.values()), antigens, max_age, warnings


def screen_unit(unit: BloodUnit, patient: Patient, ctx: SelectionContext) -> dict[str, Any]:
    """Decide whether one unit may be issued to one patient, and why (or why not)."""
    rejections: list = []
    reasons: list[str] = []
    substitutions: list[str] = []
    warnings: list[str] = []
    tier = 0

    def reject(code: str, message: str) -> None:
        rejections.append((code, message))

    if unit.component_class is not ctx.component_class:
        reject("WRONG_COMPONENT", f"unit is {unit.component_class.value}, order is {ctx.component_class.value}")
        return {"eligible": False, "rejections": rejections, "reasons": reasons, "tier": tier,
                "substitutions": substitutions, "warnings": warnings, "expiry": unit.labeled_expiry_utc,
                "expiry_rule": "NOT_EVALUATED"}

    expiry, rule = effective_expiry(unit)
    if expiry <= ctx.now:
        reject("EXPIRED", f"unit expired at {expiry.isoformat()} under rule {rule}")
    if unit.status is not UnitStatus.AVAILABLE:
        own = unit.reserved_for_patient_id == patient.patient_id and unit.status is UnitStatus.RESERVED
        if own:
            reasons.append("ALREADY_RESERVED_FOR_THIS_PATIENT")
        else:
            reject("NOT_AVAILABLE", f"unit status is {unit.status.value}")
    if has_open_excursion(unit):
        reject("TEMPERATURE_EXCURSION_UNRESOLVED",
               "an uncleared storage-temperature excursion bars the unit from issue")
    if ctx.required_by_utc is not None and expiry < ctx.required_by_utc:
        reject("EXPIRES_BEFORE_REQUIRED_TIME", f"unit expires {expiry.isoformat()}, needed until "
                                               f"{ctx.required_by_utc.isoformat()}")

    # --- Directed and autologous holds.
    if unit.autologous_for_patient_id is not None:
        if unit.autologous_for_patient_id != patient.patient_id:
            reject("AUTOLOGOUS_HELD_FOR_OTHER_PATIENT",
                   f"autologous donation held for {unit.autologous_for_patient_id}")
        else:
            reasons.append("AUTOLOGOUS_DONATION_USED_FIRST")
            tier -= 10
    if unit.directed_for_patient_id is not None:
        if unit.directed_for_patient_id != patient.patient_id:
            reject("DIRECTED_HELD_FOR_OTHER_PATIENT",
                   f"directed donation held for {unit.directed_for_patient_id}")
        else:
            if unit.directed_donor_relationship in RELATED_DONOR_RELATIONSHIPS and not unit.irradiated:
                # AABB Standards 5.19.4.1: directed donations from blood relatives must be irradiated.
                reject("DIRECTED_RELATIVE_NOT_IRRADIATED",
                       "a directed donation from a blood relative must be irradiated before issue")
            else:
                reasons.append("DIRECTED_DONATION_FOR_THIS_PATIENT")
                tier -= 5

    # --- ABO and RhD, in the right direction for the component.
    identical = unit.abo == patient.abo
    if ctx.component_class is ComponentClass.RED_CELLS:
        if ctx.order_type is OrderType.EMERGENCY_RELEASE and unit.abo != "O":
            reject("EMERGENCY_RELEASE_REQUIRES_GROUP_O",
                   "uncrossmatched emergency release is restricted to group O red cells")
        if unit.abo not in RBC_DONOR_FOR_RECIPIENT[patient.abo]:
            reject("ABO_INCOMPATIBLE", f"group {unit.abo} red cells are not compatible with a group "
                                       f"{patient.abo} recipient")
        elif identical:
            reasons.append("ABO_IDENTICAL")
        else:
            if not ctx.allow_abo_substitution and ctx.order_type is OrderType.ROUTINE:
                reject("ABO_SUBSTITUTION_NOT_PERMITTED",
                       f"group {unit.abo} for a group {patient.abo} recipient needs allow_abo_substitution")
            else:
                substitutions.append(f"ABO_NON_IDENTICAL:{unit.abo}_RED_CELLS_FOR_GROUP_{patient.abo}")
                reasons.append("ABO_COMPATIBLE_SUBSTITUTION")
                tier += 2
        if Requirement.GROUP_O_RED_CELLS in ctx.requirements and unit.abo != "O":
            reject("NEONATAL_GROUP_O_REQUIRED", "red cells for a recipient under 4 months must be group O")
        if patient.rh_d == "NEG" and unit.rh_d == "POS":
            if ctx.emergency and not patient.childbearing_potential:
                substitutions.append("RHD_POSITIVE_TO_D_NEGATIVE_EMERGENCY")
                warnings.append("RHD_ALLOIMMUNISATION_RISK: D-positive red cells issued to a D-negative "
                                "recipient under emergency release")
                tier += 1
            else:
                reject("RHD_INCOMPATIBLE", "D-positive red cells must not be issued to a D-negative recipient"
                                           + (" of childbearing potential" if patient.childbearing_potential
                                              else " outside an attested emergency release"))
        elif patient.rh_d == "POS" and unit.rh_d == "NEG":
            reasons.append("RHD_NEGATIVE_UNIT_TO_D_POSITIVE_RECIPIENT")
            tier += 1
        else:
            reasons.append("RHD_IDENTICAL")
        if unit.abo == "O" and unit.rh_d == "NEG" and not (patient.abo == "O" and patient.rh_d == "NEG") \
                and ctx.order_type is OrderType.ROUTINE:
            # O-negative is the scarcest group: penalise spending it on anyone else.
            tier += 1
    elif ctx.component_class is ComponentClass.PLATELETS:
        plasma_ok = unit.abo in PLASMA_DONOR_FOR_RECIPIENT[patient.abo]
        if identical:
            reasons.append("ABO_IDENTICAL")
        elif plasma_ok:
            if not ctx.allow_abo_substitution:
                reject("ABO_SUBSTITUTION_NOT_PERMITTED", "non-identical platelets need allow_abo_substitution")
            else:
                substitutions.append(f"ABO_NON_IDENTICAL:{unit.abo}_PLATELETS_FOR_GROUP_{patient.abo}")
                reasons.append("PLASMA_ABO_COMPATIBLE_SUBSTITUTION")
                tier += 2
        elif unit.low_titre_anti_a_b or unit.plasma_reduced:
            if not ctx.allow_abo_substitution:
                reject("ABO_SUBSTITUTION_NOT_PERMITTED",
                       "minor-incompatible platelets need allow_abo_substitution")
            else:
                substitutions.append(f"ABO_MINOR_INCOMPATIBLE_MITIGATED:{unit.abo}_PLATELETS_FOR_GROUP_"
                                     f"{patient.abo}")
                reasons.append("LOW_TITRE_OR_PLASMA_REDUCED")
                warnings.append("MINOR_ABO_INCOMPATIBILITY: donor isohaemagglutinins titre-tested or the "
                                "plasma volume reduced; monitor for haemolysis")
                tier += 3
        else:
            reject("ABO_MINOR_INCOMPATIBLE_HIGH_TITRE",
                   f"group {unit.abo} platelet plasma carries anti-{'A' if patient.abo in ('A', 'AB') else 'B'}"
                   " against the recipient's red cells and the donor is not titre-tested or plasma-reduced")
        if unit.abo not in RBC_DONOR_FOR_RECIPIENT[patient.abo]:
            warnings.append("ABO_MAJOR_INCOMPATIBILITY: recipient isohaemagglutinins may reduce the platelet "
                            "count increment")
        if patient.rh_d == "NEG" and unit.rh_d == "POS":
            if patient.childbearing_potential or ctx.neonate:
                reject("RHD_INCOMPATIBLE", "D-positive platelets must not be issued to a D-negative recipient "
                                           "of childbearing potential or a neonate")
            else:
                warnings.append("RH_IMMUNE_GLOBULIN_INDICATED: D-positive platelets to a D-negative recipient")
                tier += 1
        else:
            reasons.append("RHD_ACCEPTABLE")
    else:
        plasma_ok = unit.abo in PLASMA_DONOR_FOR_RECIPIENT[patient.abo]
        if plasma_ok:
            if identical:
                reasons.append("ABO_IDENTICAL")
            elif not ctx.allow_abo_substitution:
                reject("ABO_SUBSTITUTION_NOT_PERMITTED",
                       f"group {unit.abo} {ctx.component_class.value} for a group {patient.abo} recipient "
                       "needs allow_abo_substitution")
            else:
                substitutions.append(f"ABO_NON_IDENTICAL:{unit.abo}_{ctx.component_class.value}_FOR_GROUP_"
                                     f"{patient.abo}")
                reasons.append("PLASMA_ABO_COMPATIBLE_SUBSTITUTION")
                tier += 2
                if unit.abo == "AB":
                    tier += 1  # group AB plasma is the scarce universal donor plasma
        elif ctx.component_class is ComponentClass.CRYOPRECIPITATE and not ctx.neonate \
                and patient.weight_kg >= settings.cryo_abo_exception_min_weight_kg:
            if not ctx.allow_abo_substitution:
                reject("ABO_SUBSTITUTION_NOT_PERMITTED",
                       "ABO-non-identical cryoprecipitate needs allow_abo_substitution")
            else:
                substitutions.append(f"ABO_NON_IDENTICAL_CRYO_SMALL_VOLUME:{unit.abo}_FOR_GROUP_{patient.abo}")
                warnings.append("CRYO_PLASMA_INCOMPATIBLE: the residual plasma volume is small, but monitor "
                                "for haemolysis in a repeated-pool course")
                tier += 4
        else:
            reject("ABO_INCOMPATIBLE", f"group {unit.abo} {ctx.component_class.value} plasma is not "
                                       f"compatible with a group {patient.abo} recipient")
        reasons.append("RHD_NOT_ASSESSED_ACELLULAR_COMPONENT")

    # --- Antigen-negative selection for identified alloantibodies.
    for antigen in ctx.antigens_to_avoid:
        if unit.phenotype.get(antigen, False):
            reject("ANTIGEN_POSITIVE", f"unit is {antigen}-positive and the recipient has anti-{antigen}")
        else:
            reasons.append(f"ANTIGEN_NEGATIVE:{antigen}")

    # --- Prophylactic C/E/K matching.
    if Requirement.PHENOTYPE_MATCHED_CEK in ctx.requirements:
        for antigen in PHENOTYPE_MATCH_ANTIGENS:
            patient_positive = patient.phenotype.get(antigen, False) if patient.phenotype else False
            if not patient_positive and unit.phenotype.get(antigen, False):
                reject("PHENOTYPE_MISMATCH", f"recipient is {antigen}-negative and the unit is "
                                             f"{antigen}-positive")
            elif not patient_positive:
                reasons.append(f"PHENOTYPE_MATCHED:{antigen}-negative")

    # --- Special requirements.
    for requirement in ctx.requirements:
        if requirement is Requirement.IRRADIATED and ctx.component_class.value in CELLULAR_CLASSES:
            if not unit.irradiated:
                reject("NOT_IRRADIATED", "a cellular component for this recipient must be irradiated")
            else:
                reasons.append("IRRADIATED")
        elif requirement is Requirement.CMV_NEGATIVE:
            strict = ctx.neonate and settings.cmv_seronegative_required_for_neonates
            if unit.cmv_negative:
                reasons.append("CMV_SERONEGATIVE")
            elif not strict and settings.cmv_safe_accepts_leucoreduction and unit.leucocyte_reduced:
                reasons.append("CMV_SAFE_BY_LEUCOREDUCTION")
            else:
                reject("NOT_CMV_SAFE", "a CMV-seronegative" + (" (leucoreduction not accepted for a neonate)"
                                                               if strict else " or leucocyte-reduced") +
                       " component is required")
        elif requirement is Requirement.LEUCOCYTE_REDUCED:
            if not unit.leucocyte_reduced:
                reject("NOT_LEUCOCYTE_REDUCED", "a leucocyte-reduced component is required")
            else:
                reasons.append("LEUCOCYTE_REDUCED")
        elif requirement is Requirement.WASHED:
            if ctx.component_class.value in CELLULAR_CLASSES:
                if not unit.washed:
                    reject("NOT_WASHED", "a washed component is required for this recipient")
                else:
                    reasons.append("WASHED")
            elif not unit.iga_deficient_donor:
                reject("NOT_IGA_DEFICIENT_DONOR",
                       "plasma for an IgA-deficient recipient must come from an IgA-deficient donor")
            else:
                reasons.append("IGA_DEFICIENT_DONOR")
        elif requirement is Requirement.HBS_NEGATIVE and ctx.component_class is ComponentClass.RED_CELLS:
            if unit.haemoglobin_s_status != "NEGATIVE":
                reject("HBS_NOT_NEGATIVE", f"haemoglobin S screening is {unit.haemoglobin_s_status}; a "
                                           "haemoglobin S negative unit is required")
            else:
                reasons.append("HAEMOGLOBIN_S_NEGATIVE")
        elif requirement is Requirement.FRESH_UNIT and ctx.max_unit_age_days is not None:
            age = unit_age_days(unit, ctx.now)
            if age > ctx.max_unit_age_days:
                reject("UNIT_TOO_OLD", f"unit is {age:.1f} days old; at most "
                                       f"{ctx.max_unit_age_days:.0f} days is allowed")
            else:
                reasons.append(f"FRESH_UNIT:{age:.1f}d")

    if not rejections:
        reasons.append("FIFO_EARLIEST_COMPATIBLE_EXPIRY")
    return {"eligible": not rejections, "rejections": rejections, "reasons": reasons, "tier": tier,
            "substitutions": substitutions, "warnings": warnings, "expiry": expiry, "expiry_rule": rule}


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Reservation(BaseModel):
    request_id: str
    patient_id: str
    unit_ids: list[str]
    created_utc: datetime
    expires_utc: datetime
    order_type: OrderType
    requires_approval: bool


class BloodBank:
    def __init__(self, units: list[BloodUnit], patients: list[Patient], hospital: Hospital,
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.hospital = hospital
        self.lock = threading.RLock()
        self.units: "OrderedDict[str, BloodUnit]" = OrderedDict()
        self.patients: dict[str, Patient] = {}
        self.reservations: dict[str, Reservation] = {}
        self.order_keys: dict[str, str] = {}
        for patient in patients:
            if patient.patient_id in self.patients:
                raise ValueError(f"duplicate patient {patient.patient_id}")
            self.patients[patient.patient_id] = patient
        seen_dins: set[str] = set()
        for unit in units:
            if unit.unit_id in self.units:
                raise ValueError(f"duplicate unit {unit.unit_id}")
            if unit.din in seen_dins:
                raise ValueError(f"duplicate donation identification number {unit.din}")
            seen_dins.add(unit.din)
            for field in ("reserved_for_patient_id", "issued_to_patient_id", "autologous_for_patient_id",
                          "directed_for_patient_id"):
                reference = getattr(unit, field)
                if reference is not None and reference not in self.patients:
                    raise ValueError(f"{unit.unit_id}: unknown patient {reference} in {field}")
            self.units[unit.unit_id] = unit
        self.as_of = metadata.get("as_of_utc")
        self.as_of_dt = datetime.fromisoformat(str(self.as_of).replace("Z", "+00:00")) if self.as_of \
            else utcnow()
        self.msbos = {entry.procedure: entry for entry in hospital.msbos}
        self.packs = {pack.pack_id: pack for pack in hospital.mtp_packs}
        self._demand = self._fit_demand()

    # ----------------------------------------------------------------- demand
    def _fit_demand(self) -> dict[str, float]:
        """Recency-weighted mean daily issues per red-cell group and per component class."""
        history = self.hospital.demand_history
        alpha = settings.demand_ewma_alpha
        weights = [alpha * (1 - alpha) ** index for index in range(len(history))]  # index 0 = newest
        total_weight = sum(weights) or 1.0
        out: dict[str, float] = {}
        series: "defaultdict[str, list[float]]" = defaultdict(list)
        for day in reversed(history):  # newest first
            for group, value in day.red_cells_by_group.items():
                series[f"RED_CELLS:{group}"].append(float(value))
            for cls, value in day.by_component_class.items():
                series[cls].append(float(value))
        for key, values in series.items():
            out[key] = sum(value * weight for value, weight in zip(values, weights)) / total_weight
        return out

    def demand_for(self, par: ParLevel) -> float:
        if par.abo is not None and par.rh_d is not None:
            key = f"{par.component_class.value}:{par.abo}_{par.rh_d}"
        else:
            key = par.component_class.value
        return max(self._demand.get(key, par.mean_daily_issues), 0.05)

    # -------------------------------------------------------------- inventory
    def issuable(self, unit: BloodUnit, now: datetime) -> bool:
        if unit.status is not UnitStatus.AVAILABLE:
            return False
        if has_open_excursion(unit):
            return False
        return effective_expiry(unit)[0] > now

    def par_key(self, unit: BloodUnit) -> str:
        if unit.component_class is ComponentClass.RED_CELLS:
            return f"RED_CELLS:{unit.abo}_{unit.rh_d}"
        return unit.component_class.value

    def outdate_risk_ids(self, now: datetime) -> set[str]:
        """FEFO projection: unit number i of a group outdates if cumulative demand to its own
        expiry cannot absorb it (i > daily demand x days to expiry)."""
        groups: "defaultdict[str, list]" = defaultdict(list)
        for unit in self.units.values():
            if self.issuable(unit, now):
                expiry = effective_expiry(unit)[0]
                groups[self.par_key(unit)].append((expiry, unit.unit_id))
        demand = {}
        for par in self.hospital.par_levels:
            if par.abo is not None and par.rh_d is not None:
                demand[f"{par.component_class.value}:{par.abo}_{par.rh_d}"] = self.demand_for(par)
            else:
                demand[par.component_class.value] = self.demand_for(par)
        at_risk: set[str] = set()
        for key, rows in groups.items():
            rate = demand.get(key, 0.05)
            for rank, (expiry, unit_id) in enumerate(sorted(rows), start=1):
                days = max((expiry - now).total_seconds() / 86400.0, 0.0)
                if rank > rate * days:
                    at_risk.add(unit_id)
        return at_risk


def group_picture(bank: BloodBank, now: datetime, at_risk: set[str]) -> list[dict[str, Any]]:
    """Per par-level supply status: issuable level, days of supply, outdate risk, suggested order."""
    counts: "defaultdict[str, int]" = defaultdict(int)
    expiring_soon: "defaultdict[str, int]" = defaultdict(int)
    risk_counts: "defaultdict[str, int]" = defaultdict(int)
    risk_value: "defaultdict[str, Decimal]" = defaultdict(lambda: Decimal("0"))
    lead_hours = bank.hospital.supplier.routine_lead_time_hours
    lead_days = lead_hours / 24.0
    expiring_in_lead: "defaultdict[str, int]" = defaultdict(int)
    for unit in bank.units.values():
        if not bank.issuable(unit, now):
            continue
        key = bank.par_key(unit)
        counts[key] += 1
        hours = (effective_expiry(unit)[0] - now).total_seconds() / 3600.0
        if hours <= settings.expiry_warning_hours:
            expiring_soon[key] += 1
        if hours <= lead_hours:
            expiring_in_lead[key] += 1
        if unit.unit_id in at_risk:
            risk_counts[key] += 1
            risk_value[key] += unit.unit_cost
    rows: list[dict[str, Any]] = []
    for par in bank.hospital.par_levels:
        key = f"{par.component_class.value}:{par.abo}_{par.rh_d}" if par.abo else par.component_class.value
        level = counts.get(key, 0)
        rate = bank.demand_for(par)
        dos = round(level / rate, 2)
        if level <= par.critical_units or dos <= settings.critical_days_of_supply:
            status = SupplyStatus.CRITICAL
        elif level < par.par_units:
            status = SupplyStatus.LOW
        elif dos > settings.surplus_days_of_supply:
            status = SupplyStatus.SURPLUS
        else:
            status = SupplyStatus.ADEQUATE
        target = par.par_units + rate * lead_days
        projected = level - rate * lead_days - expiring_in_lead.get(key, 0)
        suggested = max(0, math.ceil(target - projected))
        rationale = "ORDER_UP_TO_PAR_PLUS_LEAD_TIME_DEMAND"
        if status is SupplyStatus.SURPLUS:
            suggested, rationale = 0, "OVER_PAR_NO_ORDER"
        elif suggested == 0:
            rationale = "AT_OR_ABOVE_TARGET"
        elif suggested < bank.hospital.supplier.minimum_order_units:
            suggested = bank.hospital.supplier.minimum_order_units
            rationale = "RAISED_TO_SUPPLIER_MINIMUM"
        rows.append({
            "component_class": par.component_class.value,
            "abo": par.abo, "rh_d": par.rh_d,
            "group": f"{par.abo}_{par.rh_d}" if par.abo else par.component_class.value,
            "issuable_units": level,
            "par_units": par.par_units,
            "critical_units": par.critical_units,
            "forecast_daily_demand": round(rate, 2),
            "days_of_supply": dos,
            "supply_status": status.value,
            "expiring_within_window": expiring_soon.get(key, 0),
            "outdate_risk_units": risk_counts.get(key, 0),
            "outdate_risk_value": str(money(risk_value.get(key, Decimal("0")))),
            "suggested_order_units": suggested,
            "order_rationale": rationale,
        })
    return rows


# =========================================================================== #
# Order filling                                                               #
# =========================================================================== #
def crossmatch_plan(patient: Patient, component_class: ComponentClass, order_type: OrderType,
                    now: datetime) -> CrossmatchEligibility:
    """Electronic versus serologic crossmatch eligibility (AABB Standards 5.16, 5.14)."""
    blocking: list[str] = []
    if patient.antibody_screen == "POSITIVE":
        blocking.append("ANTIBODY_SCREEN_POSITIVE")
    if any(clinically_significant(antibody) for antibody in patient.alloantibodies):
        blocking.append("HISTORY_OF_CLINICALLY_SIGNIFICANT_ANTIBODY")
    if patient.abo_determinations < 2:
        blocking.append("FEWER_THAN_TWO_ABO_DETERMINATIONS")
    if not patient.abo_determinations_concordant:
        blocking.append("ABO_DETERMINATIONS_DISCORDANT")
    electronic = not blocking
    serologic_needed = any(code in blocking for code in
                           ("ANTIBODY_SCREEN_POSITIVE", "HISTORY_OF_CLINICALLY_SIGNIFICANT_ANTIBODY",
                            "ABO_DETERMINATIONS_DISCORDANT"))
    if order_type is not OrderType.ROUTINE:
        method = CrossmatchMethod.UNCROSSMATCHED_EMERGENCY_RELEASE
    elif component_class is not ComponentClass.RED_CELLS:
        method = CrossmatchMethod.NOT_REQUIRED
    elif electronic:
        method = CrossmatchMethod.ELECTRONIC
    elif serologic_needed:
        method = CrossmatchMethod.SEROLOGIC_AHG
    else:
        method = CrossmatchMethod.IMMEDIATE_SPIN
    validity = (settings.sample_validity_hours_recent_exposure if patient.transfused_or_pregnant_last_3_months
                else settings.sample_validity_hours_default)
    valid_until = patient.sample_collected_utc + timedelta(hours=validity)
    return CrossmatchEligibility(
        method=method, electronic_eligible=electronic, blocking_reasons=blocking,
        estimated_turnaround_minutes=TURNAROUND_MINUTES[method],
        sample_collected_utc=patient.sample_collected_utc, sample_valid_until_utc=valid_until,
        sample_valid=valid_until > now, sample_validity_hours=validity)


def resolve_needs(bank: BloodBank, req: CrossmatchRequest, patient: Patient) -> tuple:
    """Work out what has to be filled: (needs, indication, pack)."""
    if req.order_type is OrderType.MTP:
        pack = bank.packs.get(req.mtp_pack_id or "")
        if pack is None:
            raise api_error(404, "MTP_PACK_NOT_FOUND", "Unknown massive transfusion protocol pack.",
                            {"known_packs": sorted(bank.packs)})
        needs = [(ComponentClass.RED_CELLS, pack.red_cells), (ComponentClass.PLASMA, pack.plasma),
                 (ComponentClass.PLATELETS, pack.apheresis_platelets),
                 (ComponentClass.CRYOPRECIPITATE, pack.cryoprecipitate_pools)]
        return [(cls, number) for cls, number in needs if number > 0], (req.indication or "MASSIVE_HAEMORRHAGE"), pack
    component = req.component_class or patient.clinical_order.component_class
    if req.order_type is OrderType.EMERGENCY_RELEASE:
        component = ComponentClass.RED_CELLS
    units = req.units_requested if req.units_requested is not None else patient.clinical_order.units
    indication = req.indication or patient.clinical_order.indication
    return [(component, units)], indication, None


def fill_order(bank: BloodBank, req: CrossmatchRequest, patient: Patient, now: datetime) -> CrossmatchResponse:
    needs, indication, pack = resolve_needs(bank, req, patient)
    total_requested = sum(number for _, number in needs)
    if total_requested > settings.max_units_per_order:
        raise api_error(413, "TOO_MANY_UNITS", f"At most {settings.max_units_per_order} units per order.",
                        {"requested": total_requested})
    emergency = req.order_type is not OrderType.ROUTINE and req.emergency_attestation is not None

    primary = needs[0][0]
    crossmatch = crossmatch_plan(patient, primary, req.order_type, now)
    if not crossmatch.sample_valid and req.order_type is OrderType.ROUTINE \
            and primary is ComponentClass.RED_CELLS:
        raise api_error(422, "SAMPLE_EXPIRED",
                        "The pretransfusion specimen is no longer valid for crossmatch.",
                        {"sample_collected_utc": crossmatch.sample_collected_utc.isoformat(),
                         "valid_until_utc": crossmatch.sample_valid_until_utc.isoformat(),
                         "validity_hours": crossmatch.sample_validity_hours,
                         "rule": "AABB Standards 5.14.3: a sample from a patient transfused or pregnant in "
                                 "the preceding three months must be drawn within three days of transfusion"})

    # Maximum surgical blood order schedule.
    msbos_check: MsbosCheck | None = None
    procedure = req.procedure or (patient.clinical_order.procedure if req.component_class is None else None)
    if procedure:
        entry = bank.msbos.get(procedure)
        if entry is None:
            raise api_error(404, "PROCEDURE_NOT_FOUND", "Procedure is not in the blood order schedule.",
                            {"procedure": procedure, "known_procedures": sorted(bank.msbos)[:25]})
        red_cell_units = sum(number for cls, number in needs if cls is ComponentClass.RED_CELLS)
        exceeded = red_cell_units > entry.red_cells_units
        msbos_check = MsbosCheck(procedure=procedure, schedule_units=entry.red_cells_units,
                                 type_and_screen_only=entry.type_and_screen_only,
                                 units_requested=red_cell_units, exceeded=exceeded,
                                 override_reason=req.msbos_override_reason)
        if exceeded and not req.msbos_override_reason and req.order_type is OrderType.ROUTINE:
            raise api_error(422, "MSBOS_EXCEEDED",
                            "The request exceeds the maximum surgical blood order schedule.",
                            {"procedure": procedure, "schedule_units": entry.red_cells_units,
                             "type_and_screen_only": entry.type_and_screen_only,
                             "requested": red_cell_units,
                             "remedy": "supply msbos_override_reason or reduce the request"})

    all_requirements: "OrderedDict[str, AppliedRequirement]" = OrderedDict()
    warnings: list[str] = []
    antigens_all: list[str] = []
    selected: list[SelectedUnit] = []
    rejected: list[RejectedUnit] = []
    rejection_counts: "defaultdict[str, int]" = defaultdict(int)
    fills: list[Fill] = []
    remedies: list[ShortfallRemedy] = []
    substitutions: list[str] = []
    approval_reasons: list[str] = []
    rank = 0

    for component_class, number in needs:
        requirements, antigens, max_age, derived_warnings = derive_requirements(
            patient, indication, component_class, req.order_type)
        for item in requirements:
            all_requirements.setdefault(f"{component_class.value}:{item.requirement.value}", item)
        for message in derived_warnings:
            if message not in warnings:
                warnings.append(message)
        for antigen in antigens:
            if antigen not in antigens_all:
                antigens_all.append(antigen)
        ctx = SelectionContext(
            now=now, component_class=component_class, order_type=req.order_type,
            requirements=[item.requirement for item in requirements], antigens_to_avoid=antigens,
            allow_abo_substitution=req.allow_abo_substitution or emergency,
            required_by_utc=req.required_by_utc,
            neonate=patient.age_days is not None and patient.age_days <= settings.neonatal_age_days,
            max_unit_age_days=max_age, emergency=emergency)
        eligible: list = []
        for unit in bank.units.values():
            if unit.component_class is not component_class:
                continue
            decision = screen_unit(unit, patient, ctx)
            if decision["eligible"]:
                eligible.append((decision["tier"], decision["expiry"], unit.unit_id, unit, decision))
            else:
                code, message = decision["rejections"][0]
                rejection_counts[code] += 1
                if len(rejected) < settings.max_rejected_detail:
                    rejected.append(RejectedUnit(unit_id=unit.unit_id, component_class=unit.component_class,
                                                 abo=unit.abo, rh_d=unit.rh_d, reason_code=code,
                                                 reason=message))
        eligible.sort(key=lambda row: (row[0], row[1], row[2]))
        taken = eligible[:number]
        for tier, expiry, unit_id, unit, decision in taken:
            rank += 1
            expiry_rule = decision["expiry_rule"]
            selected.append(SelectedUnit(
                unit_id=unit_id, din=unit.din, component=unit.component, component_class=unit.component_class,
                abo=unit.abo, rh_d=unit.rh_d, effective_expiry_utc=expiry, expiry_rule=expiry_rule,
                days_to_expiry=round((expiry - now).total_seconds() / 86400.0, 2),
                unit_age_days=round(unit_age_days(unit, now), 2), selection_rank=rank, allocation_tier=tier,
                reasons=decision["reasons"], substitution=bool(decision["substitutions"]),
                substitution_notes=decision["substitutions"], warnings=decision["warnings"],
                unit_cost=unit.unit_cost))
            for note in decision["substitutions"]:
                if note not in substitutions:
                    substitutions.append(note)
            for message in decision["warnings"]:
                if message not in warnings:
                    warnings.append(message)
        fills.append(Fill(component_class=component_class, units_requested=number, units_selected=len(taken),
                          shortfall=number - len(taken), compatible_pool=len(eligible)))
        if number > len(taken):
            # Irradiation and washing are in-house manufacturing steps, so a shortfall caused only
            # by those attributes is a work order rather than a genuine inventory gap.
            manipulable = [item for item in (Requirement.IRRADIATED, Requirement.WASHED)
                           if item in ctx.requirements]
            if manipulable:
                relaxed = ctx.model_copy(update={
                    "requirements": [item for item in ctx.requirements if item not in manipulable]})
                chosen = {unit.unit_id for unit in selected}
                extra = sum(1 for unit in bank.units.values()
                            if unit.component_class is component_class and unit.unit_id not in chosen
                            and screen_unit(unit, patient, relaxed)["eligible"])
                if extra:
                    actions = []
                    if Requirement.IRRADIATED in manipulable:
                        actions.append("IRRADIATE_ON_SITE_25_GY")
                    if Requirement.WASHED in manipulable:
                        actions.append("WASH_ON_SITE")
                    remedies.append(ShortfallRemedy(
                        component_class=component_class, shortfall=number - len(taken),
                        units_after_manipulation=extra, actions=actions,
                        note="Units are otherwise compatible. Irradiation to 25 Gy resets a red cell "
                             "expiry to 28 days from irradiation (or the original expiry, whichever is "
                             "sooner); washing is an open system and leaves a 24-hour expiry."))

    if substitutions:
        approval_reasons.append("ABO_OR_RHD_SUBSTITUTION_REQUIRES_BLOOD_BANK_APPROVAL")
    if any(fill.shortfall > 0 for fill in fills):
        approval_reasons.append("SHORTFALL_REQUIRES_BLOOD_BANK_REVIEW")
    if msbos_check is not None and msbos_check.exceeded:
        approval_reasons.append("MSBOS_OVERRIDE_REQUIRES_BLOOD_BANK_APPROVAL")
    if req.order_type is OrderType.EMERGENCY_RELEASE:
        approval_reasons.append("EMERGENCY_RELEASE_REQUIRES_RETROSPECTIVE_CROSSMATCH_AND_SIGN_OFF")
    if crossmatch.method is CrossmatchMethod.UNCROSSMATCHED_EMERGENCY_RELEASE:
        warnings.append("UNCROSSMATCHED_UNITS_ISSUED: complete the crossmatch retrospectively and record the "
                        "physician attestation (FDA 21 CFR 606.151(e))")
    if req.required_by_utc is not None:
        ready_at = now + timedelta(minutes=crossmatch.estimated_turnaround_minutes)
        if ready_at > req.required_by_utc:
            warnings.append(f"TURNAROUND_EXCEEDS_REQUIRED_BY: {crossmatch.method.value} needs about "
                            f"{crossmatch.estimated_turnaround_minutes} minutes; consider emergency release")
    total_selected = len(selected)
    reservation_expiry = now + timedelta(hours=settings.reservation_hours)
    return CrossmatchResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=False,
        decided_at_utc=now, patient_id=patient.patient_id,
        patient_group=f"{patient.abo}_{patient.rh_d}", order_type=req.order_type, indication=indication,
        crossmatch=crossmatch, requirements_applied=list(all_requirements.values()),
        antigens_to_avoid=sorted(antigens_all), fills=fills, selected_units=selected,
        rejected_units=rejected, rejection_counts=dict(sorted(rejection_counts.items())),
        total_requested=total_requested, total_selected=total_selected,
        total_shortfall=total_requested - total_selected, substitutions=substitutions,
        requires_blood_bank_approval=bool(approval_reasons), approval_reasons=approval_reasons,
        shortfall_remedies=remedies, msbos=msbos_check, mtp_pack=pack,
        emergency_release=req.order_type is OrderType.EMERGENCY_RELEASE,
        reservation_expires_utc=reservation_expiry if req.mode == "COMMIT" else None,
        total_cost=money(sum((unit.unit_cost for unit in selected), Decimal("0"))), warnings=warnings)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    bank: BloodBank
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    hospital = Hospital.model_validate(raw["hospital"])
    state.bank = BloodBank(parse_rows(BloodUnit, raw, "units"), parse_rows(Patient, raw, "patients"),
                           hospital, raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d units, %d patients, %d par levels", len(state.bank.units),
                len(state.bank.patients), len(hospital.par_levels))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    now = utcnow()
    available = sum(1 for unit in state.bank.units.values() if state.bank.issuable(unit, now))
    return {"status": "ok", "version": settings.app_version, "units": len(state.bank.units),
            "issuable_units": available, "patients": len(state.bank.patients),
            "as_of_utc": state.bank.as_of_dt.isoformat(),
            "data_age_seconds": int((now - state.bank.as_of_dt).total_seconds()),
            "reservations": len(state.bank.reservations),
            "uptime_seconds": int((now - state.started_at).total_seconds())}


@app.get("/api/v1/inventory/units", response_model=UnitPage, tags=["inventory"])
def inventory_units(
    _: Annotated[str, Depends(require_api_key)],
    component_class: Annotated[list[ComponentClass] | None, Query()] = None,
    component: Annotated[list[str] | None, Query()] = None,
    abo: Annotated[list[Literal["A", "B", "AB", "O"]] | None, Query()] = None,
    rh_d: Annotated[Literal["POS", "NEG"] | None, Query()] = None,
    status: Annotated[list[UnitStatus] | None, Query()] = None,
    storage_site: Annotated[str | None, Query(max_length=40)] = None,
    antigen_negative: Annotated[list[str] | None, Query(description="Units negative for every listed antigen")] = None,
    cmv_negative: Annotated[bool | None, Query()] = None,
    irradiated: Annotated[bool | None, Query()] = None,
    leucocyte_reduced: Annotated[bool | None, Query()] = None,
    washed: Annotated[bool | None, Query()] = None,
    haemoglobin_s_negative: Annotated[bool | None, Query()] = None,
    issuable_only: Annotated[bool, Query()] = False,
    expiring_within_hours: Annotated[float | None, Query(gt=0, le=10000)] = None,
    min_days_to_expiry: Annotated[float | None, Query(ge=-400, le=400)] = None,
    sort_by: Annotated[Literal["expiry", "collected", "unit_age", "group", "cost", "unit_id"], Query()] = "expiry",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "asc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> UnitPage:
    now = utcnow()
    if antigen_negative:
        unknown = [antigen for antigen in antigen_negative if antigen not in ANTIGENS]
        if unknown:
            raise api_error(422, "UNKNOWN_ANTIGEN", "Unknown antigen in antigen_negative.",
                            {"unknown": unknown, "supported": ANTIGENS})
    classes = set(component_class) if component_class else None
    components = {value.upper() for value in component} if component else None
    abos = set(abo) if abo else None
    statuses = set(status) if status else None
    bank = state.bank
    with bank.lock:
        at_risk = bank.outdate_risk_ids(now)
        rows: list[UnitView] = []
        for unit in bank.units.values():
            if classes and unit.component_class not in classes:
                continue
            if components and unit.component.upper() not in components:
                continue
            if abos and unit.abo not in abos:
                continue
            if rh_d and unit.rh_d != rh_d:
                continue
            if statuses and unit.status not in statuses:
                continue
            if storage_site and unit.storage_site.upper() != storage_site.upper():
                continue
            if antigen_negative and any(unit.phenotype.get(antigen, False) for antigen in antigen_negative):
                continue
            if cmv_negative is not None and unit.cmv_negative != cmv_negative:
                continue
            if irradiated is not None and unit.irradiated != irradiated:
                continue
            if leucocyte_reduced is not None and unit.leucocyte_reduced != leucocyte_reduced:
                continue
            if washed is not None and unit.washed != washed:
                continue
            if haemoglobin_s_negative is not None and \
                    (unit.haemoglobin_s_status == "NEGATIVE") != haemoglobin_s_negative:
                continue
            expiry, rule = effective_expiry(unit)
            hours = (expiry - now).total_seconds() / 3600.0
            usable = bank.issuable(unit, now)
            if issuable_only and not usable:
                continue
            if expiring_within_hours is not None and hours > expiring_within_hours:
                continue
            if min_days_to_expiry is not None and hours / 24.0 < min_days_to_expiry:
                continue
            rows.append(UnitView(
                unit_id=unit.unit_id, din=unit.din, component=unit.component,
                component_class=unit.component_class, isbt_product_code=unit.isbt_product_code,
                abo=unit.abo, rh_d=unit.rh_d, group=f"{unit.abo}_{unit.rh_d}", phenotype=unit.phenotype,
                cmv_negative=unit.cmv_negative, irradiated=unit.irradiated,
                leucocyte_reduced=unit.leucocyte_reduced, washed=unit.washed,
                pathogen_reduced=unit.pathogen_reduced, haemoglobin_s_status=unit.haemoglobin_s_status,
                collection_datetime_utc=unit.collection_datetime_utc,
                labeled_expiry_utc=unit.labeled_expiry_utc, effective_expiry_utc=expiry, expiry_rule=rule,
                unit_age_days=round(unit_age_days(unit, now), 2), hours_to_expiry=round(hours, 2),
                days_to_expiry=round(hours / 24.0, 2), expired=expiry <= now,
                expiring_within_window=0 < hours <= settings.expiry_warning_hours, issuable=usable,
                outdate_risk=unit.unit_id in at_risk, status=unit.status, storage_site=unit.storage_site,
                storage_device=unit.storage_device, storage_temp_c=unit.storage_temp_c,
                open_temperature_excursion=has_open_excursion(unit),
                reserved_for_patient_id=unit.reserved_for_patient_id,
                reserved_until_utc=unit.reserved_until_utc,
                autologous_for_patient_id=unit.autologous_for_patient_id,
                directed_for_patient_id=unit.directed_for_patient_id, volume_ml=unit.volume_ml,
                unit_cost=unit.unit_cost))
        groups = group_picture(bank, now, at_risk)
    keys = {"expiry": lambda row: (row.effective_expiry_utc, row.unit_id),
            "collected": lambda row: (row.collection_datetime_utc, row.unit_id),
            "unit_age": lambda row: (-row.unit_age_days, row.unit_id),
            "group": lambda row: (row.component_class.value, row.group, row.effective_expiry_utc),
            "cost": lambda row: (row.unit_cost, row.unit_id),
            "unit_id": lambda row: row.unit_id}
    rows.sort(key=keys[sort_by], reverse=sort_dir == "desc")
    window, meta = paginate(rows, page, page_size)

    red_cell_rows = [row for row in groups if row["component_class"] == "RED_CELLS"]
    o_neg = next((row for row in red_cell_rows if row["group"] == "O_NEG"), None)
    red_cell_total = sum(row["issuable_units"] for row in red_cell_rows)
    alerts = [row for row in groups if row["supply_status"] in ("CRITICAL", "LOW")]
    order_lines = [{"component_class": row["component_class"], "abo": row["abo"], "rh_d": row["rh_d"],
                    "units": row["suggested_order_units"], "rationale": row["order_rationale"],
                    "supply_status": row["supply_status"]}
                   for row in groups if row["suggested_order_units"] > 0]
    supplier = bank.hospital.supplier
    urgent = any(row["supply_status"] == "CRITICAL" for row in groups)
    lead = supplier.urgent_lead_time_hours if urgent else supplier.routine_lead_time_hours
    filtered_classes: "defaultdict[str, int]" = defaultdict(int)
    for row in rows:
        filtered_classes[row.component_class.value] += 1
    summary = {
        "filtered": {
            "units": len(rows),
            "issuable_units": sum(1 for row in rows if row.issuable),
            "by_component_class": dict(sorted(filtered_classes.items())),
            "expiring_within_window": sum(1 for row in rows if row.expiring_within_window),
            "expired": sum(1 for row in rows if row.expired),
            "outdate_risk_units": sum(1 for row in rows if row.outdate_risk),
            "value": str(money(sum((row.unit_cost for row in rows), Decimal("0")))),
        },
        "expiry_warning_hours": settings.expiry_warning_hours,
        "inventory": {
            "units": len(bank.units),
            "issuable_units": sum(row["issuable_units"] for row in groups),
            "red_cells_issuable": red_cell_total,
            "groups": groups,
            "outdate_risk_units": sum(row["outdate_risk_units"] for row in groups),
            "outdate_risk_value": str(money(sum((Decimal(row["outdate_risk_value"]) for row in groups),
                                                Decimal("0")))),
            "expiring_within_window": sum(row["expiring_within_window"] for row in groups),
        },
        "o_negative": {
            "issuable_units": o_neg["issuable_units"] if o_neg else 0,
            "par_units": o_neg["par_units"] if o_neg else 0,
            "critical_units": o_neg["critical_units"] if o_neg else 0,
            "days_of_supply": o_neg["days_of_supply"] if o_neg else None,
            "supply_status": o_neg["supply_status"] if o_neg else "UNKNOWN",
            "share_of_red_cells": round((o_neg["issuable_units"] / red_cell_total), 4)
            if o_neg and red_cell_total else 0.0,
            "target_share": settings.o_negative_target_fraction,
        },
        "shortage_alerts": [{"component_class": row["component_class"], "group": row["group"],
                             "issuable_units": row["issuable_units"], "par_units": row["par_units"],
                             "critical_units": row["critical_units"],
                             "days_of_supply": row["days_of_supply"], "severity": row["supply_status"]}
                            for row in alerts],
        "suggested_order": {
            "supplier_id": supplier.supplier_id, "supplier_name": supplier.name,
            "priority": "URGENT" if urgent else "ROUTINE", "lead_time_hours": lead,
            "expected_delivery_utc": (now + timedelta(hours=lead)).isoformat(),
            "lines": order_lines, "total_units": sum(line["units"] for line in order_lines),
        },
    }
    return UnitPage(as_of_utc=now, data=window, pagination=meta, summary=summary)


@app.post("/api/v1/orders/crossmatch", response_model=CrossmatchResponse, tags=["orders"])
def crossmatch_order(req: CrossmatchRequest, actor: Annotated[str, Depends(require_api_key)]) -> CrossmatchResponse:
    key = str(req.request_id)
    fingerprint = hashlib.sha256(
        req.model_dump_json(exclude={"request_id"}).encode("utf-8")).hexdigest()
    cached = state.idempotency.get(key)
    if cached is not None:
        if cached["fingerprint"] != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": key})
        return cached["response"].model_copy(update={"idempotent_replay": True})

    bank = state.bank
    now = utcnow()
    patient = bank.patients.get(req.patient_id)
    if patient is None:
        raise api_error(404, "PATIENT_NOT_FOUND", "Unknown patient id.", {"patient_id": req.patient_id})

    with bank.lock:
        if req.mode == "COMMIT":
            needs, _, _ = resolve_needs(bank, req, patient)
            order_key = "|".join([patient.patient_id, req.order_type.value] +
                                 [f"{cls.value}:{number}" for cls, number in needs])
            existing_id = bank.order_keys.get(order_key)
            existing = bank.reservations.get(existing_id or "")
            if existing is not None and existing.expires_utc > now and not req.allow_duplicate_order:
                raise api_error(409, "DUPLICATE_ACTIVE_ORDER",
                                "An identical order for this patient already holds units.",
                                {"existing_request_id": existing.request_id,
                                 "unit_ids": existing.unit_ids,
                                 "expires_utc": existing.expires_utc.isoformat(),
                                 "remedy": "set allow_duplicate_order=true to hold a second set of units"})
        response = fill_order(bank, req, patient, now)
        if req.mode == "COMMIT":
            unit_ids = [unit.unit_id for unit in response.selected_units]
            stale = [unit_id for unit_id in unit_ids
                     if bank.units[unit_id].status is UnitStatus.RESERVED
                     and bank.units[unit_id].reserved_for_patient_id != patient.patient_id]
            if stale:
                raise api_error(409, "UNITS_UNAVAILABLE_AT_COMMIT",
                                "Selected units were reserved by another order; retry the request.",
                                {"unit_ids": stale})
            expires = now + timedelta(hours=settings.reservation_hours)
            for unit_id in unit_ids:
                unit = bank.units[unit_id]
                bank.units[unit_id] = unit.model_copy(update={
                    "status": UnitStatus.RESERVED, "reserved_for_patient_id": patient.patient_id,
                    "reserved_until_utc": expires})
            reservation = Reservation(request_id=str(req.request_id), patient_id=patient.patient_id,
                                      unit_ids=unit_ids, created_utc=now, expires_utc=expires,
                                      order_type=req.order_type,
                                      requires_approval=response.requires_blood_bank_approval)
            bank.reservations[str(req.request_id)] = reservation
            needs, _, _ = resolve_needs(bank, req, patient)
            order_key = "|".join([patient.patient_id, req.order_type.value] +
                                 [f"{cls.value}:{number}" for cls, number in needs])
            bank.order_keys[order_key] = str(req.request_id)
            response = response.model_copy(update={"committed": True, "reservation_expires_utc": expires})
    state.idempotency.put(key, {"fingerprint": fingerprint, "response": response})
    logger.info("crossmatch %s patient=%s group=%s type=%s method=%s requested=%d selected=%d "
                "shortfall=%d substitutions=%d approval=%s mode=%s actor=%s", req.request_id,
                patient.patient_id, response.patient_group, req.order_type.value,
                response.crossmatch.method.value, response.total_requested, response.total_selected,
                response.total_shortfall, len(response.substitutions),
                response.requires_blood_bank_approval, req.mode, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
