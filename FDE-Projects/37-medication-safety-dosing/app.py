"""
app.py -- Medication Safety: Renal Dosing & Interaction Screening
=================================================================

FastAPI + Pydantic v2 prescribing-safety engine for inpatient pharmacy. It
screens a new prescription order against the patient it is written for and
produces the pharmacist's alert worklist for the whole ward.

* **Renal function.** Creatinine clearance by Cockcroft-Gault (1976) using the
  weight the obesity rules select -- actual body weight below ideal, Devine
  (1974) ideal body weight within 25 per cent of ideal, and adjusted body
  weight ``IBW + 0.4 * (ABW - IBW)`` above it -- and glomerular filtration by
  the race-free CKD-EPI 2021 creatinine equation, reported both indexed to
  1.73 m^2 and de-indexed to the patient's own body surface area (Du Bois and
  Du Bois 1916, cross-checked against Mosteller 1987). Children are assessed
  with the bedside Schwartz (2009) equation instead, because neither
  Cockcroft-Gault nor CKD-EPI is validated below 18 years. Each drug declares
  which estimate its labelling uses, and the service states which one it
  applied.
* **Dose.** The drug's renal bands give a dose reduction, an interval
  extension or a contraindication below a threshold; the dialysis rule adds
  the post-haemodialysis supplemental dose or the continuous renal replacement
  fraction. Maximum daily dose, weight-based paediatric dosing with a hard
  ceiling at the adult maximum, and dose snapping to an available strength are
  all enforced, so a recommended regimen can never exceed its own ceiling.
* **Interactions and cumulative burdens.** Every pairwise interaction against
  the current medication list with mechanism, severity, onset, documentation
  quality and management; duplicate therapy within a class; the allergy list
  with cross-reactivity, separating a true IgE-mediated reaction from an
  intolerance; and the burdens that only appear when a regimen is read as a
  whole -- a QT risk score adapted from Tisdale et al. (2013), cumulative
  serotonergic load, the Anticholinergic Cognitive Burden scale and
  nephrotoxic stacking including the renin-angiotensin, diuretic and
  anti-inflammatory "triple whammy".
* **Decision.** ALLOW, ALLOW_WITH_MONITORING, MODIFY_DOSE with a specific dose
  and interval, PHARMACIST_REVIEW or BLOCK, each alert carrying its evidence,
  plus a monitoring plan naming what to measure and when.

This is a prototype on synthetic data with a fictional formulary and a
fictional interaction table. It is not a clinical decision support system and
must never be used for patient care.

Endpoints
---------
GET  /api/v1/patients/alerts         Pharmacist worklist: renal function and alerts per patient.
POST /api/v1/prescriptions/check     Screen one new order; DRY_RUN or COMMIT.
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
from datetime import date, datetime, timezone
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
DEV_API_KEY = "dev-rxsafe-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``RXSAFE_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="RXSAFE_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set RXSAFE_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Medication Safety: Renal Dosing & Interaction Screening"
    dataset_path: Path = BASE_DIR / "patient_prescriptions.json"
    paediatric_age_years: float = Field(default=18.0, gt=0, le=21)
    stale_creatinine_hours: float = Field(default=72.0, gt=1, le=720)
    qt_moderate_score: int = Field(default=7, ge=1, le=21)
    qt_high_score: int = Field(default=11, ge=1, le=21)
    serotonin_alert_score: int = Field(default=3, ge=1, le=12)
    serotonin_major_score: int = Field(default=5, ge=1, le=12)
    anticholinergic_alert_score: int = Field(default=3, ge=1, le=12)
    anticholinergic_major_score: int = Field(default=5, ge=1, le=12)
    nephrotoxin_alert_count: int = Field(default=2, ge=1, le=10)
    nephrotoxin_major_count: int = Field(default=3, ge=1, le=10)
    paediatric_dose_tolerance: float = Field(default=1.25, ge=1.0, le=3.0)
    pre_dialysis_window_hours: float = Field(default=4.0, gt=0, le=24)
    haemodialysis_assumed_clearance_ml_min: float = Field(default=5.0, gt=0, le=60)
    peritoneal_assumed_clearance_ml_min: float = Field(default=5.0, gt=0, le=60)
    crrt_assumed_clearance_ml_min: float = Field(default=25.0, gt=0, le=80)
    hyperkalaemia_mmol_l: float = Field(default=5.0, gt=3, le=8)
    low_albumin_g_dl: float = Field(default=3.0, gt=1, le=5)
    elderly_age_years: float = Field(default=65.0, gt=18, le=100)
    alert_burden_threshold: int = Field(default=5, ge=1, le=50)
    max_regimen_size: int = Field(default=40, ge=1, le=200)


settings = Settings()
logger = configure_logging("rxsafe")
TOL = 1e-9
SEVERITY_RANK = {"MINOR": 1, "MODERATE": 2, "MAJOR": 3, "CONTRAINDICATED": 4}
DECISION_RANK = {"ALLOW": 0, "ALLOW_WITH_MONITORING": 1, "MODIFY_DOSE": 2, "PHARMACIST_REVIEW": 3, "BLOCK": 4}
SEVERE_IMMUNE_REACTIONS = {"ANAPHYLAXIS", "ANGIOEDEMA", "SJS_TEN"}
INTOLERANCE_REACTIONS = {"GI_INTOLERANCE", "HEADACHE"}


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class RenalBand(StrictModel):
    min_clearance_ml_min: float = Field(ge=0)
    action: Literal["NO_CHANGE", "DOSE_REDUCTION", "INTERVAL_EXTENSION", "CONTRAINDICATED"]
    dose_fraction: float = Field(ge=0, le=1)
    interval_multiplier: float = Field(gt=0, le=8)
    note: str


class DialysisRule(StrictModel):
    dialysable: bool
    supplemental_fraction: float = Field(ge=0, le=1)
    crrt_dose_fraction: float = Field(gt=0, le=1)
    hd_timing: Literal["AFTER_SESSION", "ANY"]
    note: str


class AdultDose(StrictModel):
    usual_dose_mg: float = Field(gt=0)
    min_dose_mg: float = Field(gt=0)
    max_dose_mg: float = Field(gt=0)
    frequency_per_day: int = Field(ge=1, le=8)
    interval_hours: float = Field(gt=0, le=72)


class PaediatricDose(StrictModel):
    mg_per_kg_per_dose: float = Field(gt=0)
    doses_per_day: int = Field(ge=1, le=8)
    max_dose_mg: float = Field(gt=0)
    min_age_years: float = Field(ge=0)


class Drug(StrictModel):
    drug_id: str = Field(pattern=r"^DRG-\d{3}$")
    generic_name: str
    drug_class: str
    routes: list[str] = Field(min_length=1)
    strengths_mg: list[float] = Field(min_length=1)
    renally_cleared: bool
    hepatically_cleared: bool
    fraction_excreted_unchanged: float = Field(ge=0, le=1)
    renal_dose_basis: Literal["CRCL", "EGFR_ABSOLUTE"]
    adult_dose: AdultDose
    max_daily_dose_mg: float = Field(gt=0)
    paediatric: PaediatricDose | None
    narrow_therapeutic_index: bool
    qt_risk_tier: Literal["NONE", "CONDITIONAL", "POSSIBLE", "KNOWN"]
    serotonergic_activity: int = Field(ge=0, le=3)
    anticholinergic_burden: int = Field(ge=0, le=3)
    nephrotoxic: bool
    protein_bound_fraction: float = Field(ge=0, le=1)
    pregnancy: Literal["COMPATIBLE", "CAUTION", "CONTRAINDICATED"]
    lactation: Literal["COMPATIBLE", "CAUTION", "CONTRAINDICATED"]
    allergen_group: str | None
    renal_rule_set: str
    renal_bands: list[RenalBand] = Field(min_length=1)
    dialysis: DialysisRule
    tags: list[str]

    @property
    def dose_step_mg(self) -> float:
        return min(self.strengths_mg)


class Interaction(StrictModel):
    interaction_id: str = Field(pattern=r"^INT-\d{4}$")
    drug_id_a: str
    drug_id_b: str
    mechanism: str
    additional_mechanisms: list[str]
    severity: Literal["CONTRAINDICATED", "MAJOR", "MODERATE", "MINOR"]
    onset: Literal["RAPID", "DELAYED"]
    documentation: Literal["EXCELLENT", "GOOD", "FAIR", "POOR"]
    management: str


class CrossReactivity(StrictModel):
    allergen_group: str
    cross_reactive_group: str
    expected_cross_reactivity_rate: float = Field(ge=0, le=1)
    note: str


class Allergy(StrictModel):
    allergen_group: str
    substance_label: str
    reaction_type: Literal["ANAPHYLAXIS", "ANGIOEDEMA", "SJS_TEN", "RASH", "GI_INTOLERANCE", "HEADACHE",
                           "UNKNOWN"]
    reaction_description: str
    recorded_year: int = Field(ge=1900, le=2200)


class MedicationEntry(StrictModel):
    drug_id: str = Field(pattern=r"^DRG-\d{3}$")
    dose_mg: float = Field(gt=0)
    frequency_per_day: int = Field(ge=1, le=8)
    route: str
    started_on: date


class LiverPanel(StrictModel):
    ast_u_l: int = Field(ge=0)
    alt_u_l: int = Field(ge=0)
    bilirubin_mg_dl: float = Field(ge=0)
    inr: float = Field(gt=0)
    child_pugh_class: Literal["A", "B", "C"] | None


class DialysisStatus(StrictModel):
    on_dialysis: bool
    modality: Literal["HD", "PD", "CRRT"] | None
    schedule_days: list[str]
    session_hours: float = Field(ge=0, le=24)
    next_session_at: datetime | None

    @field_validator("next_session_at")
    @classmethod
    def _aware_session(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "next_session_at")


class Patient(StrictModel):
    patient_id: str = Field(pattern=r"^PT-\d{5}$")
    display_name: str
    mrn: str
    unit: str
    ward: str
    status: Literal["ACTIVE", "DISCHARGED"]
    age_years: float = Field(ge=0, le=120)
    sex: Literal["M", "F"]
    weight_kg: float = Field(gt=0, le=400)
    height_cm: float = Field(gt=30, le=240)
    serum_creatinine_mg_dl: float = Field(gt=0, le=25)
    creatinine_drawn_at: datetime
    albumin_g_dl: float = Field(gt=0, le=7)
    potassium_mmol_l: float = Field(gt=0, le=10)
    liver: LiverPanel
    dialysis: DialysisStatus
    pregnant: bool
    trimester: int | None = Field(default=None, ge=1, le=3)
    lactating: bool
    qtc_ms: int = Field(ge=250, le=700)
    allergies: list[Allergy]
    diagnoses: list[str]
    current_medications: list[MedicationEntry]

    @field_validator("creatinine_drawn_at")
    @classmethod
    def _aware_draw(cls, value: datetime) -> datetime:
        checked = require_aware(value, "creatinine_drawn_at")
        if checked is None:
            raise ValueError("creatinine_drawn_at is required")
        return checked


class Order(StrictModel):
    order_id: str = Field(pattern=r"^ORD-\d{5}$")
    patient_id: str
    drug_id: str
    dose_mg: float = Field(gt=0)
    frequency_per_day: int = Field(ge=1, le=8)
    route: str
    indication: str
    duration_days: int = Field(ge=1)
    ordered_at: datetime
    first_dose_at: datetime
    prescriber_id: str
    unit: str
    ward: str
    status: Literal["PENDING_VERIFICATION", "ACTIVE", "CANCELLED"]
    acknowledged: bool
    acknowledged_by: str | None
    override_reason: str | None
    synthetic_scenario: str


# =========================================================================== #
# Output models                                                               #
# =========================================================================== #
class Severity(str, Enum):
    CONTRAINDICATED = "CONTRAINDICATED"
    MAJOR = "MAJOR"
    MODERATE = "MODERATE"
    MINOR = "MINOR"


class AlertType(str, Enum):
    RENAL_CONTRAINDICATED = "RENAL_CONTRAINDICATED"
    RENAL_DOSE_EXCESS = "RENAL_DOSE_EXCESS"
    MAX_DOSE_EXCEEDED = "MAX_DOSE_EXCEEDED"
    PAEDIATRIC_DOSE_EXCESS = "PAEDIATRIC_DOSE_EXCESS"
    PAEDIATRIC_DOSING_UNDEFINED = "PAEDIATRIC_DOSING_UNDEFINED"
    DIALYSIS_TIMING = "DIALYSIS_TIMING"
    DUPLICATE_THERAPY = "DUPLICATE_THERAPY"
    ALLERGY = "ALLERGY"
    ALLERGY_CROSS_REACTIVITY = "ALLERGY_CROSS_REACTIVITY"
    DRUG_INTERACTION = "DRUG_INTERACTION"
    QT_PROLONGATION = "QT_PROLONGATION"
    SEROTONIN_SYNDROME_RISK = "SEROTONIN_SYNDROME_RISK"
    ANTICHOLINERGIC_BURDEN = "ANTICHOLINERGIC_BURDEN"
    NEPHROTOXIC_STACKING = "NEPHROTOXIC_STACKING"
    HYPERKALAEMIA_RISK = "HYPERKALAEMIA_RISK"
    PREGNANCY_CONTRAINDICATION = "PREGNANCY_CONTRAINDICATION"
    LACTATION_CAUTION = "LACTATION_CAUTION"
    HEPATIC_IMPAIRMENT = "HEPATIC_IMPAIRMENT"
    NARROW_THERAPEUTIC_INDEX = "NARROW_THERAPEUTIC_INDEX"
    PROTEIN_BINDING_SHIFT = "PROTEIN_BINDING_SHIFT"
    STALE_CREATININE = "STALE_CREATININE"


class Decision(str, Enum):
    ALLOW = "ALLOW"
    ALLOW_WITH_MONITORING = "ALLOW_WITH_MONITORING"
    MODIFY_DOSE = "MODIFY_DOSE"
    PHARMACIST_REVIEW = "PHARMACIST_REVIEW"
    BLOCK = "BLOCK"


class Alert(BaseModel):
    alert_id: str
    alert_type: AlertType
    severity: Severity
    drug_ids: list[str]
    drug_names: list[str]
    mechanism: str
    onset: str | None
    documentation: str | None
    evidence: dict[str, Any]
    management: str
    remediable_by_dose_change: bool
    source_order_id: str | None
    acknowledged: bool


class RenalProfile(BaseModel):
    serum_creatinine_mg_dl: float
    creatinine_drawn_at: datetime
    creatinine_age_hours: float
    creatinine_is_stale: bool
    actual_body_weight_kg: float
    ideal_body_weight_kg: float
    adjusted_body_weight_kg: float
    dosing_weight_kg: float
    dosing_weight_basis: str
    body_mass_index: float
    bsa_m2_du_bois: float
    bsa_m2_mosteller: float
    cockcroft_gault_ml_min: float | None
    ckd_epi_2021_ml_min_1_73m2: float | None
    ckd_epi_2021_absolute_ml_min: float | None
    schwartz_bedside_ml_min_1_73m2: float | None
    primary_equation: str
    primary_clearance_ml_min: float
    renal_band: str
    kdigo_stage: str
    on_dialysis: bool
    dialysis_modality: str | None
    next_dialysis_at: datetime | None


class DoseRecommendation(BaseModel):
    dose_mg: float
    doses_per_day: int
    interval_hours: float
    daily_dose_mg: float
    basis: str
    renal_action: str
    dose_fraction: float
    interval_multiplier: float
    adjusted_max_daily_dose_mg: float
    label_max_daily_dose_mg: float
    supplemental_post_dialysis_dose_mg: float | None
    note: str


class MonitoringItem(BaseModel):
    parameter: str
    timing: str
    rationale: str


class OrderedRegimen(BaseModel):
    dose_mg: float
    frequency_per_day: int
    interval_hours: float
    daily_dose_mg: float
    route: str
    first_dose_at: datetime


class PatientAlertView(BaseModel):
    patient_id: str
    display_name: str
    mrn: str
    unit: str
    ward: str
    age_years: float
    sex: str
    paediatric: bool
    pregnant: bool
    lactating: bool
    weight_kg: float
    height_cm: float
    potassium_mmol_l: float
    albumin_g_dl: float
    qtc_ms: int
    child_pugh_class: str | None
    renal: RenalProfile
    medication_count: int
    pending_order_count: int
    qt_risk_score: int
    qt_risk_band: str
    serotonin_load: int
    anticholinergic_burden: int
    nephrotoxin_count: int
    alert_count: int
    unacknowledged_alert_count: int
    highest_severity: Severity | None
    alerts_by_severity: dict[str, int]
    has_contraindicated_combination: bool
    alerts: list[Alert]


class AlertPage(BaseModel):
    as_of: datetime
    data: list[PatientAlertView]
    pagination: PageMeta
    summary: dict[str, Any]


class CheckRequest(StrictModel):
    request_id: uuid.UUID
    patient_id: str = Field(pattern=r"^PT-\d{5}$")
    drug_id: str = Field(pattern=r"^DRG-\d{3}$")
    dose_mg: float = Field(gt=0, le=100_000)
    frequency_per_day: int = Field(ge=1, le=8)
    route: str = Field(pattern=r"^[A-Z]{2,6}$")
    mode: Literal["DRY_RUN", "COMMIT"] = "DRY_RUN"
    order_id: str | None = Field(default=None, pattern=r"^ORD-\d{5}$")
    first_dose_at: datetime | None = None
    indication: str | None = Field(default=None, max_length=160)
    duration_days: int | None = Field(default=None, ge=1, le=365)
    pharmacist_id: str | None = Field(default=None, pattern=r"^PHM-\d{2,4}$")
    override_reason: str | None = Field(default=None, min_length=10, max_length=400)

    @field_validator("first_dose_at")
    @classmethod
    def _aware_first_dose(cls, value: datetime | None) -> datetime | None:
        return require_aware(value, "first_dose_at")

    @model_validator(mode="after")
    def _consistency(self) -> "CheckRequest":
        if self.mode == "DRY_RUN" and self.override_reason is not None:
            raise ValueError("override_reason is only accepted when mode is COMMIT")
        if self.override_reason is not None and self.pharmacist_id is None:
            raise ValueError("pharmacist_id is required whenever an override_reason is supplied")
        return self


class OverrideRecord(BaseModel):
    applied: bool
    pharmacist_id: str | None
    reason: str | None
    overridden_decision: Decision | None


class CheckResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: Literal["DRY_RUN", "COMMIT"]
    committed: bool
    evaluated_at: datetime
    patient_id: str
    order_id: str | None
    drug_id: str
    generic_name: str
    drug_class: str
    renal: RenalProfile
    clearance_used_ml_min: float
    clearance_equation: str
    renal_dose_basis: str
    renal_band: str
    renal_action: str
    ordered: OrderedRegimen
    recommended: DoseRecommendation | None
    decision: Decision
    highest_severity: Severity | None
    alert_count: int
    alerts: list[Alert]
    monitoring_plan: list[MonitoringItem]
    qt_risk_score: int
    qt_risk_band: str
    serotonin_load: int
    anticholinergic_burden: int
    nephrotoxin_count: int
    override: OverrideRecord


# =========================================================================== #
# Clinical arithmetic                                                         #
# =========================================================================== #
def devine_ibw(sex: str, height_cm: float) -> float:
    """Devine (1974): 50 kg (male) or 45.5 kg (female) plus 2.3 kg per inch over 5 feet."""
    inches = height_cm / 2.54
    base = 45.5 if sex == "F" else 50.0
    return max(base + 2.3 * (inches - 60.0), 30.0)


def select_dosing_weight(sex: str, height_cm: float, weight_kg: float) -> tuple[float, float, float, str]:
    """Return (ideal, adjusted, dosing, basis) weights under the usual obesity rules."""
    ibw = devine_ibw(sex, height_cm)
    adjusted = ibw + 0.4 * (weight_kg - ibw)
    if weight_kg < ibw:
        return ibw, adjusted, weight_kg, "ACTUAL_BODY_WEIGHT_UNDERWEIGHT"
    if weight_kg <= 1.25 * ibw:
        return ibw, adjusted, ibw, "IDEAL_BODY_WEIGHT"
    return ibw, adjusted, adjusted, "ADJUSTED_BODY_WEIGHT_OBESITY"


def cockcroft_gault(age_years: float, weight_kg: float, scr_mg_dl: float, sex: str) -> float:
    """Cockcroft-Gault (1976) creatinine clearance, mL/min."""
    return ((140.0 - age_years) * weight_kg * (0.85 if sex == "F" else 1.0)) / (72.0 * scr_mg_dl)


def ckd_epi_2021(scr_mg_dl: float, age_years: float, sex: str) -> float:
    """CKD-EPI 2021 race-free creatinine equation, mL/min/1.73 m^2.

    eGFR = 142 * min(Scr/k, 1)^a * max(Scr/k, 1)^-1.200 * 0.9938^age * 1.012 (female),
    with k = 0.7 and a = -0.241 for women, k = 0.9 and a = -0.302 for men.
    """
    kappa = 0.7 if sex == "F" else 0.9
    alpha = -0.241 if sex == "F" else -0.302
    ratio = scr_mg_dl / kappa
    return (142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200)
            * (0.9938 ** age_years) * (1.012 if sex == "F" else 1.0))


def schwartz_bedside(height_cm: float, scr_mg_dl: float) -> float:
    """Bedside Schwartz (2009) paediatric eGFR: 0.413 * height(cm) / Scr, mL/min/1.73 m^2."""
    return 0.413 * height_cm / scr_mg_dl


def bsa_du_bois(height_cm: float, weight_kg: float) -> float:
    """Du Bois and Du Bois (1916) body surface area, m^2."""
    return 0.007184 * (height_cm ** 0.725) * (weight_kg ** 0.425)


def bsa_mosteller(height_cm: float, weight_kg: float) -> float:
    """Mosteller (1987) body surface area, m^2."""
    return math.sqrt(height_cm * weight_kg / 3600.0)


def renal_band_label(clearance: float, on_dialysis: bool) -> str:
    if on_dialysis:
        return "DIALYSIS"
    if clearance >= 90:
        return "NORMAL"
    if clearance >= 60:
        return "MILD"
    if clearance >= 30:
        return "MODERATE"
    if clearance >= 15:
        return "SEVERE"
    return "KIDNEY_FAILURE"


def kdigo_stage(egfr: float) -> str:
    """KDIGO 2012 glomerular filtration rate categories."""
    if egfr >= 90:
        return "G1"
    if egfr >= 60:
        return "G2"
    if egfr >= 45:
        return "G3A"
    if egfr >= 30:
        return "G3B"
    if egfr >= 15:
        return "G4"
    return "G5"


def snap_down(value: float, step: float) -> float:
    """Round a dose down to a whole multiple of the smallest available strength."""
    if value < step:
        return 0.0
    return round(int((value + TOL) / step) * step, 4)


def dialysis_clearance(patient: Patient) -> float:
    """Assumed clearance (mL/min) used for dosing a patient on renal replacement therapy.

    Dialysis patients are dosed from an assumed clearance rather than a creatinine-based
    estimate: serum creatinine between sessions does not describe a steady state, so
    Cockcroft-Gault and CKD-EPI are both invalid here. The conventional assumptions are
    an anuric patient on intermittent haemodialysis or peritoneal dialysis at about
    5 mL/min of residual function, and continuous renal replacement therapy at an
    effluent-driven clearance of roughly 20 to 30 mL/min. Every value is a configurable
    setting, and the supplemental dose after a session is handled separately from this
    baseline by the drug's own dialysis record.
    """
    modality = patient.dialysis.modality
    if modality == "CRRT":
        return settings.crrt_assumed_clearance_ml_min
    if modality == "PD":
        return settings.peritoneal_assumed_clearance_ml_min
    return settings.haemodialysis_assumed_clearance_ml_min


def build_renal_profile(patient: Patient, now: datetime) -> RenalProfile:
    scr = patient.serum_creatinine_mg_dl
    age = patient.age_years
    ibw, adjusted, dosing, basis = select_dosing_weight(patient.sex, patient.height_cm, patient.weight_kg)
    du_bois = bsa_du_bois(patient.height_cm, patient.weight_kg)
    paediatric = age < settings.paediatric_age_years
    crcl = None if paediatric else cockcroft_gault(age, dosing, scr, patient.sex)
    indexed = None if paediatric else ckd_epi_2021(scr, age, patient.sex)
    absolute = None if indexed is None else indexed * du_bois / 1.73
    schwartz = schwartz_bedside(patient.height_cm, scr) if paediatric else None
    if patient.dialysis.on_dialysis:
        primary, equation = dialysis_clearance(patient), "DIALYSIS_ASSUMED_CLEARANCE"
    elif paediatric:
        primary, equation = float(schwartz or 0.0), "SCHWARTZ_BEDSIDE_2009"
    else:
        primary, equation = float(crcl or 0.0), "COCKCROFT_GAULT_1976"
    staging_value = schwartz if paediatric else indexed
    age_hours = max(0.0, (now - patient.creatinine_drawn_at).total_seconds() / 3600.0)
    return RenalProfile(
        serum_creatinine_mg_dl=scr, creatinine_drawn_at=patient.creatinine_drawn_at,
        creatinine_age_hours=round(age_hours, 1),
        creatinine_is_stale=age_hours > settings.stale_creatinine_hours,
        actual_body_weight_kg=round(patient.weight_kg, 2), ideal_body_weight_kg=round(ibw, 2),
        adjusted_body_weight_kg=round(adjusted, 2), dosing_weight_kg=round(dosing, 2),
        dosing_weight_basis=basis,
        body_mass_index=round(patient.weight_kg / ((patient.height_cm / 100.0) ** 2), 2),
        bsa_m2_du_bois=round(du_bois, 4),
        bsa_m2_mosteller=round(bsa_mosteller(patient.height_cm, patient.weight_kg), 4),
        cockcroft_gault_ml_min=None if crcl is None else round(crcl, 2),
        ckd_epi_2021_ml_min_1_73m2=None if indexed is None else round(indexed, 2),
        ckd_epi_2021_absolute_ml_min=None if absolute is None else round(absolute, 2),
        schwartz_bedside_ml_min_1_73m2=None if schwartz is None else round(schwartz, 2),
        primary_equation=equation, primary_clearance_ml_min=round(primary, 2),
        renal_band=renal_band_label(primary, patient.dialysis.on_dialysis),
        kdigo_stage=kdigo_stage(staging_value if staging_value is not None else 0.0),
        on_dialysis=patient.dialysis.on_dialysis, dialysis_modality=patient.dialysis.modality,
        next_dialysis_at=patient.dialysis.next_session_at)


def clearance_for(drug: Drug, patient: Patient, profile: RenalProfile) -> tuple[float, str]:
    """The clearance the drug's labelling uses, and the name of the equation behind it."""
    if patient.dialysis.on_dialysis:
        # One assumption, used both for the reported profile and for the drug's own banding.
        return dialysis_clearance(patient), "DIALYSIS_ASSUMED_CLEARANCE"
    if patient.age_years < settings.paediatric_age_years:
        return float(profile.schwartz_bedside_ml_min_1_73m2 or 0.0), "SCHWARTZ_BEDSIDE_2009"
    if drug.renal_dose_basis == "EGFR_ABSOLUTE":
        return float(profile.ckd_epi_2021_absolute_ml_min or 0.0), "CKD_EPI_2021_DE_INDEXED"
    return float(profile.cockcroft_gault_ml_min or 0.0), "COCKCROFT_GAULT_1976"


def band_for(drug: Drug, clearance: float) -> RenalBand:
    for band in drug.renal_bands:
        if clearance >= band.min_clearance_ml_min:
            return band
    return drug.renal_bands[-1]


def recommend_dose(drug: Drug, patient: Patient, profile: RenalProfile) -> DoseRecommendation | None:
    """The licensed regimen for this patient, or None when no safe dose exists."""
    clearance, _ = clearance_for(drug, patient, profile)
    band = band_for(drug, clearance)
    if band.action == "CONTRAINDICATED":
        return None
    step = drug.dose_step_mg
    ceiling = min(drug.max_daily_dose_mg * band.dose_fraction / band.interval_multiplier,
                  drug.max_daily_dose_mg)
    paediatric = patient.age_years < settings.paediatric_age_years
    if paediatric and drug.paediatric is not None:
        paed = drug.paediatric
        per_dose = min(paed.mg_per_kg_per_dose * patient.weight_kg, paed.max_dose_mg,
                       drug.adult_dose.usual_dose_mg)
        doses = max(1, int(round(paed.doses_per_day / band.interval_multiplier)))
        dose = snap_down(per_dose * band.dose_fraction, step)
        basis = "WEIGHT_BASED_PAEDIATRIC_CAPPED_AT_ADULT_MAXIMUM"
    else:
        doses = max(1, int(round(drug.adult_dose.frequency_per_day / band.interval_multiplier)))
        dose = snap_down(drug.adult_dose.usual_dose_mg * band.dose_fraction, step)
        basis = "ADULT_LABEL"
    while dose > 0 and dose * doses > ceiling + TOL:
        dose = round(dose - step, 4)
    if dose < step:
        return None
    supplemental = None
    if (patient.dialysis.on_dialysis and patient.dialysis.modality == "HD"
            and drug.dialysis.dialysable and drug.dialysis.supplemental_fraction > 0):
        supplemental = round(dose * drug.dialysis.supplemental_fraction, 4)
    note = band.note
    if patient.dialysis.on_dialysis and patient.dialysis.modality == "CRRT":
        note = ("Continuous renal replacement restores clearance equivalent to roughly 25 to 30 mL/min: "
                f"dose at {drug.dialysis.crrt_dose_fraction:.0%} of the normal-renal-function regimen.")
    return DoseRecommendation(
        dose_mg=round(dose, 4), doses_per_day=doses, interval_hours=round(24.0 / doses, 2),
        daily_dose_mg=round(dose * doses, 4), basis=basis, renal_action=band.action,
        dose_fraction=band.dose_fraction, interval_multiplier=band.interval_multiplier,
        adjusted_max_daily_dose_mg=round(ceiling, 4), label_max_daily_dose_mg=drug.max_daily_dose_mg,
        supplemental_post_dialysis_dose_mg=supplemental, note=note)


def qt_risk_score(patient: Patient, drugs: list[Drug]) -> tuple[int, list[str]]:
    """QT risk score adapted from Tisdale et al. (2013), maximum 21 points.

    Low 6 or less, moderate 7 to 10, high 11 or more. The original score was
    derived in cardiac-care inpatients; the drug tiers here are fictional.
    """
    points = 0
    factors: list[str] = []
    if patient.age_years >= 68:
        points += 1
        factors.append("age 68 or over (+1)")
    if patient.sex == "F":
        points += 1
        factors.append("female sex (+1)")
    if any("LOOP_DIURETIC" in d.tags for d in drugs):
        points += 1
        factors.append("loop diuretic (+1)")
    if patient.potassium_mmol_l <= 3.5:
        points += 2
        factors.append(f"potassium {patient.potassium_mmol_l} mmol/L (+2)")
    if patient.qtc_ms >= 450:
        points += 2
        factors.append(f"baseline QTc {patient.qtc_ms} ms (+2)")
    if "ACUTE_MYOCARDIAL_INFARCTION" in patient.diagnoses:
        points += 2
        factors.append("acute myocardial infarction (+2)")
    if "SEPSIS" in patient.diagnoses:
        points += 3
        factors.append("sepsis (+3)")
    if "HEART_FAILURE" in patient.diagnoses:
        points += 3
        factors.append("heart failure (+3)")
    qt_drugs = [d for d in drugs if d.qt_risk_tier in ("KNOWN", "POSSIBLE")]
    if len(qt_drugs) >= 1:
        points += 3
        factors.append("one QT-prolonging drug (+3)")
    if len(qt_drugs) >= 2:
        points += 3
        factors.append(f"{len(qt_drugs)} QT-prolonging drugs in total (+3)")
    return points, factors


def qt_band(score: int) -> str:
    if score >= settings.qt_high_score:
        return "HIGH"
    if score >= settings.qt_moderate_score:
        return "MODERATE"
    return "LOW"


# =========================================================================== #
# Screening engine                                                            #
# =========================================================================== #
class Candidate(BaseModel):
    """One regimen line being screened against the rest of the regimen."""

    drug_id: str
    dose_mg: float
    frequency_per_day: int
    route: str
    first_dose_at: datetime
    source_order_id: str | None = None
    acknowledged: bool = False


class SafetyEngine:
    def __init__(self, formulary: list[Drug], interactions: list[Interaction],
                 cross: list[CrossReactivity], patients: list[Patient], orders: list[Order],
                 metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.lock = threading.RLock()
        self.drugs: dict[str, Drug] = {}
        for entry in formulary:
            if entry.drug_id in self.drugs:
                raise ValueError(f"duplicate drug {entry.drug_id}")
            self.drugs[entry.drug_id] = entry
        self.interactions: dict[tuple[str, str], Interaction] = {}
        for row in interactions:
            if row.drug_id_a not in self.drugs or row.drug_id_b not in self.drugs:
                raise ValueError(f"interaction {row.interaction_id} references an unknown drug")
            self.interactions[(row.drug_id_a, row.drug_id_b)] = row
            self.interactions[(row.drug_id_b, row.drug_id_a)] = row
        self.cross: dict[str, list[CrossReactivity]] = defaultdict(list)
        for row in cross:
            if row.allergen_group != row.cross_reactive_group:
                self.cross[row.allergen_group].append(row)
        self.patients: dict[str, Patient] = {}
        for patient in patients:
            if patient.patient_id in self.patients:
                raise ValueError(f"duplicate patient {patient.patient_id}")
            for med in patient.current_medications:
                if med.drug_id not in self.drugs:
                    raise ValueError(f"{patient.patient_id}: unknown medication {med.drug_id}")
            self.patients[patient.patient_id] = patient
        self.orders: dict[str, Order] = {}
        self.orders_by_patient: dict[str, list[str]] = defaultdict(list)
        for order in orders:
            if order.patient_id not in self.patients or order.drug_id not in self.drugs:
                raise ValueError(f"order {order.order_id} references an unknown patient or drug")
            self.orders[order.order_id] = order
            self.orders_by_patient[order.patient_id].append(order.order_id)
        self.units = sorted({p.unit for p in self.patients.values()})
        self.override_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    def interaction(self, a: str, b: str) -> Interaction | None:
        return self.interactions.get((a, b))

    def pending_orders(self, patient_id: str) -> list[Order]:
        return [self.orders[o] for o in self.orders_by_patient.get(patient_id, [])
                if self.orders[o].status == "PENDING_VERIFICATION"]

    def regimen_drugs(self, meds: list[MedicationEntry]) -> list[Drug]:
        return [self.drugs[m.drug_id] for m in meds]

    # ------------------------------------------------------------------ #
    def screen(self, patient: Patient, profile: RenalProfile, candidate: Candidate,
               others: list[MedicationEntry], now: datetime) -> list[Alert]:
        """Every alert the candidate line raises against the rest of the regimen."""
        drug = self.drugs[candidate.drug_id]
        other_drugs = self.regimen_drugs(others)
        clearance, equation = clearance_for(drug, patient, profile)
        band = band_for(drug, clearance)
        allowed_daily = drug.max_daily_dose_mg * band.dose_fraction / band.interval_multiplier
        ordered_daily = candidate.dose_mg * candidate.frequency_per_day
        recommendation = recommend_dose(drug, patient, profile)
        alerts: list[Alert] = []

        def add(alert_type: AlertType, severity: str, drugs: list[Drug], mechanism: str, management: str,
                evidence: dict[str, Any], remediable: bool = False, onset: str | None = None,
                documentation: str | None = None) -> None:
            ids = [d.drug_id for d in drugs]
            key = "|".join([alert_type.value, candidate.source_order_id or "REGIMEN"] + ids)
            alerts.append(Alert(
                alert_id=key, alert_type=alert_type, severity=Severity(severity), drug_ids=ids,
                drug_names=[d.generic_name for d in drugs], mechanism=mechanism, onset=onset,
                documentation=documentation, evidence=evidence, management=management,
                remediable_by_dose_change=remediable, source_order_id=candidate.source_order_id,
                acknowledged=candidate.acknowledged))

        # ---- renal dosing ------------------------------------------------
        renal_evidence = {"clearance_ml_min": round(clearance, 2), "equation": equation,
                          "renal_dose_basis": drug.renal_dose_basis,
                          "band_minimum_ml_min": band.min_clearance_ml_min,
                          "band_action": band.action, "renal_rule_set": drug.renal_rule_set,
                          "fraction_excreted_unchanged": drug.fraction_excreted_unchanged}
        if band.action == "CONTRAINDICATED":
            add(AlertType.RENAL_CONTRAINDICATED, "CONTRAINDICATED", [drug], "RENAL_ELIMINATION",
                f"Contraindicated below {self._contra_threshold(drug)} mL/min. Select an agent that is not "
                "cleared renally, or one with a published dose for this level of function.",
                renal_evidence)
        elif ordered_daily > allowed_daily + TOL and band.action != "NO_CHANGE":
            add(AlertType.RENAL_DOSE_EXCESS, "MAJOR", [drug], "RENAL_ELIMINATION",
                self._dose_change_text(recommendation, band),
                dict(renal_evidence, ordered_daily_mg=round(ordered_daily, 4),
                     adjusted_max_daily_mg=round(allowed_daily, 4),
                     dose_fraction=band.dose_fraction, interval_multiplier=band.interval_multiplier),
                remediable=True)
        if ordered_daily > drug.max_daily_dose_mg + TOL:
            add(AlertType.MAX_DOSE_EXCEEDED, "MAJOR", [drug], "DOSE_CEILING",
                self._dose_change_text(recommendation, band),
                {"ordered_daily_mg": round(ordered_daily, 4),
                 "label_max_daily_mg": drug.max_daily_dose_mg,
                 "percent_of_maximum": round(100 * ordered_daily / drug.max_daily_dose_mg, 1)},
                remediable=True)

        # ---- paediatric dosing -------------------------------------------
        if patient.age_years < settings.paediatric_age_years:
            if drug.paediatric is None:
                add(AlertType.PAEDIATRIC_DOSING_UNDEFINED, "MAJOR", [drug], "NO_PAEDIATRIC_LABEL",
                    "No weight-based paediatric dose is published for this agent in the formulary. Refer to "
                    "a paediatric pharmacist before dispensing.",
                    {"age_years": patient.age_years, "weight_kg": patient.weight_kg})
            else:
                expected = min(drug.paediatric.mg_per_kg_per_dose * patient.weight_kg,
                               drug.paediatric.max_dose_mg)
                if candidate.dose_mg > expected * settings.paediatric_dose_tolerance + TOL:
                    add(AlertType.PAEDIATRIC_DOSE_EXCESS, "MAJOR", [drug], "WEIGHT_BASED_DOSE",
                        self._dose_change_text(recommendation, band),
                        {"age_years": patient.age_years, "weight_kg": patient.weight_kg,
                         "mg_per_kg_per_dose": drug.paediatric.mg_per_kg_per_dose,
                         "expected_dose_mg": round(expected, 4), "ordered_dose_mg": candidate.dose_mg,
                         "ratio_to_expected": round(candidate.dose_mg / expected, 2),
                         "adult_ceiling_daily_mg": drug.max_daily_dose_mg},
                        remediable=True)

        # ---- dialysis ------------------------------------------------------
        if patient.dialysis.on_dialysis:
            modality = patient.dialysis.modality
            if modality == "HD" and drug.dialysis.dialysable:
                session = patient.dialysis.next_session_at
                hours_to = None if session is None else (session - candidate.first_dose_at
                                                         ).total_seconds() / 3600.0
                imminent = hours_to is not None and 0 <= hours_to <= settings.pre_dialysis_window_hours
                supplemental = (None if recommendation is None
                                else recommendation.supplemental_post_dialysis_dose_mg)
                add(AlertType.DIALYSIS_TIMING, "MAJOR" if imminent else "MODERATE", [drug],
                    "EXTRACORPOREAL_REMOVAL",
                    ("The dose is scheduled into the window immediately before a haemodialysis session and "
                     "will be dialysed off. Move it to after the session"
                     if imminent else "Schedule the dose after the haemodialysis session")
                    + (f" and give a supplemental {supplemental} mg once the session ends."
                       if supplemental else "."),
                    {"modality": "HD", "next_session_at": None if session is None else session.isoformat(),
                     "hours_from_first_dose_to_session": None if hours_to is None else round(hours_to, 2),
                     "pre_dialysis_window_hours": settings.pre_dialysis_window_hours,
                     "supplemental_fraction": drug.dialysis.supplemental_fraction,
                     "supplemental_dose_mg": supplemental})
            elif modality == "CRRT":
                add(AlertType.DIALYSIS_TIMING, "MODERATE", [drug], "CONTINUOUS_RENAL_REPLACEMENT",
                    "Continuous renal replacement restores clearance equivalent to roughly 25 to 30 mL/min. "
                    f"Dose at {drug.dialysis.crrt_dose_fraction:.0%} of the normal-renal-function regimen "
                    "and review when the filter is changed or stopped.",
                    {"modality": "CRRT", "crrt_dose_fraction": drug.dialysis.crrt_dose_fraction})
            elif modality == "PD" and drug.dialysis.dialysable:
                add(AlertType.DIALYSIS_TIMING, "MODERATE", [drug], "PERITONEAL_CLEARANCE",
                    "Peritoneal dialysis clears far less than haemodialysis: treat residual clearance as "
                    "below 15 mL/min and do not add a supplemental dose.",
                    {"modality": "PD"})

        # ---- duplicate therapy ---------------------------------------------
        for other, other_drug in zip(others, other_drugs):
            if other_drug.drug_id == drug.drug_id:
                add(AlertType.DUPLICATE_THERAPY, "MAJOR", [drug, other_drug], "SAME_AGENT",
                    "The patient is already prescribed this drug. Cancel one of the two orders.",
                    {"existing_dose_mg": other.dose_mg, "existing_frequency_per_day": other.frequency_per_day,
                     "combined_daily_mg": round(ordered_daily + other.dose_mg * other.frequency_per_day, 4),
                     "label_max_daily_mg": drug.max_daily_dose_mg})
            elif other_drug.drug_class == drug.drug_class:
                add(AlertType.DUPLICATE_THERAPY, "MAJOR", [drug, other_drug], "SAME_THERAPEUTIC_CLASS",
                    f"Duplicate therapy within the {drug.drug_class} class. Confirm the intention or stop "
                    "one agent.",
                    {"drug_class": drug.drug_class, "existing_drug": other_drug.generic_name,
                     "existing_dose_mg": other.dose_mg})

        # ---- allergy ---------------------------------------------------------
        if drug.allergen_group:
            for allergy in patient.allergies:
                if allergy.allergen_group == drug.allergen_group:
                    severity = ("CONTRAINDICATED" if allergy.reaction_type in SEVERE_IMMUNE_REACTIONS
                                else "MINOR" if allergy.reaction_type in INTOLERANCE_REACTIONS else "MAJOR")
                    add(AlertType.ALLERGY, severity, [drug], "DOCUMENTED_ALLERGY",
                        ("A true immune-mediated reaction is documented to this exact group: do not "
                         "administer, and label the record as an absolute contraindication."
                         if severity == "CONTRAINDICATED" else
                         "A recorded intolerance, not an immune-mediated allergy. Counsel the patient and "
                         "treat the symptom if the agent is clinically preferred."
                         if severity == "MINOR" else
                         "A non-severe but immune-mediated reaction is documented. Choose another class "
                         "unless allergy testing has cleared this agent."),
                        {"allergen_group": allergy.allergen_group, "reaction_type": allergy.reaction_type,
                         "reaction_description": allergy.reaction_description,
                         "recorded_year": allergy.recorded_year,
                         "true_ige_mediated": allergy.reaction_type in SEVERE_IMMUNE_REACTIONS,
                         "match": "DIRECT"})
                    continue
                for link in self.cross.get(allergy.allergen_group, []):
                    if link.cross_reactive_group != drug.allergen_group:
                        continue
                    severity = ("MAJOR" if allergy.reaction_type in SEVERE_IMMUNE_REACTIONS
                                else "MINOR" if allergy.reaction_type in INTOLERANCE_REACTIONS
                                else "MODERATE")
                    add(AlertType.ALLERGY_CROSS_REACTIVITY, severity, [drug], "CROSS_REACTIVITY",
                        ("The documented reaction was anaphylactic. Expected cross-reactivity is "
                         f"{link.expected_cross_reactivity_rate:.0%}, so only proceed under specialist "
                         "supervision with resuscitation facilities, or choose an unrelated class."
                         if allergy.reaction_type in SEVERE_IMMUNE_REACTIONS else
                         "The documented reaction was an intolerance rather than an immune reaction, so "
                         "cross-reactivity does not apply. Counsel and proceed."
                         if allergy.reaction_type in INTOLERANCE_REACTIONS else
                         "Expected cross-reactivity is "
                         f"{link.expected_cross_reactivity_rate:.0%}. Give the first dose where the patient "
                         "can be observed for 60 minutes."),
                        {"documented_group": allergy.allergen_group, "drug_group": drug.allergen_group,
                         "reaction_type": allergy.reaction_type,
                         "true_ige_mediated": allergy.reaction_type in SEVERE_IMMUNE_REACTIONS,
                         "expected_cross_reactivity_rate": link.expected_cross_reactivity_rate,
                         "basis": link.note, "match": "CROSS_REACTIVE"})

        # ---- pairwise interactions --------------------------------------------
        for other, other_drug in zip(others, other_drugs):
            row = self.interaction(drug.drug_id, other_drug.drug_id)
            if row is None:
                continue
            add(AlertType.DRUG_INTERACTION, row.severity, [drug, other_drug], row.mechanism,
                row.management,
                {"interaction_id": row.interaction_id, "mechanism": row.mechanism,
                 "additional_mechanisms": row.additional_mechanisms,
                 "existing_drug": other_drug.generic_name, "existing_dose_mg": other.dose_mg,
                 "severity": row.severity},
                onset=row.onset, documentation=row.documentation)

        # ---- cumulative burdens -------------------------------------------------
        regimen = other_drugs + [drug]
        if drug.qt_risk_tier in ("KNOWN", "POSSIBLE"):
            score, factors = qt_risk_score(patient, regimen)
            if score >= settings.qt_moderate_score:
                contributors = [d for d in regimen if d.qt_risk_tier in ("KNOWN", "POSSIBLE")]
                add(AlertType.QT_PROLONGATION, "MAJOR" if score >= settings.qt_high_score else "MODERATE",
                    contributors, "ADDITIVE_QT",
                    "Obtain a baseline 12-lead electrocardiogram, correct potassium above 4.0 mmol/L and "
                    "magnesium above 2.0 mg/dL, repeat the electrocardiogram after the third dose, and stop "
                    "the least essential agent if QTc exceeds 500 ms or rises by more than 60 ms.",
                    {"qt_risk_score": score, "risk_band": qt_band(score), "scale": "Tisdale 2013 (adapted)",
                     "maximum_score": 21, "factors": factors,
                     "qt_drugs": [d.generic_name for d in contributors],
                     "baseline_qtc_ms": patient.qtc_ms, "potassium_mmol_l": patient.potassium_mmol_l})
        if drug.serotonergic_activity > 0:
            load = sum(d.serotonergic_activity for d in regimen)
            if load >= settings.serotonin_alert_score:
                contributors = [d for d in regimen if d.serotonergic_activity > 0]
                add(AlertType.SEROTONIN_SYNDROME_RISK,
                    "MAJOR" if load >= settings.serotonin_major_score else "MODERATE",
                    contributors, "SEROTONIN",
                    "Cumulative serotonergic load. Observe against the Hunter serotonin toxicity criteria "
                    "(spontaneous clonus, inducible clonus with agitation or diaphoresis, ocular clonus, "
                    "tremor with hyperreflexia, hypertonia with temperature above 38 degrees Celsius) every "
                    "shift for 24 hours after each dose increase.",
                    {"serotonin_load": load, "alert_threshold": settings.serotonin_alert_score,
                     "major_threshold": settings.serotonin_major_score,
                     "contributors": {d.generic_name: d.serotonergic_activity for d in contributors}})
        if drug.anticholinergic_burden > 0:
            burden = sum(d.anticholinergic_burden for d in regimen)
            if burden >= settings.anticholinergic_alert_score:
                contributors = [d for d in regimen if d.anticholinergic_burden > 0]
                elderly = patient.age_years >= settings.elderly_age_years
                add(AlertType.ANTICHOLINERGIC_BURDEN,
                    "MAJOR" if burden >= settings.anticholinergic_major_score or elderly else "MODERATE",
                    contributors, "ANTICHOLINERGIC",
                    "A total Anticholinergic Cognitive Burden of 3 or more is associated with confusion, "
                    "falls, urinary retention and constipation, and with cognitive decline on long-term "
                    "exposure. Deprescribe the least essential contributor and review cognition daily.",
                    {"anticholinergic_cognitive_burden": burden, "scale": "ACB scale (Boustani 2008)",
                     "alert_threshold": settings.anticholinergic_alert_score, "elderly": elderly,
                     "contributors": {d.generic_name: d.anticholinergic_burden for d in contributors}})
        if drug.nephrotoxic:
            nephrotoxins = [d for d in regimen if d.nephrotoxic]
            if len(nephrotoxins) >= settings.nephrotoxin_alert_count:
                severe = (len(nephrotoxins) >= settings.nephrotoxin_major_count or clearance < 30)
                add(AlertType.NEPHROTOXIC_STACKING, "MAJOR" if severe else "MODERATE", nephrotoxins,
                    "ADDITIVE_NEPHROTOXICITY",
                    "Stacked nephrotoxins. Measure serum creatinine and urine output daily, keep the patient "
                    "euvolaemic, and stop the least essential agent if creatinine rises by 0.3 mg/dL or "
                    "50 per cent.",
                    {"nephrotoxin_count": len(nephrotoxins),
                     "nephrotoxins": [d.generic_name for d in nephrotoxins],
                     "clearance_ml_min": round(clearance, 2)})
            tags = {t for d in regimen for t in d.tags}
            if ({"TRIPLE_WHAMMY_RAAS", "TRIPLE_WHAMMY_DIURETIC", "TRIPLE_WHAMMY_NSAID"} <= tags
                    and "TRIPLE_WHAMMY_NSAID" in drug.tags):
                triple = [d for d in regimen
                          if {"TRIPLE_WHAMMY_RAAS", "TRIPLE_WHAMMY_DIURETIC", "TRIPLE_WHAMMY_NSAID"}
                          & set(d.tags)]
                add(AlertType.NEPHROTOXIC_STACKING, "MAJOR", triple, "TRIPLE_WHAMMY",
                    "Renin-angiotensin blockade plus a diuretic plus a non-steroidal anti-inflammatory is "
                    "the classic triple whammy for acute kidney injury. Avoid the anti-inflammatory; if it "
                    "is unavoidable, limit it to 3 days and check creatinine and potassium at 48 hours.",
                    {"combination": [d.generic_name for d in triple],
                     "clearance_ml_min": round(clearance, 2)})
        elif "TRIPLE_WHAMMY_NSAID" in drug.tags:
            tags = {t for d in regimen for t in d.tags}
            if {"TRIPLE_WHAMMY_RAAS", "TRIPLE_WHAMMY_DIURETIC"} <= tags:
                triple = [d for d in regimen
                          if {"TRIPLE_WHAMMY_RAAS", "TRIPLE_WHAMMY_DIURETIC", "TRIPLE_WHAMMY_NSAID"}
                          & set(d.tags)]
                add(AlertType.NEPHROTOXIC_STACKING, "MAJOR", triple, "TRIPLE_WHAMMY",
                    "Renin-angiotensin blockade plus a diuretic plus a non-steroidal anti-inflammatory is "
                    "the classic triple whammy for acute kidney injury.",
                    {"combination": [d.generic_name for d in triple]})
        if "POTASSIUM_RAISING" in drug.tags and patient.potassium_mmol_l >= settings.hyperkalaemia_mmol_l:
            add(AlertType.HYPERKALAEMIA_RISK, "MAJOR", [drug], "POTASSIUM",
                "Potassium is already at or above the alert threshold before this agent is added. Repeat "
                "potassium and creatinine before the first dose and again within 48 hours.",
                {"potassium_mmol_l": patient.potassium_mmol_l,
                 "threshold_mmol_l": settings.hyperkalaemia_mmol_l,
                 "other_potassium_raising": [d.generic_name for d in other_drugs
                                             if "POTASSIUM_RAISING" in d.tags]})

        # ---- patient-state cautions ---------------------------------------------
        if patient.pregnant and drug.pregnancy != "COMPATIBLE":
            add(AlertType.PREGNANCY_CONTRAINDICATION,
                "CONTRAINDICATED" if drug.pregnancy == "CONTRAINDICATED" else "MODERATE", [drug],
                "FOETAL_RISK",
                "Contraindicated in pregnancy in this formulary. Stop and choose an agent with an "
                "established pregnancy safety record." if drug.pregnancy == "CONTRAINDICATED" else
                "Use in pregnancy only where the benefit clearly outweighs the risk; document the "
                "discussion.",
                {"pregnancy_category": drug.pregnancy, "trimester": patient.trimester})
        if patient.lactating and drug.lactation != "COMPATIBLE":
            add(AlertType.LACTATION_CAUTION,
                "MAJOR" if drug.lactation == "CONTRAINDICATED" else "MINOR", [drug], "BREAST_MILK_TRANSFER",
                "Not compatible with breastfeeding in this formulary. Choose an alternative or discuss "
                "temporary suspension of feeding.", {"lactation_category": drug.lactation})
        if patient.liver.child_pugh_class in ("B", "C") and drug.hepatically_cleared:
            add(AlertType.HEPATIC_IMPAIRMENT,
                "MAJOR" if patient.liver.child_pugh_class == "C" else "MODERATE", [drug],
                "HEPATIC_ELIMINATION",
                "The drug is predominantly hepatically cleared and the patient has decompensated liver "
                "disease. Reduce the dose, extend the interval, and monitor for accumulation.",
                {"child_pugh_class": patient.liver.child_pugh_class,
                 "fraction_excreted_unchanged": drug.fraction_excreted_unchanged,
                 "bilirubin_mg_dl": patient.liver.bilirubin_mg_dl, "inr": patient.liver.inr})
        if drug.narrow_therapeutic_index:
            add(AlertType.NARROW_THERAPEUTIC_INDEX, "MINOR", [drug], "NARROW_INDEX",
                "Narrow therapeutic index: measure a steady-state trough concentration before the fourth "
                "dose and after any dose, interval or interacting-drug change.",
                {"narrow_therapeutic_index": True,
                 "protein_bound_fraction": drug.protein_bound_fraction})
            if (patient.albumin_g_dl < settings.low_albumin_g_dl
                    and drug.protein_bound_fraction >= 0.90):
                add(AlertType.PROTEIN_BINDING_SHIFT, "MINOR", [drug], "PROTEIN_BINDING",
                    "Albumin is low and the drug is highly protein bound, so the free fraction is raised and "
                    "total concentrations under-state exposure. Correct the reported concentration "
                    "(Sheiner-Tozer) or measure the free level.",
                    {"albumin_g_dl": patient.albumin_g_dl,
                     "protein_bound_fraction": drug.protein_bound_fraction,
                     "corrected_total_factor": round(1.0 / (0.2 + 0.1 * patient.albumin_g_dl / 0.44), 3)})
        if drug.renally_cleared and profile.creatinine_is_stale:
            add(AlertType.STALE_CREATININE, "MINOR", [drug], "STALE_RENAL_ASSESSMENT",
                "The renal estimate behind this dose rests on a creatinine older than the configured "
                "window. Repeat urea and electrolytes before continuing a renally cleared drug.",
                {"creatinine_age_hours": profile.creatinine_age_hours,
                 "stale_after_hours": settings.stale_creatinine_hours})
        return alerts

    @staticmethod
    def _contra_threshold(drug: Drug) -> float:
        above = [b.min_clearance_ml_min for b in drug.renal_bands if b.action != "CONTRAINDICATED"]
        return min(above) if above else 0.0

    @staticmethod
    def _dose_change_text(recommendation: DoseRecommendation | None, band: RenalBand) -> str:
        if recommendation is None:
            return ("No licensed dose fits this patient's ceiling even at the smallest available strength. "
                    "Choose another agent.")
        action = {"NO_CHANGE": "Reduce the dose to the licensed maximum",
                  "DOSE_REDUCTION": "Reduce the dose for renal function",
                  "INTERVAL_EXTENSION": "Keep the dose and extend the interval for renal function",
                  "CONTRAINDICATED": "Stop"}[band.action]
        return (f"{action}: {recommendation.dose_mg} mg every {recommendation.interval_hours:g} hours "
                f"({recommendation.daily_dose_mg} mg per day), at or below the adjusted ceiling of "
                f"{recommendation.adjusted_max_daily_dose_mg} mg per day.")

    # ------------------------------------------------------------------ #
    def regimen_alerts(self, patient: Patient, profile: RenalProfile, now: datetime) -> list[Alert]:
        """Alerts raised by the current medication list on its own, pair by pair, without re-counting."""
        alerts: list[Alert] = []
        meds = patient.current_medications
        for index, med in enumerate(meds):
            candidate = Candidate(drug_id=med.drug_id, dose_mg=med.dose_mg,
                                  frequency_per_day=med.frequency_per_day, route=med.route,
                                  first_dose_at=now, source_order_id=None, acknowledged=False)
            alerts.extend(self.screen(patient, profile, candidate, meds[:index], now))
        seen: set[str] = set()
        unique: list[Alert] = []
        for alert in alerts:
            if alert.alert_id in seen:
                continue
            seen.add(alert.alert_id)
            unique.append(alert)
        return unique

    def patient_view(self, patient: Patient, now: datetime) -> PatientAlertView:
        profile = build_renal_profile(patient, now)
        alerts = self.regimen_alerts(patient, profile, now)
        pending = self.pending_orders(patient.patient_id)
        for order in pending:
            candidate = Candidate(drug_id=order.drug_id, dose_mg=order.dose_mg,
                                  frequency_per_day=order.frequency_per_day, route=order.route,
                                  first_dose_at=order.first_dose_at, source_order_id=order.order_id,
                                  acknowledged=order.acknowledged)
            alerts.extend(self.screen(patient, profile, candidate, patient.current_medications, now))
        drugs = self.regimen_drugs(patient.current_medications)
        score, _ = qt_risk_score(patient, drugs)
        by_severity = {s.value: sum(1 for a in alerts if a.severity == s) for s in Severity}
        worst = max((a.severity for a in alerts), key=lambda s: SEVERITY_RANK[s.value], default=None)
        return PatientAlertView(
            patient_id=patient.patient_id, display_name=patient.display_name, mrn=patient.mrn,
            unit=patient.unit, ward=patient.ward, age_years=patient.age_years, sex=patient.sex,
            paediatric=patient.age_years < settings.paediatric_age_years, pregnant=patient.pregnant,
            lactating=patient.lactating, weight_kg=patient.weight_kg, height_cm=patient.height_cm,
            potassium_mmol_l=patient.potassium_mmol_l, albumin_g_dl=patient.albumin_g_dl,
            qtc_ms=patient.qtc_ms, child_pugh_class=patient.liver.child_pugh_class, renal=profile,
            medication_count=len(patient.current_medications), pending_order_count=len(pending),
            qt_risk_score=score, qt_risk_band=qt_band(score),
            serotonin_load=sum(d.serotonergic_activity for d in drugs),
            anticholinergic_burden=sum(d.anticholinergic_burden for d in drugs),
            nephrotoxin_count=sum(1 for d in drugs if d.nephrotoxic),
            alert_count=len(alerts),
            unacknowledged_alert_count=sum(1 for a in alerts if not a.acknowledged),
            highest_severity=worst, alerts_by_severity=by_severity,
            has_contraindicated_combination=any(a.severity == Severity.CONTRAINDICATED for a in alerts),
            alerts=sorted(alerts, key=lambda a: (-SEVERITY_RANK[a.severity.value], a.alert_type.value)))


def decide(alerts: list[Alert], recommendation: DoseRecommendation | None) -> Decision:
    """BLOCK > PHARMACIST_REVIEW > MODIFY_DOSE > ALLOW_WITH_MONITORING > ALLOW."""
    if any(a.severity == Severity.CONTRAINDICATED for a in alerts):
        return Decision.BLOCK
    majors = [a for a in alerts if a.severity == Severity.MAJOR]
    if any(not a.remediable_by_dose_change for a in majors):
        return Decision.PHARMACIST_REVIEW
    if majors:
        return Decision.MODIFY_DOSE if recommendation is not None else Decision.PHARMACIST_REVIEW
    if any(a.severity == Severity.MODERATE for a in alerts):
        return Decision.ALLOW_WITH_MONITORING
    return Decision.ALLOW


def monitoring_plan(alerts: list[Alert], drug: Drug, patient: Patient,
                    recommendation: DoseRecommendation | None) -> list[MonitoringItem]:
    """What to measure and when, derived from the alerts that fired."""
    items: "OrderedDict[str, MonitoringItem]" = OrderedDict()

    def put(parameter: str, timing: str, rationale: str) -> None:
        if parameter not in items:
            items[parameter] = MonitoringItem(parameter=parameter, timing=timing, rationale=rationale)

    types = {a.alert_type for a in alerts}
    mechanisms = {a.mechanism for a in alerts}
    if drug.renally_cleared or types & {AlertType.RENAL_DOSE_EXCESS, AlertType.RENAL_CONTRAINDICATED,
                                        AlertType.STALE_CREATININE}:
        put("Serum creatinine, urea and electrolytes", "Baseline, then 48 to 72 hours after starting",
            f"{drug.fraction_excreted_unchanged:.0%} of the dose is excreted unchanged, so clearance drives "
            "exposure.")
    if drug.narrow_therapeutic_index:
        put("Steady-state trough concentration", "Immediately before the fourth dose, and after any change",
            "Narrow therapeutic index: the gap between effect and toxicity is small.")
    if AlertType.QT_PROLONGATION in types or "ADDITIVE_QT" in mechanisms:
        put("12-lead electrocardiogram with QTc", "Baseline, after the third dose, and after any increase",
            "Additive QT prolongation raises the risk of torsades de pointes.")
        put("Serum potassium and magnesium", "Daily while both QT-prolonging agents continue",
            "Hypokalaemia and hypomagnesaemia multiply the QT risk.")
    if AlertType.SEROTONIN_SYNDROME_RISK in types or "SEROTONIN" in mechanisms:
        put("Hunter serotonin toxicity criteria", "Every nursing shift for 24 hours after any increase",
            "Clonus, hyperreflexia, agitation and hyperthermia are the earliest signs.")
    if "BLEEDING_RISK" in mechanisms:
        put("Haemoglobin and overt bleeding", "Baseline then weekly", "Additive bleeding risk.")
    if any("VITAMIN_K_ANTAGONIST" in d_id for d_id in []) or "VITAMIN_K_ANTAGONIST" in drug.tags:
        put("International normalised ratio", "Within 3 days of any interacting change",
            "Anticoagulant effect is measured, not assumed.")
    if AlertType.HYPERKALAEMIA_RISK in types or "POTASSIUM" in mechanisms:
        put("Serum potassium and creatinine", "Before the first dose and again at 5 to 7 days",
            "Additive potassium retention.")
    if "SEDATION" in mechanisms:
        put("Sedation score and respiratory rate", "Hourly for 4 hours after the first dose, then each shift",
            "Additive central nervous system depression.")
    if AlertType.NEPHROTOXIC_STACKING in types:
        put("Serum creatinine and urine output", "Daily while the nephrotoxins overlap",
            "Stacked nephrotoxins cause acute kidney injury within days.")
    if AlertType.ANTICHOLINERGIC_BURDEN in types:
        put("Cognition, falls risk, urinary retention and bowels", "Daily",
            "Anticholinergic burden of 3 or more is associated with delirium and falls.")
    if AlertType.DIALYSIS_TIMING in types:
        put("Dialysis schedule alignment", "Every dialysis day before the dose round",
            "A dose given before a session is partly removed by it.")
    if AlertType.HEPATIC_IMPAIRMENT in types:
        put("Liver function tests and encephalopathy grade", "Baseline then weekly",
            "Hepatic elimination is impaired.")
    if AlertType.ALLERGY in types or AlertType.ALLERGY_CROSS_REACTIVITY in types:
        put("Observation for an immediate hypersensitivity reaction", "60 minutes after the first dose",
            "A documented reaction to a related agent is on file.")
    if (recommendation is not None and recommendation.supplemental_post_dialysis_dose_mg
            and patient.dialysis.modality == "HD"):
        put("Supplemental post-dialysis dose given", "After each haemodialysis session",
            "The drug is removed by dialysis.")
    if not items:
        put("Routine ward observation", "As per the standard medication round",
            "No alert-specific monitoring is required for this order.")
    return list(items.values())


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    engine: SafetyEngine
    idempotency: IdempotencyCache
    started_at: datetime


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    state.engine = SafetyEngine(parse_rows(Drug, raw, "formulary"), parse_rows(Interaction, raw,
                                                                               "interactions"),
                                parse_rows(CrossReactivity, raw, "cross_reactivity"),
                                parse_rows(Patient, raw, "patients"), parse_rows(Order, raw, "orders"),
                                raw.get("metadata", {}))
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    logger.info("Loaded %d drugs, %d interaction pairs, %d patients, %d orders", len(state.engine.drugs),
                len(state.engine.interactions) // 2, len(state.engine.patients), len(state.engine.orders))
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope},
                         429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    anchor = state.engine.metadata.get("anchor_utc")
    age_hours = None
    if anchor:
        age_hours = round((utcnow() - datetime.fromisoformat(anchor.replace("Z", "+00:00"))
                           ).total_seconds() / 3600.0, 2)
    return {"status": "ok", "version": settings.app_version, "patients": len(state.engine.patients),
            "formulary": len(state.engine.drugs), "interaction_pairs": len(state.engine.interactions) // 2,
            "orders": len(state.engine.orders), "anchor_utc": anchor, "data_age_hours": age_hours,
            "overrides_recorded": len(state.engine.override_log),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/patients/alerts", response_model=AlertPage, tags=["pharmacy"])
def patient_alerts(
    _: Annotated[str, Depends(require_api_key)],
    unit: Annotated[str | None, Query(max_length=40)] = None,
    ward: Annotated[str | None, Query(max_length=40)] = None,
    severity: Annotated[list[Severity] | None, Query()] = None,
    alert_type: Annotated[list[AlertType] | None, Query()] = None,
    drug_id: Annotated[str | None, Query(pattern=r"^DRG-\d{3}$")] = None,
    renal_band: Annotated[list[Literal["NORMAL", "MILD", "MODERATE", "SEVERE", "KIDNEY_FAILURE",
                                       "DIALYSIS"]] | None, Query()] = None,
    dialysis: Annotated[bool | None, Query()] = None,
    paediatric: Annotated[bool | None, Query()] = None,
    pregnancy: Annotated[bool | None, Query()] = None,
    acknowledged: Annotated[bool | None, Query()] = None,
    min_alerts: Annotated[int, Query(ge=0, le=100)] = 0,
    include_discharged: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["severity", "alert_count", "renal_function", "qt_risk", "patient_id"],
                       Query()] = "severity",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 25,
) -> AlertPage:
    engine = state.engine
    now = utcnow()
    if unit is not None and unit not in engine.units:
        raise api_error(404, "UNIT_NOT_FOUND", "No such unit.", {"known_units": engine.units})
    if drug_id is not None and drug_id not in engine.drugs:
        raise api_error(404, "DRUG_NOT_FOUND", "No such drug.", {"drug_id": drug_id})
    severities = {s for s in severity} if severity else None
    types = {t for t in alert_type} if alert_type else None
    bands = set(renal_band) if renal_band else None
    alert_filtered = bool(severities or types or drug_id or acknowledged is not None)

    rows: list[PatientAlertView] = []
    pending_total = 0
    with engine.lock:
        for patient in engine.patients.values():
            if patient.status != "ACTIVE" and not include_discharged:
                continue
            if unit is not None and patient.unit != unit:
                continue
            if ward is not None and patient.ward != ward:
                continue
            if dialysis is not None and patient.dialysis.on_dialysis != dialysis:
                continue
            if paediatric is not None and (patient.age_years < settings.paediatric_age_years) != paediatric:
                continue
            if pregnancy is not None and patient.pregnant != pregnancy:
                continue
            view = engine.patient_view(patient, now)
            if bands and view.renal.renal_band not in bands:
                continue
            kept = view.alerts
            if severities:
                kept = [a for a in kept if a.severity in severities]
            if types:
                kept = [a for a in kept if a.alert_type in types]
            if drug_id:
                kept = [a for a in kept if drug_id in a.drug_ids]
            if acknowledged is not None:
                kept = [a for a in kept if a.acknowledged == acknowledged]
            if alert_filtered and not kept:
                continue
            if len(kept) < min_alerts:
                continue
            pending_total += view.pending_order_count
            if kept is not view.alerts:
                view = view.model_copy(update={
                    "alerts": kept, "alert_count": len(kept),
                    "unacknowledged_alert_count": sum(1 for a in kept if not a.acknowledged),
                    "alerts_by_severity": {s.value: sum(1 for a in kept if a.severity == s)
                                           for s in Severity},
                    "highest_severity": max((a.severity for a in kept),
                                            key=lambda s: SEVERITY_RANK[s.value], default=None),
                    "has_contraindicated_combination": any(a.severity == Severity.CONTRAINDICATED
                                                           for a in kept)})
            rows.append(view)

    def worst_rank(view: PatientAlertView) -> int:
        return SEVERITY_RANK[view.highest_severity.value] if view.highest_severity else 0

    keys = {"severity": lambda v: (-worst_rank(v), -v.alert_count, v.patient_id),
            "alert_count": lambda v: (-v.alert_count, -worst_rank(v), v.patient_id),
            "renal_function": lambda v: (v.renal.primary_clearance_ml_min, v.patient_id),
            "qt_risk": lambda v: (-v.qt_risk_score, v.patient_id),
            "patient_id": lambda v: (v.patient_id,)}
    rows.sort(key=keys[sort_by])
    window, meta = paginate(rows, page, page_size)

    all_alerts = [a for v in rows for a in v.alerts]
    counts = sorted((v.alert_count for v in rows), reverse=True)
    majors = [a for a in all_alerts if SEVERITY_RANK[a.severity.value] >= SEVERITY_RANK["MAJOR"]]
    overridden = sum(1 for a in majors if a.acknowledged)
    low_value = sum(1 for a in all_alerts if a.severity in (Severity.MINOR, Severity.MODERATE))
    p90_index = int(0.9 * (len(counts) - 1)) if counts else 0
    summary = {
        "patients_screened": len(rows),
        "patients_with_alerts": sum(1 for v in rows if v.alert_count),
        "alerts_total": len(all_alerts),
        "by_type": {t.value: sum(1 for a in all_alerts if a.alert_type == t) for t in AlertType
                    if any(a.alert_type == t for a in all_alerts)},
        "by_severity": {s.value: sum(1 for a in all_alerts if a.severity == s) for s in Severity},
        "patients_with_contraindicated_combination": sum(1 for v in rows
                                                         if v.has_contraindicated_combination),
        "mean_alerts_per_patient": round(len(all_alerts) / len(rows), 2) if rows else 0.0,
        "override_rate": round(overridden / len(majors), 4) if majors else 0.0,
        "major_or_worse_alerts": len(majors),
        "alert_burden": {
            "burden_threshold": settings.alert_burden_threshold,
            "patients_above_burden_threshold": sum(1 for c in counts
                                                   if c >= settings.alert_burden_threshold),
            "max_alerts_single_patient": counts[0] if counts else 0,
            "alerts_per_patient_p90": counts[len(counts) - 1 - p90_index] if counts else 0,
            "low_value_alert_share": round(low_value / len(all_alerts), 4) if all_alerts else 0.0,
            "alerts_per_100_pending_orders": round(100 * len(all_alerts) / pending_total, 1)
            if pending_total else 0.0,
            "acknowledged_alerts": sum(1 for a in all_alerts if a.acknowledged),
            "unacknowledged_alerts": sum(1 for a in all_alerts if not a.acknowledged)},
    }
    return AlertPage(as_of=now, data=window, pagination=meta, summary=summary)


@app.post("/api/v1/prescriptions/check", response_model=CheckResponse, tags=["pharmacy"])
def check_prescription(req: CheckRequest, actor: Annotated[str, Depends(require_api_key)]) -> CheckResponse:
    engine = state.engine
    payload_hash = hashlib.sha256(
        json.dumps(req.model_dump(mode="json"), sort_keys=True).encode("utf-8")).hexdigest()
    cached = state.idempotency.get(str(req.request_id))
    if cached is not None:
        previous_hash, previous = cached
        if previous_hash != payload_hash:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED",
                            "This request_id was already used with a different payload.",
                            {"request_id": str(req.request_id)})
        return previous.model_copy(update={"idempotent_replay": True})

    now = utcnow()
    with engine.lock:
        patient = engine.patients.get(req.patient_id)
        if patient is None:
            raise api_error(404, "PATIENT_NOT_FOUND", "No such patient.", {"patient_id": req.patient_id})
        drug = engine.drugs.get(req.drug_id)
        if drug is None:
            raise api_error(404, "DRUG_NOT_FOUND", "No such drug.", {"drug_id": req.drug_id})
        order = None
        if req.order_id is not None:
            order = engine.orders.get(req.order_id)
            if order is None:
                raise api_error(404, "ORDER_NOT_FOUND", "No such order.", {"order_id": req.order_id})
            if order.patient_id != req.patient_id:
                raise api_error(422, "ORDER_PATIENT_MISMATCH", "The order belongs to another patient.",
                                {"order_patient_id": order.patient_id})
        if patient.status != "ACTIVE":
            raise api_error(409, "PATIENT_NOT_ACTIVE", "The patient is discharged.",
                            {"status": patient.status})
        if req.route not in drug.routes:
            raise api_error(422, "ROUTE_NOT_LICENSED", "The route is not licensed for this drug.",
                            {"requested": req.route, "licensed_routes": drug.routes})
        if len(patient.current_medications) >= settings.max_regimen_size:
            raise api_error(413, "REGIMEN_TOO_LARGE",
                            f"At most {settings.max_regimen_size} concurrent medications are screened.",
                            {"current": len(patient.current_medications)})

        profile = build_renal_profile(patient, now)
        clearance, equation = clearance_for(drug, patient, profile)
        band = band_for(drug, clearance)
        candidate = Candidate(drug_id=req.drug_id, dose_mg=req.dose_mg,
                              frequency_per_day=req.frequency_per_day, route=req.route,
                              first_dose_at=req.first_dose_at or now, source_order_id=req.order_id,
                              acknowledged=False)
        alerts = engine.screen(patient, profile, candidate, patient.current_medications, now)
        recommendation = recommend_dose(drug, patient, profile)
        decision = decide(alerts, recommendation)
        plan = monitoring_plan(alerts, drug, patient, recommendation)
        drugs_after = engine.regimen_drugs(patient.current_medications) + [drug]
        score, _ = qt_risk_score(patient, drugs_after)

        committed = False
        override = OverrideRecord(applied=False, pharmacist_id=req.pharmacist_id, reason=None,
                                  overridden_decision=None)
        if req.mode == "COMMIT":
            if decision == Decision.BLOCK:
                raise api_error(409, "BLOCKED_ORDER",
                                "A contraindicated alert is a hard stop and cannot be overridden here.",
                                {"decision": decision.value,
                                 "contraindicated": [a.alert_type.value for a in alerts
                                                     if a.severity == Severity.CONTRAINDICATED]})
            if order is not None and order.status != "PENDING_VERIFICATION":
                raise api_error(409, "ORDER_ALREADY_COMMITTED", "The order is no longer pending.",
                                {"order_id": order.order_id, "status": order.status})
            if decision in (Decision.PHARMACIST_REVIEW, Decision.MODIFY_DOSE) and not req.override_reason:
                raise api_error(409, "OVERRIDE_REQUIRED",
                                "This decision needs a documented pharmacist override before it commits.",
                                {"decision": decision.value,
                                 "alerts": [a.alert_type.value for a in alerts
                                            if a.severity == Severity.MAJOR]})
            patient.current_medications.append(MedicationEntry(
                drug_id=req.drug_id, dose_mg=req.dose_mg, frequency_per_day=req.frequency_per_day,
                route=req.route, started_on=now.date()))
            if order is not None:
                engine.orders[order.order_id] = order.model_copy(update={
                    "status": "ACTIVE", "acknowledged": True,
                    "acknowledged_by": req.pharmacist_id or "unattributed",
                    "override_reason": req.override_reason})
            if req.override_reason:
                override = OverrideRecord(applied=True, pharmacist_id=req.pharmacist_id,
                                          reason=req.override_reason, overridden_decision=decision)
                engine.override_log.append({
                    "request_id": str(req.request_id), "patient_id": req.patient_id,
                    "drug_id": req.drug_id, "order_id": req.order_id, "decision": decision.value,
                    "pharmacist_id": req.pharmacist_id, "reason": req.override_reason,
                    "recorded_at": now.isoformat(), "actor": actor})
            committed = True

    ordered = OrderedRegimen(dose_mg=req.dose_mg, frequency_per_day=req.frequency_per_day,
                             interval_hours=round(24.0 / req.frequency_per_day, 2),
                             daily_dose_mg=round(req.dose_mg * req.frequency_per_day, 4), route=req.route,
                             first_dose_at=candidate.first_dose_at)
    response = CheckResponse(
        request_id=req.request_id, idempotent_replay=False, mode=req.mode, committed=committed,
        evaluated_at=now, patient_id=req.patient_id, order_id=req.order_id, drug_id=req.drug_id,
        generic_name=drug.generic_name, drug_class=drug.drug_class, renal=profile,
        clearance_used_ml_min=round(clearance, 2), clearance_equation=equation,
        renal_dose_basis=drug.renal_dose_basis,
        renal_band=renal_band_label(clearance, patient.dialysis.on_dialysis), renal_action=band.action,
        ordered=ordered, recommended=recommendation, decision=decision,
        highest_severity=max((a.severity for a in alerts), key=lambda s: SEVERITY_RANK[s.value],
                             default=None),
        alert_count=len(alerts),
        alerts=sorted(alerts, key=lambda a: (-SEVERITY_RANK[a.severity.value], a.alert_type.value)),
        monitoring_plan=plan, qt_risk_score=score, qt_risk_band=qt_band(score),
        serotonin_load=sum(d.serotonergic_activity for d in drugs_after),
        anticholinergic_burden=sum(d.anticholinergic_burden for d in drugs_after),
        nephrotoxin_count=sum(1 for d in drugs_after if d.nephrotoxic), override=override)
    state.idempotency.put(str(req.request_id), (payload_hash, response))
    logger.info("check %s patient=%s drug=%s decision=%s alerts=%d mode=%s committed=%s actor=%s",
                req.request_id, req.patient_id, req.drug_id, decision.value, len(alerts), req.mode,
                committed, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
