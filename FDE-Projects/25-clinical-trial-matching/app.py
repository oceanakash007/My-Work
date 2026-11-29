"""
app.py -- Clinical Trial Patient Matching
=========================================

FastAPI + Pydantic v2 research-prescreening service that matches
de-identified patient records against structured trial eligibility criteria
and creates prescreen referrals to trial sites. It is decision support for
research staff, not an enrolment decision: every match must be confirmed by
the site investigator at a consented screening visit.

* **Criteria engine.** Each inclusion or exclusion criterion evaluates to
  MET, NOT_MET or UNKNOWN with a plain-language explanation. Supported
  types: age (with HIPAA top-coding at 90), sex, ICD-10-CM code sets with
  prefix matching and optional onset windows (for example MI within 90
  days), AJCC stage groups, ECOG with an assessment window, labs with
  absolute limits or multiples of the reporting lab's ULN (with a
  liver-metastasis allowance for ALT/AST), eGFR from the CKD-EPI 2021
  race-free creatinine equation, biomarker results and numeric scores
  (PD-L1 TPS), prior lines of therapy, required or excluded drug classes
  (optionally within N days), washout since the last systemic therapy, and
  pregnancy or breastfeeding. A lab, ECOG or eGFR older than the
  criterion's window is UNKNOWN (re-test needed), never silently used.
  When outside treatment records are pending, the recorded line count is
  a lower bound and drug-class absences are UNKNOWN.
* **Categories.** ELIGIBLE (every criterion MET), POTENTIALLY_ELIGIBLE
  (no NOT_MET, at least one UNKNOWN; the UNKNOWNs become a to-do list) or
  INELIGIBLE (any NOT_MET).
* **Score.** criteria_score = 100 x (weight MET + 0.5 x weight UNKNOWN) /
  total weight; logistics_score = 100 x (1 - 0.5 x d / travel limit) for
  the nearest open site with slots within the patient's travel preference,
  else 0; match_score = 0.85 x criteria + 0.15 x logistics, multiplied by
  0.4 for INELIGIBLE pairs so they never outrank a possible match.
* **Referrals.** PREVIEW or COMMIT a prescreen referral for patient + trial
  + site with consent status. COMMIT reserves one screening slot at the
  site (slots_remaining decreases) and is visible in the matches listing.

Endpoints
---------
GET  /api/v1/patients/matches   Patient-trial matches with filters, per-trial counts and top failing criteria.
POST /api/v1/referrals          Create a prescreen referral (PREVIEW, or COMMIT to reserve a site slot).
GET  /health                    Liveness and readiness.
"""

import hashlib
import hmac
import json
import logging
import math
import re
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
DEV_API_KEY = "dev-trials-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``TRIALS_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="TRIALS_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set TRIALS_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Clinical Trial Patient Matching"
    dataset_path: Path = BASE_DIR / "trial_prescreen.json"
    evaluation_date: date | None = Field(default=None, description="Screen as of this date; default: dataset extract date")
    unknown_credit: float = Field(default=0.5, ge=0, le=1)
    logistics_weight: float = Field(default=0.15, ge=0, le=0.5)
    ineligible_score_factor: float = Field(default=0.4, ge=0, le=1)
    commit_requires_consent: bool = True


settings = Settings()
logger = configure_logging("trials")

LabName = Literal["CREATININE", "ANC", "PLATELETS", "HEMOGLOBIN", "BILIRUBIN_TOTAL", "ALT", "AST", "HBA1C", "LVEF",
                  "NT_PROBNP", "POTASSIUM", "UACR"]
LAB_UNITS = {"CREATININE": "mg/dL", "ANC": "10^9/L", "PLATELETS": "10^9/L", "HEMOGLOBIN": "g/dL",
             "BILIRUBIN_TOTAL": "mg/dL", "ALT": "U/L", "AST": "U/L", "HBA1C": "%", "LVEF": "%",
             "NT_PROBNP": "pg/mL", "POTASSIUM": "mmol/L", "UACR": "mg/g"}
ULN_ANALYTES = {"BILIRUBIN_TOTAL", "ALT", "AST"}
BIOMARKER_RESULTS = {
    "EGFR": {"EX19DEL", "L858R", "EX20INS", "OTHER", "NEGATIVE"}, "ALK": {"POSITIVE", "NEGATIVE"},
    "KRAS": {"G12C", "G12D", "G12V", "OTHER", "WILDTYPE"}, "PD_L1_TPS": {"REPORTED"},
    "HER2": {"IHC_0", "IHC_1PLUS", "IHC_2PLUS_ISH_NEG", "IHC_2PLUS_ISH_POS", "IHC_3PLUS"},
    "ER": {"POSITIVE", "NEGATIVE"}, "BRCA": {"BRCA1", "BRCA2", "NEGATIVE"}, "MSI": {"MSI_H", "MSS"},
}
CriterionType = Literal["AGE", "SEX", "DIAGNOSIS", "DIAGNOSIS_ABSENT", "STAGE", "ECOG", "LAB", "EGFR", "BIOMARKER",
                        "PRIOR_LINES", "PRIOR_DRUG_CLASS", "PRIOR_DRUG_CLASS_ABSENT", "WASHOUT", "PREGNANCY"]
EXCLUSION_ONLY = {"DIAGNOSIS_ABSENT", "PRIOR_DRUG_CLASS_ABSENT", "PREGNANCY"}
CONTINUED_BACKBONE = {"ADT"}  # androgen deprivation continues through mCRPC trials and does not need a washout
LIVER_METS_PREFIX = "C787"
STAGE_RE = re.compile(r"^(0|I|II|III|IV)([A-C]?)$")
PHI_RE = re.compile(r"[\w.+-]+@[\w-]+\.\w|\b\d{3}-\d{2}-\d{4}\b|\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b|\b(MRN|DOB|SSN)\b",
                    re.IGNORECASE)
Status = Literal["MET", "NOT_MET", "UNKNOWN"]
Category = Literal["ELIGIBLE", "POTENTIALLY_ELIGIBLE", "INELIGIBLE"]


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class GeoArea(StrictModel):
    area_id: str = Field(pattern=r"^GA-[A-Z]{3}-\d{1,2}$")
    label: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    rural: bool


class Diagnosis(StrictModel):
    code: str = Field(pattern=r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$", description="ICD-10-CM")
    description: str = Field(max_length=200)
    onset_date: date | None


class Ecog(StrictModel):
    score: int = Field(ge=0, le=5)
    assessed_on: date


class LabResult(StrictModel):
    analyte: LabName
    value: float = Field(ge=0)
    unit: str
    uln: float | None = Field(default=None, gt=0)
    collected_on: date

    @model_validator(mode="after")
    def _units(self) -> "LabResult":
        if self.unit != LAB_UNITS[self.analyte]:
            raise ValueError(f"{self.analyte} must be reported in {LAB_UNITS[self.analyte]}")
        if self.analyte in ULN_ANALYTES and self.uln is None:
            raise ValueError(f"{self.analyte} requires the reporting lab's upper limit of normal (uln)")
        return self


class Biomarker(StrictModel):
    name: Literal["EGFR", "ALK", "KRAS", "PD_L1_TPS", "HER2", "ER", "BRCA", "MSI"]
    result: str
    value: float | None = None
    tested_on: date

    @model_validator(mode="after")
    def _result(self) -> "Biomarker":
        if self.result not in BIOMARKER_RESULTS[self.name]:
            raise ValueError(f"{self.name} result must be one of {sorted(BIOMARKER_RESULTS[self.name])}")
        if self.name == "PD_L1_TPS" and (self.value is None or not 0 <= self.value <= 100):
            raise ValueError("PD_L1_TPS requires a value between 0 and 100 (%)")
        return self


class Therapy(StrictModel):
    drug_class: str = Field(pattern=r"^[A-Z0-9_]{2,40}$")
    setting: Literal["METASTATIC", "ADJUVANT", "NEOADJUVANT", "CHEMORADIATION", "MAINTENANCE", "CHRONIC"]
    line: int | None = Field(default=None, ge=1, le=15)
    start_date: date
    end_date: date | None = None

    @model_validator(mode="after")
    def _dates(self) -> "Therapy":
        if self.end_date is not None and self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if self.line is not None and self.setting != "METASTATIC":
            raise ValueError("line numbers apply only to the METASTATIC setting")
        return self


class Patient(StrictModel):
    patient_id: str = Field(pattern=r"^PT-[0-9A-F]{10}$")
    age: int = Field(ge=0, le=90, description="Years; 90 means 90 or older (HIPAA Safe Harbor top-coding)")
    sex: Literal["F", "M"]
    area_id: str
    max_travel_km: float = Field(gt=0, le=2000)
    diagnoses: list[Diagnosis]
    cancer_stage: str | None = Field(default=None, pattern=r"^(0|I|II|III|IV)[A-C]?$")
    ecog: Ecog | None = None
    labs: list[LabResult]
    biomarkers: list[Biomarker]
    therapies: list[Therapy]
    outside_records_pending: bool
    pregnancy_status: Literal["NOT_APPLICABLE", "NOT_PREGNANT", "PREGNANT", "LACTATING", "UNKNOWN"]
    synthetic_cohort: str | None = None
    synthetic_eligible_trials: list[str] = Field(default_factory=list)
    synthetic_data_issues: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _consistency(self) -> "Patient":
        if self.sex == "M" and self.pregnancy_status in ("PREGNANT", "LACTATING", "NOT_PREGNANT"):
            raise ValueError("pregnancy_status for a male patient must be NOT_APPLICABLE or UNKNOWN")
        return self


class Site(StrictModel):
    site_id: str = Field(pattern=r"^SITE-[A-Z]{3}-\d{2}$")
    name: str
    city: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    status: Literal["OPEN", "CLOSED"]
    slots_total: int = Field(ge=0)
    slots_remaining: int = Field(ge=0)

    @model_validator(mode="after")
    def _slots(self) -> "Site":
        if self.slots_remaining > self.slots_total:
            raise ValueError("slots_remaining cannot exceed slots_total")
        return self


class Criterion(StrictModel):
    criterion_id: str = Field(pattern=r"^[IE]\d{1,2}$")
    kind: Literal["INCLUSION", "EXCLUSION"]
    type: CriterionType
    text: str = Field(min_length=3, max_length=300)
    weight: int = Field(default=1, ge=1, le=5)
    population: bool = False
    min_value: float | None = None
    max_value: float | None = None
    uln_multiple: float | None = Field(default=None, gt=0)
    uln_multiple_liver_mets: float | None = Field(default=None, gt=0)
    analyte: LabName | None = None
    max_age_days: int | None = Field(default=None, ge=1, le=730)
    codes: list[str] | None = None
    within_days: int | None = Field(default=None, ge=1, le=36500)
    sexes: list[Literal["F", "M"]] | None = None
    stages: list[str] | None = None
    biomarker: Literal["EGFR", "ALK", "KRAS", "PD_L1_TPS", "HER2", "ER", "BRCA", "MSI"] | None = None
    allowed_results: list[str] | None = None
    drug_classes: list[str] | None = None

    @model_validator(mode="after")
    def _shape(self) -> "Criterion":
        bounds = self.min_value is not None or self.max_value is not None
        need = {"AGE": bounds, "SEX": bool(self.sexes), "DIAGNOSIS": bool(self.codes),
                "DIAGNOSIS_ABSENT": bool(self.codes), "STAGE": bool(self.stages),
                "ECOG": self.max_value is not None and self.max_age_days is not None,
                "LAB": self.analyte is not None and self.max_age_days is not None
                and (bounds or self.uln_multiple is not None),
                "EGFR": bounds and self.max_age_days is not None,
                "BIOMARKER": self.biomarker is not None and (bool(self.allowed_results) or bounds),
                "PRIOR_LINES": bounds, "PRIOR_DRUG_CLASS": bool(self.drug_classes),
                "PRIOR_DRUG_CLASS_ABSENT": bool(self.drug_classes), "WASHOUT": self.min_value is not None,
                "PREGNANCY": True}
        if not need[self.type]:
            raise ValueError(f"criterion {self.criterion_id} ({self.type}) is missing required parameters")
        if self.type in EXCLUSION_ONLY and self.kind != "EXCLUSION":
            raise ValueError(f"{self.type} criteria must be EXCLUSION criteria")
        if self.population and self.type != "DIAGNOSIS":
            raise ValueError("only DIAGNOSIS criteria can define the target population")
        if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
            raise ValueError("min_value cannot exceed max_value")
        if self.uln_multiple is not None and self.analyte not in ULN_ANALYTES:
            raise ValueError("uln_multiple applies only to bilirubin, ALT and AST")
        for code in self.codes or []:
            if not re.match(r"^[A-Z]([0-9][0-9A-Z]?(\.[0-9A-Z]{0,4})?)?$", code):
                raise ValueError(f"invalid ICD-10-CM prefix {code}")
        for stage in self.stages or []:
            if not STAGE_RE.match(stage):
                raise ValueError(f"invalid AJCC stage group {stage}")
        if self.biomarker and self.allowed_results:
            unknown = set(self.allowed_results) - BIOMARKER_RESULTS[self.biomarker]
            if unknown:
                raise ValueError(f"unknown {self.biomarker} results {sorted(unknown)}")
        return self


class Trial(StrictModel):
    trial_id: str = Field(pattern=r"^NCT-FICT-\d{4}$", description="Fictional NCT-style identifier")
    fictional: Literal[True]
    title: str
    phase: Literal["PHASE_1", "PHASE_2", "PHASE_3"]
    therapeutic_area: Literal["ONCOLOGY", "CARDIOMETABOLIC"]
    sponsor: str
    status: Literal["RECRUITING", "SUSPENDED", "ACTIVE_NOT_RECRUITING"]
    recruitment_target: int = Field(gt=0)
    enrolled: int = Field(ge=0)
    sites: list[Site] = Field(min_length=1)
    criteria: list[Criterion] = Field(min_length=1)

    @model_validator(mode="after")
    def _integrity(self) -> "Trial":
        if len({c.criterion_id for c in self.criteria}) != len(self.criteria):
            raise ValueError("criterion_id values must be unique")
        if len({s.site_id for s in self.sites}) != len(self.sites):
            raise ValueError("site_id values must be unique within a trial")
        if not any(c.population for c in self.criteria):
            raise ValueError("at least one DIAGNOSIS criterion must define the target population")
        if self.enrolled > self.recruitment_target:
            raise ValueError("enrolled cannot exceed recruitment_target")
        return self


# =========================================================================== #
# API models                                                                  #
# =========================================================================== #
class CriterionResult(BaseModel):
    criterion_id: str
    kind: str
    type: str
    text: str
    weight: int
    status: Status
    explanation: str


class SiteOption(BaseModel):
    site_id: str
    name: str
    city: str
    distance_km: float
    within_travel_limit: bool
    status: str
    slots_remaining: int
    available: bool


class Match(BaseModel):
    match_id: str
    patient_id: str
    trial_id: str
    trial_title: str
    phase: str
    therapeutic_area: str
    trial_status: str
    category: Category
    match_score: float
    criteria_score: float
    logistics_score: float
    criteria_met: int
    criteria_not_met: int
    criteria_unknown: int
    in_target_population: bool
    referable: bool
    nearest_available_site_id: str | None
    nearest_available_distance_km: float | None
    patient_biomarkers: list[str]
    failing: list[CriterionResult]
    unknown: list[CriterionResult]
    criteria: list[CriterionResult] | None = None
    sites: list[SiteOption]
    referral_id: str | None = None


class MatchPage(BaseModel):
    data: list[Match]
    pagination: PageMeta
    summary: dict[str, Any]


class ReferralRequest(StrictModel):
    idempotency_key: uuid.UUID
    mode: Literal["PREVIEW", "COMMIT"] = "PREVIEW"
    patient_id: str = Field(pattern=r"^PT-[0-9A-F]{10}$")
    trial_id: str = Field(pattern=r"^NCT-FICT-\d{4}$")
    site_id: str = Field(pattern=r"^SITE-[A-Z]{3}-\d{2}$")
    consent_status: Literal["NOT_YET_APPROACHED", "VERBAL_INTEREST", "CONSENTED_TO_CONTACT", "DECLINED"]
    referred_by_role: Literal["RESEARCH_COORDINATOR", "TREATING_PHYSICIAN", "NURSE_NAVIGATOR", "PRINCIPAL_INVESTIGATOR"]
    notes: str = Field(default="", max_length=500)


class Referral(BaseModel):
    referral_id: str | None
    patient_id: str
    trial_id: str
    site_id: str
    site_name: str
    distance_km: float
    within_travel_limit: bool
    category: Category
    match_score: float
    prescreen_status: Literal["PRESCREEN_ELIGIBLE", "PRESCREEN_PENDING_DATA"]
    referral_state: Literal["DRAFT", "SENT_TO_SITE"]
    consent_status: str
    referred_by_role: str
    outstanding_items: list[str]
    notes: str
    created_at: datetime
    created_by: str
    slots_remaining_after: int


class ReferralResponse(BaseModel):
    idempotency_key: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    referral: Referral
    warnings: list[str]
    disclaimer: str = ("Research prescreening decision support only. Eligibility must be confirmed by the site "
                       "investigator after informed consent; this is not an enrolment decision.")


# =========================================================================== #
# Criteria engine                                                             #
# =========================================================================== #
def ckd_epi_2021(scr_mg_dl: float, age: int, sex: str) -> float:
    """CKD-EPI 2021 race-free creatinine equation, mL/min/1.73 m2 (Inker et al., NEJM 2021)."""
    female = sex == "F"
    kappa, alpha = (0.7, -0.241) if female else (0.9, -0.302)
    ratio = scr_mg_dl / kappa
    return 142 * min(ratio, 1.0) ** alpha * max(ratio, 1.0) ** -1.200 * 0.9938 ** age * (1.012 if female else 1.0)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(math.sqrt(a))


def norm_code(code: str) -> str:
    return code.replace(".", "").upper()


def stage_matches(stage: str, allowed: list[str]) -> bool:
    m = STAGE_RE.match(stage)
    if not m:
        return False
    for a in allowed:
        am = STAGE_RE.match(a)
        if am and am.group(1) == m.group(1) and (not am.group(2) or am.group(2) == m.group(2)):
            return True
    return False


def fmt(value: float) -> str:
    return f"{value:g}"


def range_text(lo: float | None, hi: float | None, unit: str = "") -> str:
    u = f" {unit}" if unit else ""
    if lo is not None and hi is not None:
        return f"{fmt(lo)}-{fmt(hi)}{u}"
    return f">= {fmt(lo)}{u}" if lo is not None else f"<= {fmt(hi)}{u}"  # type: ignore[arg-type]


def in_range(value: float, lo: float | None, hi: float | None) -> bool:
    return (lo is None or value >= lo) and (hi is None or value <= hi)


class PatientView:
    """Per-patient indexes as of the evaluation date (future-dated entries are ignored)."""

    def __init__(self, p: Patient, as_of: date) -> None:
        self.p = p
        self.codes = [(norm_code(d.code), d) for d in p.diagnoses]
        self.labs: dict[str, LabResult] = {}
        for lab in p.labs:
            current = self.labs.get(lab.analyte)
            if lab.collected_on <= as_of and (current is None or lab.collected_on > current.collected_on):
                self.labs[lab.analyte] = lab
        self.bio: dict[str, Biomarker] = {}
        for b in p.biomarkers:
            current_b = self.bio.get(b.name)
            if b.tested_on <= as_of and (current_b is None or b.tested_on > current_b.tested_on):
                self.bio[b.name] = b
        self.therapies = [t for t in p.therapies if t.start_date <= as_of]
        self.lines = len({t.line for t in self.therapies if t.setting == "METASTATIC" and t.line})
        self.ecog = p.ecog if p.ecog and p.ecog.assessed_on <= as_of else None
        self.liver_mets = any(code.startswith(LIVER_METS_PREFIX) for code, _ in self.codes)
        self.tags = sorted(f"{b.name}:{b.result}" for b in self.bio.values())


class Matcher:
    def __init__(self, patients: list[Patient], trials: list[Trial], areas: list[GeoArea], as_of: date) -> None:
        self.as_of = as_of
        self.areas = {a.area_id: a for a in areas}
        self.patients: dict[str, Patient] = {}
        for p in patients:
            if p.patient_id in self.patients:
                raise ValueError(f"duplicate patient {p.patient_id}")
            if p.area_id not in self.areas:
                raise ValueError(f"{p.patient_id}: unknown area {p.area_id}")
            self.patients[p.patient_id] = p
        self.trials = {t.trial_id: t for t in trials}
        if len(self.trials) != len(trials):
            raise ValueError("duplicate trial id")
        self.views = {pid: PatientView(p, as_of) for pid, p in self.patients.items()}
        self.slots = {(t.trial_id, s.site_id): s.slots_remaining for t in trials for s in t.sites}
        self.site_ids = {s.site_id for t in trials for s in t.sites}
        self.lock = threading.RLock()
        self.matches: dict[tuple[str, str], Match] = {}
        self.referrals: dict[str, Referral] = {}
        self.active_referrals: dict[tuple[str, str], str] = {}
        self._dist: dict[tuple[str, str], float] = {}

    # ---- single criterion ---------------------------------------------- #
    def check(self, v: PatientView, c: Criterion) -> tuple[Status, str]:
        p, ty, as_of = v.p, c.type, self.as_of
        lo, hi = c.min_value, c.max_value
        if ty == "AGE":
            if p.age >= 90 and hi is not None and hi >= 90:
                return "UNKNOWN", f"Age recorded as 90 or older (top-coded); cannot confirm {range_text(lo, hi)} years."
            shown = "90 or older (top-coded)" if p.age >= 90 else str(p.age)
            ok = in_range(p.age, lo, hi)
            return ("MET" if ok else "NOT_MET"), f"Age {shown}; required {range_text(lo, hi)} years."
        if ty == "SEX":
            ok = p.sex in (c.sexes or [])
            return ("MET" if ok else "NOT_MET"), f"Sex {p.sex}; required {'/'.join(c.sexes or [])}."
        if ty in ("DIAGNOSIS", "DIAGNOSIS_ABSENT"):
            prefixes = [norm_code(x) for x in c.codes or []]
            hits = [d for code, d in v.codes if any(code.startswith(px) for px in prefixes)]
            undated: list[Diagnosis] = []
            if c.within_days is not None:
                recent = [d for d in hits if d.onset_date and 0 <= (as_of - d.onset_date).days <= c.within_days]
                undated = [d for d in hits if d.onset_date is None]
            else:
                recent = hits
            window = f" within {c.within_days} days" if c.within_days else ""
            listed = ", ".join(f"{d.code} ({d.description})" for d in recent[:3])
            if not recent and undated:
                return "UNKNOWN", f"{undated[0].code} is recorded without an onset date; cannot apply the{window} window."
            if ty == "DIAGNOSIS":
                if recent:
                    return "MET", f"{listed} matches {'/'.join(c.codes or [])}{window}."
                older = f" ({hits[0].code} is outside the window)" if hits else ""
                return "NOT_MET", f"No diagnosis matching {'/'.join(c.codes or [])}{window}{older}."
            if recent:
                return "NOT_MET", f"Exclusionary diagnosis {listed}{window}."
            older = f"; {hits[0].code} onset {hits[0].onset_date} is outside the window" if hits else ""
            return "MET", f"No diagnosis matching {'/'.join(c.codes or [])}{window}{older}."
        if ty == "STAGE":
            if not p.cancer_stage:
                return "UNKNOWN", "No cancer stage recorded."
            ok = stage_matches(p.cancer_stage, c.stages or [])
            return ("MET" if ok else "NOT_MET"), f"Stage {p.cancer_stage}; allowed {', '.join(c.stages or [])}."
        if ty == "ECOG":
            if v.ecog is None:
                return "UNKNOWN", "No ECOG performance status documented."
            age = (as_of - v.ecog.assessed_on).days
            if age > (c.max_age_days or 0):
                return "UNKNOWN", (f"ECOG {v.ecog.score} was assessed {age} days ago ({v.ecog.assessed_on}); the window is "
                                   f"{c.max_age_days} days. Reassess.")
            ok = v.ecog.score <= (hi or 0)
            return ("MET" if ok else "NOT_MET"), f"ECOG {v.ecog.score} on {v.ecog.assessed_on}; required 0-{fmt(hi or 0)}."
        if ty in ("LAB", "EGFR"):
            analyte = c.analyte if ty == "LAB" else "CREATININE"
            lab = v.labs.get(analyte)  # type: ignore[arg-type]
            label = "eGFR (creatinine)" if ty == "EGFR" else analyte
            if lab is None:
                return "UNKNOWN", f"No {analyte} result on file; order the test."
            age = (as_of - lab.collected_on).days
            if age > (c.max_age_days or 0):
                return "UNKNOWN", (f"Most recent {analyte} ({fmt(lab.value)} {lab.unit} on {lab.collected_on}) is {age} days "
                                   f"old; the window is {c.max_age_days} days. Repeat the test.")
            if ty == "EGFR":
                egfr = ckd_epi_2021(lab.value, p.age, p.sex)
                ok = in_range(egfr, lo, hi)
                return ("MET" if ok else "NOT_MET"), (
                    f"{label} {egfr:.1f} mL/min/1.73 m2 from creatinine {fmt(lab.value)} mg/dL on {lab.collected_on} "
                    f"(CKD-EPI 2021, age {p.age}, sex {p.sex}); required {range_text(lo, hi)}.")
            parts = []
            if c.uln_multiple is not None:
                if lab.uln is None:
                    return "UNKNOWN", f"{analyte} reported without an upper limit of normal."
                mult, note = c.uln_multiple, ""
                if v.liver_mets and c.uln_multiple_liver_mets is not None:
                    mult, note = c.uln_multiple_liver_mets, " with the liver-metastasis allowance"
                limit = mult * lab.uln
                if lab.value > limit:
                    return "NOT_MET", (f"{analyte} {fmt(lab.value)} {lab.unit} on {lab.collected_on} exceeds "
                                       f"{fmt(round(limit, 2))} ({fmt(mult)} x ULN {fmt(lab.uln)}){note}.")
                parts.append(f"<= {fmt(round(limit, 2))} ({fmt(mult)} x ULN {fmt(lab.uln)}){note}")
            if lo is not None or hi is not None:
                if not in_range(lab.value, lo, hi):
                    return "NOT_MET", (f"{analyte} {fmt(lab.value)} {lab.unit} on {lab.collected_on}; required "
                                       f"{range_text(lo, hi, lab.unit)}.")
                parts.append(range_text(lo, hi, lab.unit))
            return "MET", f"{analyte} {fmt(lab.value)} {lab.unit} on {lab.collected_on} meets {' and '.join(parts)}."
        if ty == "BIOMARKER":
            b = v.bio.get(c.biomarker or "")
            if b is None:
                return "UNKNOWN", f"{c.biomarker} not tested or no result on file; request testing."
            if c.allowed_results and b.result not in c.allowed_results:
                return "NOT_MET", f"{b.name} {b.result} ({b.tested_on}); required {' or '.join(c.allowed_results)}."
            if lo is not None or hi is not None:
                if b.value is None:
                    return "UNKNOWN", f"{b.name} reported without a numeric value."
                if not in_range(b.value, lo, hi):
                    return "NOT_MET", f"{b.name} {fmt(b.value)} ({b.tested_on}); required {range_text(lo, hi)}."
                return "MET", f"{b.name} {fmt(b.value)} ({b.tested_on}) meets {range_text(lo, hi)}."
            return "MET", f"{b.name} {b.result} ({b.tested_on})."
        if ty == "PRIOR_LINES":
            n, pending = v.lines, p.outside_records_pending
            need = range_text(lo, hi)
            if hi is not None and n > hi:
                return "NOT_MET", f"{n} recorded line(s) for advanced disease; allowed {need}."
            if lo is not None and n < lo:
                if pending:
                    return "UNKNOWN", f"{n} recorded line(s), required {need}; outside treatment records are pending."
                return "NOT_MET", f"{n} recorded line(s) for advanced disease; required {need}."
            if pending and hi is not None:
                return "UNKNOWN", f"{n} recorded line(s) within {need}, but outside records are pending and may add lines."
            return "MET", f"{n} line(s) for advanced disease; required {need}."
        if ty in ("PRIOR_DRUG_CLASS", "PRIOR_DRUG_CLASS_ABSENT"):
            wd, classes = c.within_days, set(c.drug_classes or [])
            hits = [t for t in v.therapies if t.drug_class in classes
                    and (wd is None or t.end_date is None or (as_of - t.end_date).days <= wd)]
            window = f" within {wd} days" if wd else ""
            names = "/".join(sorted(classes))
            found = ", ".join(f"{t.drug_class} ({t.setting.lower()}, "
                              f"{'ongoing' if t.end_date is None else 'ended ' + t.end_date.isoformat()})" for t in hits[:3])
            pending = p.outside_records_pending
            if ty == "PRIOR_DRUG_CLASS":
                if hits:
                    return "MET", f"Found {found}."
                if pending:
                    return "UNKNOWN", f"No {names}{window} recorded; outside treatment records are pending."
                return "NOT_MET", f"No {names}{window} in the treatment history."
            if hits:
                return "NOT_MET", f"Excluded prior therapy: {found}."
            if pending:
                return "UNKNOWN", f"No {names}{window} recorded, but outside treatment records are pending."
            return "MET", f"No {names}{window} in the treatment history."
        if ty == "WASHOUT":
            systemic = [t for t in v.therapies if t.setting != "CHRONIC" and t.drug_class not in CONTINUED_BACKBONE]
            if not systemic:
                if p.outside_records_pending:
                    return "UNKNOWN", "No systemic therapy recorded; outside treatment records are pending."
                return "MET", "No prior systemic anticancer therapy."
            ongoing = [t for t in systemic if t.end_date is None or t.end_date > as_of]
            if ongoing:
                return "NOT_MET", f"Currently receiving {', '.join(sorted({t.drug_class for t in ongoing}))}."
            last = max(t.end_date for t in systemic if t.end_date)  # type: ignore[type-var]
            days = (as_of - last).days
            ok = days >= (lo or 0)
            return ("MET" if ok else "NOT_MET"), f"Last systemic therapy ended {last} ({days} days ago); required >= {fmt(lo or 0)} days."
        # PREGNANCY
        status = p.pregnancy_status
        if status in ("PREGNANT", "LACTATING"):
            return "NOT_MET", f"Pregnancy status {status}."
        if status == "UNKNOWN":
            return "UNKNOWN", "Pregnancy status not documented; a pregnancy test is required at screening."
        return "MET", f"Pregnancy status {status}."

    # ---- logistics ------------------------------------------------------- #
    def distance(self, area_id: str, site: Site) -> float:
        key = (area_id, site.site_id)
        if key not in self._dist:
            a = self.areas[area_id]
            self._dist[key] = haversine_km(a.lat, a.lon, site.lat, site.lon)
        return self._dist[key]

    def logistics(self, p: Patient, trial: Trial) -> tuple[list[SiteOption], SiteOption | None, float]:
        options = []
        for s in trial.sites:
            d = self.distance(p.area_id, s)
            remaining = self.slots[(trial.trial_id, s.site_id)]
            options.append(SiteOption(site_id=s.site_id, name=s.name, city=s.city, distance_km=round(d, 1),
                                      within_travel_limit=d <= p.max_travel_km, status=s.status,
                                      slots_remaining=remaining, available=s.status == "OPEN" and remaining > 0))
        options.sort(key=lambda o: o.distance_km)
        best = next((o for o in options if o.available and o.within_travel_limit), None)
        score = 100 * (1 - 0.5 * best.distance_km / p.max_travel_km) if best else 0.0
        return options, best, round(max(0.0, score), 1)

    def scored(self, match: Match, p: Patient, trial: Trial) -> Match:
        sites, best, logistics = self.logistics(p, trial)
        w = settings.logistics_weight
        score = (1 - w) * match.criteria_score + w * logistics
        if match.category == "INELIGIBLE":
            score *= settings.ineligible_score_factor
        return match.model_copy(update={
            "sites": sites, "logistics_score": logistics, "match_score": round(score, 1),
            "nearest_available_site_id": best.site_id if best else None,
            "nearest_available_distance_km": best.distance_km if best else None,
            "referable": match.category != "INELIGIBLE" and trial.status == "RECRUITING" and best is not None})

    # ---- pair evaluation ------------------------------------------------- #
    def evaluate(self, patient_id: str, trial_id: str) -> Match:
        v, trial = self.views[patient_id], self.trials[trial_id]
        results = []
        for c in trial.criteria:
            status, why = self.check(v, c)
            results.append(CriterionResult(criterion_id=c.criterion_id, kind=c.kind, type=c.type, text=c.text,
                                           weight=c.weight, status=status, explanation=why))
        total = sum(r.weight for r in results)
        met = sum(r.weight for r in results if r.status == "MET")
        unk = sum(r.weight for r in results if r.status == "UNKNOWN")
        failing = [r for r in results if r.status == "NOT_MET"]
        unknown = [r for r in results if r.status == "UNKNOWN"]
        category: Category = "INELIGIBLE" if failing else ("POTENTIALLY_ELIGIBLE" if unknown else "ELIGIBLE")
        population = all(r.status == "MET" for r, c in zip(results, trial.criteria) if c.population)
        match = Match(
            match_id=f"{patient_id}:{trial_id}", patient_id=patient_id, trial_id=trial_id, trial_title=trial.title,
            phase=trial.phase, therapeutic_area=trial.therapeutic_area, trial_status=trial.status,
            category=category, match_score=0.0, criteria_score=round(100 * (met + settings.unknown_credit * unk) / total, 1),
            logistics_score=0.0, criteria_met=sum(1 for r in results if r.status == "MET"),
            criteria_not_met=len(failing), criteria_unknown=len(unknown), in_target_population=population,
            referable=False, nearest_available_site_id=None, nearest_available_distance_km=None,
            patient_biomarkers=v.tags, failing=failing, unknown=unknown, criteria=results, sites=[],
            referral_id=self.active_referrals.get((patient_id, trial_id)))
        return self.scored(match, v.p, trial)

    def evaluate_all(self) -> None:
        for pid in self.patients:
            for tid in self.trials:
                self.matches[(pid, tid)] = self.evaluate(pid, tid)

    def commit_referral(self, ref: Referral) -> None:
        key = (ref.trial_id, ref.site_id)
        self.slots[key] -= 1
        self.referrals[ref.referral_id] = ref  # type: ignore[index]
        self.active_referrals[(ref.patient_id, ref.trial_id)] = ref.referral_id  # type: ignore[assignment]
        trial = self.trials[ref.trial_id]
        for pid, p in self.patients.items():
            m = self.matches[(pid, ref.trial_id)]
            update = {"referral_id": ref.referral_id} if pid == ref.patient_id else {}
            self.matches[(pid, ref.trial_id)] = self.scored(m.model_copy(update=update), p, trial)


# =========================================================================== #
# App wiring                                                                  #
# =========================================================================== #
class AppState:
    matcher: Matcher
    idempotency: IdempotencyCache
    started_at: datetime
    metadata: dict[str, Any]


state = AppState()


def resolve_as_of(raw: dict[str, Any]) -> date:
    if settings.evaluation_date:
        return settings.evaluation_date
    anchor = raw.get("metadata", {}).get("anchor_utc")
    if anchor:
        return datetime.fromisoformat(str(anchor).replace("Z", "+00:00")).astimezone(timezone.utc).date()
    return utcnow().date()


@asynccontextmanager
async def lifespan(_: FastAPI):
    raw = load_dataset(settings.dataset_path)
    matcher = Matcher(parse_rows(Patient, raw, "patients"), parse_rows(Trial, raw, "trials"),
                      parse_rows(GeoArea, raw, "geo_areas"), resolve_as_of(raw))
    started = time.perf_counter()
    matcher.evaluate_all()
    state.matcher = matcher
    state.idempotency = IdempotencyCache()
    state.started_at = utcnow()
    state.metadata = raw.get("metadata", {})
    eligible = sum(1 for m in matcher.matches.values() if m.category == "ELIGIBLE")
    logger.info("Evaluated %d patient-trial pairs as of %s in %.1fs (%d eligible)", len(matcher.matches),
                matcher.as_of, time.perf_counter() - started, eligible)
    yield


app = FastAPI(title=settings.app_name, version=settings.app_version, lifespan=lifespan,
              responses={401: {"model": ErrorEnvelope}, 422: {"model": ErrorEnvelope}, 429: {"model": ErrorEnvelope}})
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    m = state.matcher
    return {"status": "ok", "version": settings.app_version, "dataset": state.metadata.get("dataset"),
            "schema_version": state.metadata.get("schema_version"), "as_of": m.as_of.isoformat(),
            "data_age_days": (utcnow().date() - m.as_of).days, "patients": len(m.patients),
            "trials": len(m.trials), "matches": len(m.matches), "referrals": len(m.referrals),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


@app.get("/api/v1/patients/matches", response_model=MatchPage, tags=["matching"])
def list_matches(
    _: Annotated[str, Depends(require_api_key)],
    trial_id: Annotated[str | None, Query(max_length=20)] = None,
    patient_id: Annotated[str | None, Query(max_length=20)] = None,
    category: Annotated[list[Category] | None, Query()] = None,
    min_score: Annotated[float | None, Query(ge=0, le=100)] = None,
    site: Annotated[str | None, Query(max_length=20, description="Site id; patient must be within travel range")] = None,
    biomarker: Annotated[str | None, Query(max_length=40, description="NAME or NAME:RESULT, e.g. EGFR:L858R")] = None,
    therapeutic_area: Annotated[Literal["ONCOLOGY", "CARDIOMETABOLIC"] | None, Query()] = None,
    referable_only: Annotated[bool, Query()] = False,
    target_population_only: Annotated[bool, Query(description="Only pairs whose population diagnosis is MET")] = True,
    include_criteria: Annotated[bool, Query()] = False,
    sort_by: Annotated[Literal["score", "distance", "unknowns", "patient_id", "trial_id"], Query()] = "score",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> MatchPage:
    m = state.matcher
    if trial_id and trial_id not in m.trials:
        raise api_error(404, "TRIAL_NOT_FOUND", f"Unknown trial {trial_id}.")
    if patient_id and patient_id not in m.patients:
        raise api_error(404, "PATIENT_NOT_FOUND", f"Unknown patient {patient_id}.")
    if site and site not in m.site_ids:
        raise api_error(404, "SITE_NOT_FOUND", f"Unknown site {site}.")
    bio_name = bio_result = None
    if biomarker:
        bio_name, _, bio_result = biomarker.upper().partition(":")
        if bio_name not in BIOMARKER_RESULTS or (bio_result and bio_result not in BIOMARKER_RESULTS[bio_name]):
            raise api_error(422, "INVALID_BIOMARKER_FILTER", "biomarker must be NAME or NAME:RESULT.",
                            {name: sorted(results) for name, results in BIOMARKER_RESULTS.items()})
    categories = set(category) if category else None
    with m.lock:
        candidates = list(m.matches.values())
        referral_count = len(m.referrals)
        refs_by_trial: dict[str, int] = defaultdict(int)
        for ref in m.referrals.values():
            refs_by_trial[ref.trial_id] += 1
        open_slots = {tid: sum(m.slots[(tid, s.site_id)] for s in t.sites if s.status == "OPEN")
                      for tid, t in m.trials.items()}
    rows: list[Match] = []
    for r in candidates:
        if trial_id and r.trial_id != trial_id:
            continue
        if patient_id and r.patient_id != patient_id:
            continue
        if target_population_only and not r.in_target_population:
            continue
        if categories and r.category not in categories:
            continue
        if min_score is not None and r.match_score < min_score:
            continue
        if therapeutic_area and r.therapeutic_area != therapeutic_area:
            continue
        if referable_only and not r.referable:
            continue
        if site and not any(o.site_id == site and o.within_travel_limit for o in r.sites):
            continue
        if bio_name and not any(t == f"{bio_name}:{bio_result}" if bio_result else t.startswith(bio_name + ":")
                                for t in r.patient_biomarkers):
            continue
        rows.append(r)
    keys = {"score": lambda r: (-r.match_score, r.criteria_unknown, r.match_id),
            "distance": lambda r: (r.nearest_available_distance_km is None, r.nearest_available_distance_km or 0.0,
                                   -r.match_score),
            "unknowns": lambda r: (r.criteria_unknown, -r.match_score, r.match_id),
            "patient_id": lambda r: (r.patient_id, r.trial_id), "trial_id": lambda r: (r.trial_id, -r.match_score)}
    rows.sort(key=keys[sort_by])
    per_trial: dict[str, dict[str, Any]] = {}
    failing: dict[tuple[str, str], int] = defaultdict(int)
    unknown_kinds: dict[str, int] = defaultdict(int)
    for r in rows:
        t = m.trials[r.trial_id]
        entry = per_trial.setdefault(r.trial_id, {
            "trial_id": r.trial_id, "phase": t.phase, "status": t.status, "eligible": 0, "potentially_eligible": 0,
            "ineligible": 0, "referable": 0, "open_slots": open_slots[r.trial_id],
            "recruitment_remaining": t.recruitment_target - t.enrolled, "referrals_committed": refs_by_trial[r.trial_id]})
        entry[r.category.lower()] += 1
        entry["referable"] += int(r.referable)
        for f in r.failing:
            failing[(r.trial_id, f.criterion_id)] += 1
        for u in r.unknown:
            crit = next(c for c in t.criteria if c.criterion_id == u.criterion_id)
            unknown_kinds[f"{crit.type}:{crit.analyte or crit.biomarker or 'ANY'}"] += 1
    texts = {(tid, c.criterion_id): c.text for tid, t in m.trials.items() for c in t.criteria}
    window, meta = paginate(rows, page, page_size)
    data = window if include_criteria else [r.model_copy(update={"criteria": None}) for r in window]
    return MatchPage(data=data, pagination=meta, summary={
        "as_of": m.as_of.isoformat(),
        "matches": len(rows),
        "by_category": {c: sum(1 for r in rows if r.category == c) for c in ("ELIGIBLE", "POTENTIALLY_ELIGIBLE", "INELIGIBLE")},
        "referable": sum(1 for r in rows if r.referable),
        "per_trial": [per_trial[k] for k in sorted(per_trial)],
        "top_failing_criteria": [{"trial_id": k[0], "criterion_id": k[1], "text": texts[k], "count": n}
                                 for k, n in sorted(failing.items(), key=lambda kv: (-kv[1], kv[0]))[:10]],
        "top_unknown_data": [{"criterion": k, "count": n}
                             for k, n in sorted(unknown_kinds.items(), key=lambda kv: (-kv[1], kv[0]))[:10]],
        "referrals_committed": referral_count,
    })


@app.post("/api/v1/referrals", response_model=ReferralResponse, tags=["referrals"])
def create_referral(req: ReferralRequest, actor: Annotated[str, Depends(require_api_key)]) -> ReferralResponse:
    fingerprint = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    cached = state.idempotency.get(str(req.idempotency_key))
    if cached is not None:
        prior_fp, prior = cached
        if prior_fp != fingerprint:
            raise api_error(409, "IDEMPOTENCY_KEY_REUSED", "This idempotency_key was used with a different payload.")
        return prior.model_copy(update={"idempotent_replay": True})
    if PHI_RE.search(req.notes):
        raise api_error(422, "NOTES_CONTAIN_IDENTIFIERS", "Notes appear to contain direct identifiers (email, phone, "
                        "SSN, MRN or DOB). Share only the minimum necessary information.")
    m = state.matcher
    commit = req.mode == "COMMIT"
    with m.lock:
        patient = m.patients.get(req.patient_id)
        if patient is None:
            raise api_error(404, "PATIENT_NOT_FOUND", f"Unknown patient {req.patient_id}.")
        trial = m.trials.get(req.trial_id)
        if trial is None:
            raise api_error(404, "TRIAL_NOT_FOUND", f"Unknown trial {req.trial_id}.")
        site = next((s for s in trial.sites if s.site_id == req.site_id), None)
        if site is None:
            raise api_error(404, "SITE_NOT_FOUND", f"{req.site_id} is not a site for {trial.trial_id}.",
                            {"trial_sites": [s.site_id for s in trial.sites]})
        if trial.status != "RECRUITING":
            raise api_error(409, "TRIAL_NOT_RECRUITING", f"{trial.trial_id} is {trial.status}.")
        if req.consent_status == "DECLINED":
            raise api_error(422, "CONSENT_DECLINED", "The patient declined research contact; do not refer.")
        match = m.evaluate(patient.patient_id, trial.trial_id)
        if match.category == "INELIGIBLE":
            raise api_error(422, "PATIENT_INELIGIBLE", "The patient fails one or more criteria.",
                            [{"criterion_id": f.criterion_id, "text": f.text, "explanation": f.explanation}
                             for f in match.failing])
        existing = m.active_referrals.get((patient.patient_id, trial.trial_id))
        if existing:
            raise api_error(409, "DUPLICATE_REFERRAL", f"An active referral already exists ({existing}).",
                            {"referral_id": existing})
        if site.status != "OPEN":
            raise api_error(409, "SITE_CLOSED", f"{site.site_id} is closed to new referrals for this trial.")
        remaining = m.slots[(trial.trial_id, site.site_id)]
        if remaining <= 0:
            alternatives = [{"site_id": o.site_id, "distance_km": o.distance_km, "slots_remaining": o.slots_remaining}
                            for o in match.sites if o.available]
            raise api_error(409, "SITE_FULL", f"{site.site_id} has no screening slots left.", {"alternatives": alternatives})
        if commit and settings.commit_requires_consent and req.consent_status != "CONSENTED_TO_CONTACT":
            raise api_error(422, "CONSENT_REQUIRED", "COMMIT requires consent_status CONSENTED_TO_CONTACT; use PREVIEW "
                            "until the patient agrees to be contacted by the research team.")
        option = next(o for o in match.sites if o.site_id == site.site_id)
        warnings = []
        if not option.within_travel_limit:
            warnings.append(f"SITE_BEYOND_TRAVEL_PREFERENCE: {option.distance_km} km exceeds the patient's "
                            f"{fmt(patient.max_travel_km)} km preference.")
        if match.category == "POTENTIALLY_ELIGIBLE":
            warnings.append(f"PENDING_DATA: {len(match.unknown)} criterion/criteria unresolved; see outstanding_items.")
        if req.consent_status != "CONSENTED_TO_CONTACT":
            warnings.append(f"CONSENT_PENDING: consent status is {req.consent_status}.")
        referral = Referral(
            referral_id=f"REF-{uuid.uuid4().hex[:12].upper()}" if commit else None, patient_id=patient.patient_id,
            trial_id=trial.trial_id, site_id=site.site_id, site_name=site.name, distance_km=option.distance_km,
            within_travel_limit=option.within_travel_limit, category=match.category, match_score=match.match_score,
            prescreen_status="PRESCREEN_ELIGIBLE" if match.category == "ELIGIBLE" else "PRESCREEN_PENDING_DATA",
            referral_state="SENT_TO_SITE" if commit else "DRAFT", consent_status=req.consent_status,
            referred_by_role=req.referred_by_role,
            outstanding_items=[f"{u.criterion_id}: {u.explanation}" for u in match.unknown], notes=req.notes,
            created_at=utcnow(), created_by=actor, slots_remaining_after=remaining - 1 if commit else remaining)
        if commit:
            m.commit_referral(referral)
    response = ReferralResponse(idempotency_key=req.idempotency_key, idempotent_replay=False, mode=req.mode,
                                committed=commit, referral=referral, warnings=warnings)
    state.idempotency.put(str(req.idempotency_key), (fingerprint, response))
    logger.info("referral %s mode=%s patient=%s trial=%s site=%s category=%s slots_left=%d actor=%s",
                referral.referral_id or "-", req.mode, patient.patient_id, trial.trial_id, site.site_id,
                match.category, referral.slots_remaining_after, actor)
    return response


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
