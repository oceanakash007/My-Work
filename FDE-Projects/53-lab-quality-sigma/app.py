"""
app.py -- Clinical Laboratory Analytical Quality, QC Design & Measurement Uncertainty
=====================================================================================

A service over a pathology network's analytical performance: 3,600 measurement
procedures -- one measurand on one analyser -- with thirty runs of internal quality
control at two or three levels, six external quality assessment events, a reference
interval transference study, a calibrator with an uncertainty of its own, and for a
fifth of them a method comparison against the site's reference analyser.

It computes what the laboratory is actually required to know. Imprecision comes from
the control results at the level nearest the medical decision point. Bias comes from
the peer group, because a control's assigned value is a property of the control lot
and not of the method. Those two give the sigma metric against the allowable total
error, and the sigma metric gives the critical systematic error that the control rules
have to catch. The rules' power functions are evaluated in closed form -- probability
of error detection, probability of false rejection -- and turned into the only number
that is about patients rather than about charts: the expected number of results
reported with an undetected error, from Parvin's formula.

The same statistics then answer the three questions an inspector asks. Is the control
chart stable, and if it moved, did it step or drift? What is the measurement
uncertainty, built up per ISO/TS 20914 from imprecision, uncorrected bias and the
calibrator? And do two analysers in the same laboratory agree at the concentration
where the clinical decision changes -- answered with Deming regression, because
ordinary least squares assumes the comparative method is error-free and reports
proportional bias that is not there.

The standards implemented are CLSI C24 for statistical quality control, the Westgard
multirule power functions, CLSI EP28-A3c for reference interval transference, CLSI
EP09 and Linnet's jackknife for method comparison, ISO/TS 20914 for uncertainty, and
the desirable specifications derived from within- and between-subject biological
variation.

Endpoints
---------
GET  /api/v1/procedures/performance  Per-procedure imprecision, bias, sigma, control
                                     power, patient risk, uncertainty and stability.
POST /api/v1/qc/design               Choose the cheapest control design that meets the
                                     detection, false-rejection and patient-risk
                                     targets; SIMULATE or COMMIT.
GET  /api/v1/methods/comparison      Deming regression between an analyser and its
                                     site's reference, with the bias at the decision
                                     level.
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
DEV_API_KEY = "dev-labq-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``LABQ_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="LABQ_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set LABQ_API_KEYS.")


class Settings(ServiceSettings):
    app_name: str = "Clinical Laboratory Analytical Quality, QC Design & Measurement Uncertainty"
    dataset_path: Path = BASE_DIR / "lab_quality.json"
    max_design_procedures: int = Field(default=600, ge=1, le=5000)
    max_replicates_per_level: int = Field(default=2, ge=1, le=4)
    max_runs_per_day: int = Field(default=6, ge=1, le=24)


settings = Settings()
logger = configure_logging("labq")

FLAGS = {
    "INSUFFICIENT_QC_POINTS": "A control level has too few results for its standard "
                              "deviation to mean anything.",
    "IMPRECISION_EXCEEDS_GOAL": "The coefficient of variation is above the desirable "
                                "specification derived from biological variation.",
    "BIAS_EXCEEDS_GOAL": "The deviation from the peer group is above the desirable "
                         "specification.",
    "TOTAL_ERROR_EXCEEDS_TEA": "Bias plus 1.65 times the imprecision is outside the "
                               "allowable total error.",
    "SIGMA_BELOW_THREE": "Below three sigma the method cannot be controlled; no "
                         "control rule will rescue it.",
    "SIGMA_WORLD_CLASS": "Six sigma or better: the control design can be relaxed.",
    "QC_RULE_UNDER_POWERED": "The rule in use would not reliably catch an error large "
                             "enough to matter.",
    "QC_RULE_OVER_REJECTING": "The rule rejects acceptable runs more often than the "
                              "policy allows, which costs reruns and credibility.",
    "QC_DESIGN_WASTEFUL": "A multirule on a six-sigma method buys nothing a single "
                          "limit rule would not.",
    "PATIENT_RISK_EXCEEDS_LIMIT": "Too many patient results would be reported with an "
                                  "undetected error before the control caught it.",
    "UNCERTAINTY_EXCEEDS_GOAL": "The expanded uncertainty is wider than the allowable "
                                "total error.",
    "CALIBRATOR_UNCERTAINTY_DOMINATES": "Most of the uncertainty comes down the "
                                        "traceability chain, so work on the analyser "
                                        "will not reduce it.",
    "WESTGARD_RULE_VIOLATION_IN_SERIES": "A limit rule was broken by the control "
                                         "results actually obtained.",
    "CONTROL_TREND_RULE_TRIPPED": "A trend rule was broken: a reason to look at the "
                                  "chart, not to stop the run.",
    "SHIFT_DETECTED": "The control mean stepped, and no reagent lot change explains it.",
    "TREND_DETECTED": "The control mean is drifting.",
    "REAGENT_LOT_SHIFT": "The control mean stepped at the declared reagent lot change.",
    "CONTROL_SD_EXCEEDS_ASSIGNED": "The analyser is noisier on this control than the "
                                   "lot's assigned standard deviation allows for.",
    "EQA_FAILURE": "The most recent external assessment was outside the acceptance "
                   "criteria.",
    "EQA_UNSUCCESSFUL_PERFORMANCE": "Two of the last three assessments failed, which "
                                    "is unsuccessful performance.",
    "REFERENCE_INTERVAL_NOT_VERIFIED": "The transference study failed: too many "
                                       "reference individuals fell outside the "
                                       "published interval.",
    "COMPARABILITY_FAILS_AT_DECISION_LEVEL": "This analyser and the site's reference "
                                             "disagree at the concentration where the "
                                             "clinical decision changes.",
    "PROPORTIONAL_BIAS_BETWEEN_ANALYSERS": "The Deming slope's confidence interval "
                                           "excludes one.",
}

SEVERITY_OF_FLAG = {
    "SIGMA_BELOW_THREE": "CRITICAL", "TOTAL_ERROR_EXCEEDS_TEA": "CRITICAL",
    "EQA_UNSUCCESSFUL_PERFORMANCE": "CRITICAL", "PATIENT_RISK_EXCEEDS_LIMIT": "CRITICAL",
    "IMPRECISION_EXCEEDS_GOAL": "HIGH", "BIAS_EXCEEDS_GOAL": "HIGH",
    "QC_RULE_UNDER_POWERED": "HIGH", "EQA_FAILURE": "HIGH",
    "WESTGARD_RULE_VIOLATION_IN_SERIES": "HIGH", "SHIFT_DETECTED": "HIGH",
    "UNCERTAINTY_EXCEEDS_GOAL": "HIGH",
    "COMPARABILITY_FAILS_AT_DECISION_LEVEL": "HIGH",
    "TREND_DETECTED": "MEDIUM", "REAGENT_LOT_SHIFT": "MEDIUM",
    "CONTROL_SD_EXCEEDS_ASSIGNED": "MEDIUM", "QC_RULE_OVER_REJECTING": "MEDIUM",
    "REFERENCE_INTERVAL_NOT_VERIFIED": "MEDIUM",
    "PROPORTIONAL_BIAS_BETWEEN_ANALYSERS": "MEDIUM",
    "INSUFFICIENT_QC_POINTS": "MEDIUM",
    "SIGMA_WORLD_CLASS": "LOW", "QC_DESIGN_WASTEFUL": "LOW",
    "CALIBRATOR_UNCERTAINTY_DOMINATES": "LOW", "CONTROL_TREND_RULE_TRIPPED": "LOW",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

def critical_label(design: "ControlDesignView") -> str:
    """How big, in control standard deviations, the error a rule must catch is.

    Below about four sigma it is smaller than the scatter the rules are looking
    through, and no rule and no number of measurements will find it reliably.
    """
    return f"{design.critical_systematic_error_sd:.2f} control standard deviations"


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Policy(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    target_detection_probability: float = Field(gt=0, lt=1)
    max_false_rejection: float = Field(gt=0, lt=1)
    max_unreliable_results_per_run: float = Field(gt=0)
    sigma_unacceptable: float = Field(gt=0)
    sigma_world_class: float = Field(gt=0)
    coverage_factor: float = Field(gt=0)
    minimum_qc_points: int = Field(ge=2)
    control_sd_ratio_limit: float = Field(gt=1)
    shift_significance: float = Field(gt=0, lt=1)
    trend_significance: float = Field(gt=0, lt=1)
    shift_materiality_sd: float = Field(gt=0)
    drift_materiality_sd: float = Field(gt=0)
    eqa_z_unacceptable: float = Field(gt=0)
    eqa_window_for_performance: int = Field(ge=1)
    eqa_failures_unsuccessful: int = Field(ge=1)
    reference_interval_specimens: int = Field(ge=1)
    reference_interval_max_outside: int = Field(ge=0)
    calibrator_dominance_share: float = Field(gt=0, le=1)
    total_error_coverage: float = Field(gt=0)
    desirable_imprecision_fraction: float = Field(gt=0, le=1)
    desirable_bias_fraction: float = Field(gt=0, le=1)
    control_measurement_cost: Decimal = Field(gt=0)
    rerun_cost: Decimal = Field(gt=0)
    sigma_basis: Literal["REGULATORY", "BIOLOGICAL"]
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class Analyte(StrictModel):
    analyte_id: str
    name: str
    unit: str
    within_subject_cv_pct: float = Field(gt=0)
    between_subject_cv_pct: float = Field(gt=0)
    desirable_imprecision_pct: float = Field(gt=0)
    desirable_bias_pct: float = Field(gt=0)
    desirable_total_error_pct: float = Field(gt=0)
    regulatory_total_error_pct: float = Field(gt=0)
    reference_low: float = Field(ge=0)
    reference_high: float = Field(gt=0)
    medical_decision_level: float = Field(gt=0)
    decimals: int = Field(ge=0, le=6)
    note: str


class Platform(StrictModel):
    platform_id: str
    name: str
    discipline: str
    imprecision_factor: float = Field(gt=0)
    panel: list[str] = Field(min_length=1)
    note: str


class Site(StrictModel):
    site_id: str
    name: str
    accreditation: str
    daily_requests: int = Field(ge=0)
    note: str


class Instrument(StrictModel):
    instrument_id: str
    site_id: str
    platform_id: str
    serial: str
    commissioned_year: int = Field(ge=1990, le=2200)
    is_site_reference: bool
    note: str


class RuleComponent(StrictModel):
    code: str
    limit_sd: float = Field(ge=0)
    length: int = Field(ge=1)
    same_side: bool
    mode: Literal["WITHIN_RUN", "RANGE", "TWO_OF_THREE", "ACROSS_RUNS"]


class QcRule(StrictModel):
    rule_id: str
    name: str
    components: list[RuleComponent] = Field(min_length=1)
    minimum_measurements: int = Field(ge=1)
    note: str


class ControlLevel(StrictModel):
    level_id: str
    control_lot: str
    assigned_mean: float = Field(gt=0)
    assigned_sd: float = Field(gt=0)
    laboratory_mean: float = Field(gt=0)
    laboratory_sd: float = Field(gt=0)
    results: list[float] = Field(min_length=2)


class EqaEvent(StrictModel):
    event_id: str
    collected_utc: datetime
    result: float
    peer_mean: float = Field(gt=0)
    peer_sd: float = Field(gt=0)
    peer_laboratories: int = Field(ge=1)

    @field_validator("collected_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "collected_utc")


class TransferenceStudy(StrictModel):
    specimens: int = Field(ge=1)
    outside_interval: int = Field(ge=0)
    method: str


class Procedure(StrictModel):
    procedure_id: str
    analyte_id: str
    instrument_id: str
    site_id: str
    platform_id: str
    reagent_lot: str
    calibrator_lot: str
    calibrator_uncertainty_pct: float = Field(gt=0)
    qc_rule_id: str
    runs_per_day: int = Field(ge=1)
    patients_per_run: int = Field(ge=1)
    reagent_lot_change_run: int | None = None
    levels: list[ControlLevel] = Field(min_length=2)
    eqa_events: list[EqaEvent] = Field(min_length=1)
    reference_interval_study: TransferenceStudy
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


class Comparison(StrictModel):
    comparison_id: str
    procedure_id: str
    reference_procedure_id: str
    analyte_id: str
    site_id: str
    performed_utc: datetime
    specimens: int = Field(ge=3)
    reference_values: list[float] = Field(min_length=3)
    test_values: list[float] = Field(min_length=3)

    @field_validator("performed_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "performed_utc")


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class LevelView(BaseModel):
    level_id: str
    control_lot: str
    points: int
    observed_mean: float
    observed_sd: float
    observed_cv_pct: float
    assigned_mean: float
    assigned_sd: float
    laboratory_mean: float
    laboratory_sd: float
    sd_ratio: float
    is_decision_level: bool


class PerformanceView(BaseModel):
    decision_level_id: str
    cv_pct: float
    imprecision_goal_pct: float
    meets_imprecision_goal: bool
    bias_pct: float
    bias_standard_error_pct: float
    bias_goal_pct: float
    meets_bias_goal: bool
    total_error_pct: float
    regulatory_total_error_pct: float
    desirable_total_error_pct: float
    within_allowable_total_error: bool
    sigma: float
    sigma_biological: float
    sigma_basis: str


class ControlDesignView(BaseModel):
    rule_id: str
    rule_name: str
    measurements_per_run: int
    runs_per_day: int
    patients_per_run: int
    critical_systematic_error_sd: float
    probability_of_detection: float
    probability_of_false_rejection: float
    detection_target: float
    false_rejection_limit: float
    unreliable_results_per_run: float | None
    unreliable_results_limit: float
    daily_control_cost: Decimal
    daily_false_rejection_cost: Decimal
    daily_cost: Decimal
    meets_detection_target: bool
    within_false_rejection_limit: bool
    within_patient_risk_limit: bool


class UncertaintyView(BaseModel):
    u_imprecision_pct: float
    u_bias_pct: float
    u_calibrator_pct: float
    u_combined_pct: float
    coverage_factor: float
    expanded_uncertainty_pct: float
    uncertainty_goal_pct: float
    uncertainty_limit_pct: float
    meets_uncertainty_goal: bool
    within_uncertainty_limit: bool
    calibrator_share_of_variance: float


class StabilityView(BaseModel):
    pattern: Literal["STABLE", "STEP", "DRIFT"]
    split_at_run: int
    declared_lot_change_run: int | None
    step_sd: float
    step_t: float
    step_significant: bool
    drift_sd_over_window: float
    drift_t: float
    drift_significant: bool
    residual_step: float | None
    residual_drift: float
    violations: list[dict[str, Any]]
    limit_violations: int
    trend_violations: int


class EqaView(BaseModel):
    event_id: str
    collected_utc: datetime
    result: float
    peer_mean: float
    peer_sd: float
    peer_laboratories: int
    z_score: float
    deviation_pct: float
    acceptable: bool


class ComparisonView(BaseModel):
    comparison_id: str
    reference_procedure_id: str
    specimens: int
    error_variance_ratio: float
    slope: float
    slope_ci_low: float
    slope_ci_high: float
    slope_includes_unity: bool
    intercept: float
    intercept_ci_low: float
    intercept_ci_high: float
    decision_level: float
    predicted_at_decision_level: float
    bias_at_decision_level_pct: float
    allowable_bias_pct: float
    agrees_at_decision_level: bool
    mean_difference: float
    difference_sd: float
    limit_of_agreement_low: float
    limit_of_agreement_high: float


class ProcedureRow(BaseModel):
    procedure_id: str
    analyte_id: str
    analyte_name: str
    unit: str
    instrument_id: str
    instrument_is_site_reference: bool
    site_id: str
    site_name: str
    platform_id: str
    reagent_lot: str
    calibrator_lot: str
    levels: list[LevelView]
    total_points: int
    performance: PerformanceView
    control_design: ControlDesignView
    uncertainty: UncertaintyView
    stability: StabilityView
    eqa: list[EqaView]
    eqa_recent_failures: int
    reference_interval: dict[str, Any]
    comparison: ComparisonView | None
    severity: str | None
    flags: list[str]
    flag_notes: list[str]
    design_id: str | None


class PerformancePage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[ProcedureRow]
    pagination: PageMeta
    summary: dict[str, Any]


class DesignRequest(StrictModel):
    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    design_id: str = Field(pattern=r"^QCD-[A-Z0-9-]{3,24}$")
    design_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    site_id: list[str] | None = Field(default=None, max_length=20)
    instrument_id: list[str] | None = Field(default=None, max_length=60)
    analyte_id: list[str] | None = Field(default=None, max_length=40)
    procedure_id: list[str] | None = Field(default=None, max_length=600)
    detection_target: float | None = Field(default=None, gt=0.5, lt=1)
    false_rejection_limit: float | None = Field(default=None, gt=0, lt=0.5)
    unreliable_results_limit: float | None = Field(default=None, gt=0, le=10_000)
    allow_extra_replicates: bool = True
    allow_more_frequent_runs: bool = True
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "DesignRequest":
        for name in ("site_id", "instrument_id", "analyte_id", "procedure_id"):
            value = getattr(self, name)
            if value is not None and len(set(value)) != len(value):
                raise ValueError(f"{name} must be distinct")
        if not any(getattr(self, n) for n in ("site_id", "instrument_id", "analyte_id",
                                              "procedure_id")):
            raise ValueError("a scope is required: name at least one site, analyser, "
                             "measurand or procedure")
        return self


class DesignRow(BaseModel):
    procedure_id: str
    analyte_id: str
    instrument_id: str
    sigma: float
    current: ControlDesignView
    recommended: ControlDesignView | None
    changed: bool
    uncontrollable: bool
    reason: str
    daily_cost_delta: Decimal


class DesignResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    design_id: str
    design_name: str
    requested_by: str
    decided_at: datetime
    scope: dict[str, Any]
    targets: dict[str, float]
    procedures_in_scope: int
    procedures_changed: int
    procedures_already_compliant: int
    procedures_uncontrollable: int
    daily_cost_before: Decimal
    daily_cost_after: Decimal
    daily_cost_delta: Decimal
    unreliable_results_before: float
    unreliable_results_after: float
    rows: list[DesignRow]
    warnings: list[str]


class ComparisonRow(BaseModel):
    comparison_id: str
    procedure_id: str
    reference_procedure_id: str
    analyte_id: str
    analyte_name: str
    unit: str
    site_id: str
    site_name: str
    instrument_id: str
    reference_instrument_id: str
    performed_utc: datetime
    comparison: ComparisonView
    verdict: Literal["AGREES", "PROPORTIONAL_BIAS", "DISAGREES_AT_DECISION_LEVEL"]
    note: str


class ComparisonPage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[ComparisonRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# Statistics                                                                  #
# =========================================================================== #
# Student's t at 97.5 per cent, one tail, by degrees of freedom. At the twenty to
# sixty degrees of freedom a control window actually has, taking 1.96 instead is
# liberal enough to change verdicts.
T_CRITICAL_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042, 35: 2.030, 40: 2.021, 45: 2.014, 50: 2.009, 60: 2.000,
    80: 1.990, 100: 1.984, 120: 1.980,
}


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def t_critical(degrees_of_freedom: int) -> float:
    """Student's t at 97.5 per cent, interpolated in 1/df between tabulated points."""
    if degrees_of_freedom < 1:
        return float("inf")
    keys = sorted(T_CRITICAL_975)
    if degrees_of_freedom >= keys[-1]:
        return 1.960
    if degrees_of_freedom in T_CRITICAL_975:
        return T_CRITICAL_975[degrees_of_freedom]
    lower = max(k for k in keys if k < degrees_of_freedom)
    upper = min(k for k in keys if k > degrees_of_freedom)
    span = 1.0 / lower - 1.0 / upper
    weight = (1.0 / lower - 1.0 / degrees_of_freedom) / span
    return T_CRITICAL_975[lower] + weight * (T_CRITICAL_975[upper] - T_CRITICAL_975[lower])


def mean_of(values: list[float]) -> float:
    return sum(values) / len(values)


def sd_of(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    average = mean_of(values)
    return math.sqrt(sum((v - average) ** 2 for v in values) / (len(values) - 1))


def ols_slope(values: list[float]) -> tuple[float, float, int]:
    """Least-squares slope of a series against its index, with the slope's error."""
    n = len(values)
    if n < 3:
        return 0.0, 0.0, 0
    xs = list(range(n))
    x_bar = mean_of([float(x) for x in xs])
    y_bar = mean_of(values)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    sxy = sum((xs[i] - x_bar) * (values[i] - y_bar) for i in range(n))
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar
    residual = sum((values[i] - intercept - slope * xs[i]) ** 2 for i in range(n))
    standard_error = math.sqrt(residual / (n - 2) / sxx) if residual > 0 else 0.0
    return slope, standard_error, n - 2


def welch(first: list[float], second: list[float]) -> tuple[float, float, int]:
    """Welch's unequal-variance comparison of two means: step, t and its df."""
    if len(first) < 2 or len(second) < 2:
        return 0.0, 0.0, 0
    v1 = sd_of(first) ** 2 / len(first)
    v2 = sd_of(second) ** 2 / len(second)
    step = mean_of(second) - mean_of(first)
    if v1 + v2 <= 0:
        return step, 0.0, 0
    t_value = step / math.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(first) - 1) + v2 ** 2 / (len(second) - 1))
    return step, t_value, max(1, int(round(df)))


def deming_fit(xs: list[float], ys: list[float], lam: float) -> tuple[float, float]:
    """Deming regression: both methods carry error, in the ratio lambda = var(y)/var(x).

    Ordinary least squares assumes the comparative method is error-free. It never is,
    and the consequence is a slope biased towards zero -- which is read as proportional
    bias that is not there.
    """
    n = len(xs)
    x_bar = mean_of(xs)
    y_bar = mean_of(ys)
    sxx = sum((x - x_bar) ** 2 for x in xs)
    syy = sum((y - y_bar) ** 2 for y in ys)
    sxy = sum((xs[i] - x_bar) * (ys[i] - y_bar) for i in range(n))
    if abs(sxy) < 1e-15:
        return 0.0, y_bar
    discriminant = (syy - lam * sxx) ** 2 + 4.0 * lam * sxy ** 2
    slope = ((syy - lam * sxx) + math.sqrt(discriminant)) / (2.0 * sxy)
    return slope, y_bar - slope * x_bar


def deming_jackknife(xs: list[float], ys: list[float],
                     lam: float) -> tuple[float, float, float, float]:
    """Linnet's jackknife standard errors for the Deming slope and intercept."""
    n = len(xs)
    slope, intercept = deming_fit(xs, ys, lam)
    slopes = []
    intercepts = []
    for index in range(n):
        sub_x = xs[:index] + xs[index + 1:]
        sub_y = ys[:index] + ys[index + 1:]
        partial_slope, partial_intercept = deming_fit(sub_x, sub_y, lam)
        slopes.append(n * slope - (n - 1) * partial_slope)
        intercepts.append(n * intercept - (n - 1) * partial_intercept)
    return (slope, sd_of(slopes) / math.sqrt(n),
            intercept, sd_of(intercepts) / math.sqrt(n))


def component_power(component: RuleComponent, measurements: int,
                    shift_sd: float) -> float:
    """The chance one component rule rejects a run under a systematic shift.

    Closed forms rather than the published charts, so the same number comes out
    wherever it is computed. The shift is in control standard deviations.
    """
    limit = component.limit_sd
    length = component.length
    high = 1.0 - normal_cdf(limit - shift_sd)
    low = normal_cdf(-limit - shift_sd)
    if component.mode == "WITHIN_RUN" and length == 1:
        return 1.0 - (1.0 - high - low) ** measurements
    if component.mode == "WITHIN_RUN":
        if measurements < length:
            return 0.0
        return high ** length + low ** length
    if component.mode == "RANGE":
        if measurements < 2:
            return 0.0
        return (1.0 - (1.0 - high) ** measurements - (1.0 - low) ** measurements
                + (1.0 - high - low) ** measurements)
    if component.mode == "TWO_OF_THREE":
        if measurements < 3:
            return 0.0
        return (3.0 * high ** 2 * (1.0 - high) + high ** 3
                + 3.0 * low ** 2 * (1.0 - low) + low ** 3)
    return high ** length + low ** length


def rule_power(components: list[RuleComponent], measurements: int,
               shift_sd: float) -> float:
    """The chance the whole rule rejects.

    The components are combined as though they were independent, which is the standard
    treatment and is an approximation: 1:3s and 2:2s look at the same observations, so
    the union is slightly overstated. It is stated here rather than hidden because the
    overstatement is on the side of believing the control is better than it is.
    """
    survival = 1.0
    for component in components:
        survival *= 1.0 - component_power(component, measurements, shift_sd)
    return 1.0 - survival


def series_violations(levels: list[ControlLevel],
                      components: list[RuleComponent]) -> list[dict[str, Any]]:
    """Run the control rules over the control results that were actually obtained.

    A rule's power function says what it would catch. This says what it did catch,
    which is a different question and the one a reviewer is asked at an inspection.
    A limit rule stops the run; a trend rule says to look at the chart.
    """
    zeds = []
    for level in levels:
        spread = level.laboratory_sd or 1.0
        zeds.append([(value - level.laboratory_mean) / spread for value in level.results])
    runs = min(len(z) for z in zeds) if zeds else 0
    out: list[dict[str, Any]] = []
    for component in components:
        code = component.code
        limit = component.limit_sd
        length = component.length
        if component.mode == "WITHIN_RUN" and length == 1:
            for run in range(runs):
                for position, level in enumerate(levels):
                    if abs(zeds[position][run]) > limit:
                        out.append({"run": run + 1, "level_id": level.level_id,
                                    "rule": code, "kind": "LIMIT"})
        elif component.mode == "WITHIN_RUN":
            for run in range(runs):
                column = [zeds[p][run] for p in range(len(levels))]
                if (sum(1 for z in column if z > limit) >= length
                        or sum(1 for z in column if z < -limit) >= length):
                    out.append({"run": run + 1, "level_id": None, "rule": code,
                                "kind": "LIMIT"})
        elif component.mode == "RANGE":
            for run in range(runs):
                column = [zeds[p][run] for p in range(len(levels))]
                if max(column) > limit and min(column) < -limit:
                    out.append({"run": run + 1, "level_id": None, "rule": code,
                                "kind": "LIMIT"})
        elif component.mode == "TWO_OF_THREE":
            for run in range(runs):
                column = [zeds[p][run] for p in range(len(levels))]
                if len(column) < length:
                    continue
                if (sum(1 for z in column if z > limit) >= 2
                        or sum(1 for z in column if z < -limit) >= 2):
                    out.append({"run": run + 1, "level_id": None, "rule": code,
                                "kind": "LIMIT"})
        else:
            for position, level in enumerate(levels):
                series = zeds[position]
                for run in range(length - 1, len(series)):
                    window = series[run - length + 1:run + 1]
                    if all(z > limit for z in window) or all(z < -limit for z in window):
                        out.append({"run": run + 1, "level_id": level.level_id,
                                    "rule": code, "kind": "TREND"})
    out.sort(key=lambda v: (v["run"], v["rule"], v["level_id"] or ""))
    return out


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.policy = Policy.model_validate(raw["policy"])
        self.analytes = {a.analyte_id: a for a in parse_rows(Analyte, raw, "analytes")}
        self.platforms = {p.platform_id: p
                          for p in parse_rows(Platform, raw, "platforms")}
        self.sites = {s.site_id: s for s in parse_rows(Site, raw, "sites")}
        self.instruments = {i.instrument_id: i
                            for i in parse_rows(Instrument, raw, "instruments")}
        self.rules = {r.rule_id: r for r in parse_rows(QcRule, raw, "qc_rules")}
        self.procedures = {p.procedure_id: p
                           for p in parse_rows(Procedure, raw, "procedures")}
        self.comparisons = {c.comparison_id: c
                            for c in parse_rows(Comparison, raw, "comparisons")}
        self.as_of = self.policy.as_of_utc
        self.lock = threading.RLock()
        self.designs: dict[str, dict[str, Any]] = {}
        self.applied: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, ProcedureRow] = {}

        for procedure in self.procedures.values():
            if procedure.analyte_id not in self.analytes:
                raise ValueError(f"{procedure.procedure_id}: unknown measurand")
            if procedure.instrument_id not in self.instruments:
                raise ValueError(f"{procedure.procedure_id}: unknown analyser")
            if procedure.qc_rule_id not in self.rules:
                raise ValueError(f"{procedure.procedure_id}: unknown control rule")
            if procedure.site_id not in self.sites:
                raise ValueError(f"{procedure.procedure_id}: unknown site")
        self.comparison_of: dict[str, Comparison] = {}
        for comparison in self.comparisons.values():
            if comparison.procedure_id not in self.procedures:
                raise ValueError(f"{comparison.comparison_id}: unknown procedure")
            if comparison.reference_procedure_id not in self.procedures:
                raise ValueError(f"{comparison.comparison_id}: unknown reference")
            self.comparison_of[comparison.procedure_id] = comparison

        # The imprecision of every procedure is needed before any comparison can be
        # weighted, because the Deming weighting is the ratio of the two methods'
        # error variances and neither of them is known until its controls are read.
        self.cv_of: dict[str, float] = {}
        for procedure in self.procedures.values():
            level = self.decision_level(procedure)
            average = mean_of(level.results)
            self.cv_of[procedure.procedure_id] = (
                sd_of(level.results) / average * 100.0 if average else 0.0)

    # ------------------------------------------------------------------ #
    def decision_level(self, procedure: Procedure) -> ControlLevel:
        """The control closest to the concentration where the decision changes."""
        decision = self.analytes[procedure.analyte_id].medical_decision_level
        return min(procedure.levels,
                   key=lambda lv: (abs(lv.assigned_mean - decision), lv.level_id))

    def current_design(self, procedure: Procedure) -> tuple[str, int, int]:
        applied = self.applied.get(procedure.procedure_id)
        if applied is not None:
            return applied["rule_id"], applied["measurements"], applied["runs_per_day"]
        return procedure.qc_rule_id, len(procedure.levels), procedure.runs_per_day

    def design_view(self, procedure: Procedure, sigma: float, rule_id: str,
                    measurements: int, runs_per_day: int,
                    targets: dict[str, float]) -> ControlDesignView:
        """What one candidate control design would deliver, and what it would cost."""
        policy = self.policy
        rule = self.rules[rule_id]
        critical = max(0.0, sigma - policy.total_error_coverage)
        detection = (rule_power(rule.components, measurements, critical)
                     if critical > 0 else 0.0)
        false_rejection = rule_power(rule.components, measurements, 0.0)
        # The patient load is a property of the day, not of the run: controlling more
        # often does not create more patients, it puts fewer of them behind each
        # control event.
        daily_patients = procedure.patients_per_run * procedure.runs_per_day
        patients = max(1, int(round(daily_patients / runs_per_day)))
        unreliable = ((1.0 / detection - 0.5) * patients
                      if detection > 1e-9 else None)
        control_cost = (Decimal(measurements) * Decimal(runs_per_day)
                        * policy.control_measurement_cost)
        rejection_cost = (Decimal(str(round(false_rejection * runs_per_day, 6)))
                          * policy.rerun_cost)
        return ControlDesignView(
            rule_id=rule_id, rule_name=rule.name, measurements_per_run=measurements,
            runs_per_day=runs_per_day, patients_per_run=patients,
            critical_systematic_error_sd=critical,
            probability_of_detection=detection,
            probability_of_false_rejection=false_rejection,
            detection_target=targets["detection"],
            false_rejection_limit=targets["false_rejection"],
            unreliable_results_per_run=unreliable,
            unreliable_results_limit=targets["unreliable"],
            daily_control_cost=money(control_cost),
            daily_false_rejection_cost=money(rejection_cost),
            daily_cost=money(control_cost + rejection_cost),
            meets_detection_target=detection >= targets["detection"],
            within_false_rejection_limit=false_rejection <= targets["false_rejection"],
            within_patient_risk_limit=unreliable is not None
            and unreliable <= targets["unreliable"])

    def default_targets(self) -> dict[str, float]:
        return {"detection": self.policy.target_detection_probability,
                "false_rejection": self.policy.max_false_rejection,
                "unreliable": self.policy.max_unreliable_results_per_run}

    # ------------------------------------------------------------------ #
    def evaluate(self, procedure: Procedure) -> dict[str, Any]:
        policy = self.policy
        analyte = self.analytes[procedure.analyte_id]
        rule_id, measurements, runs_per_day = self.current_design(procedure)
        decision_level = self.decision_level(procedure)

        level_views = []
        for level in procedure.levels:
            values = level.results
            average = mean_of(values)
            spread = sd_of(values)
            level_views.append(LevelView(
                level_id=level.level_id, control_lot=level.control_lot,
                points=len(values), observed_mean=average, observed_sd=spread,
                observed_cv_pct=spread / average * 100.0 if average else 0.0,
                assigned_mean=level.assigned_mean, assigned_sd=level.assigned_sd,
                laboratory_mean=level.laboratory_mean,
                laboratory_sd=level.laboratory_sd,
                sd_ratio=spread / level.assigned_sd if level.assigned_sd else 0.0,
                is_decision_level=level.level_id == decision_level.level_id))
        total_points = sum(v.points for v in level_views)
        cv_pct = next(v.observed_cv_pct for v in level_views if v.is_decision_level)

        # ---- bias, which comes from the peer group and not from the control ----
        deviations = [(e.result - e.peer_mean) / e.peer_mean * 100.0
                      for e in procedure.eqa_events]
        bias_pct = mean_of(deviations)
        bias_error = sd_of(deviations) / math.sqrt(len(deviations))

        regulatory = analyte.regulatory_total_error_pct
        biological = analyte.desirable_total_error_pct
        sigma = (regulatory - abs(bias_pct)) / cv_pct if cv_pct > 0 else 0.0
        sigma_biological = (biological - abs(bias_pct)) / cv_pct if cv_pct > 0 else 0.0
        total_error = abs(bias_pct) + policy.total_error_coverage * cv_pct
        performance = PerformanceView(
            decision_level_id=decision_level.level_id, cv_pct=cv_pct,
            imprecision_goal_pct=analyte.desirable_imprecision_pct,
            meets_imprecision_goal=cv_pct <= analyte.desirable_imprecision_pct,
            bias_pct=bias_pct, bias_standard_error_pct=bias_error,
            bias_goal_pct=analyte.desirable_bias_pct,
            meets_bias_goal=abs(bias_pct) <= analyte.desirable_bias_pct,
            total_error_pct=total_error, regulatory_total_error_pct=regulatory,
            desirable_total_error_pct=biological,
            within_allowable_total_error=total_error <= regulatory,
            sigma=sigma, sigma_biological=sigma_biological,
            sigma_basis=policy.sigma_basis)

        targets = self.default_targets()
        control = self.design_view(procedure, sigma, rule_id, measurements,
                                   runs_per_day, targets)

        # ---- measurement uncertainty, ISO/TS 20914 ----------------------
        u_imprecision = cv_pct
        u_bias = math.sqrt(bias_pct ** 2 + bias_error ** 2)
        u_calibrator = procedure.calibrator_uncertainty_pct
        u_combined = math.sqrt(u_imprecision ** 2 + u_bias ** 2 + u_calibrator ** 2)
        expanded = policy.coverage_factor * u_combined
        uncertainty = UncertaintyView(
            u_imprecision_pct=u_imprecision, u_bias_pct=u_bias,
            u_calibrator_pct=u_calibrator, u_combined_pct=u_combined,
            coverage_factor=policy.coverage_factor, expanded_uncertainty_pct=expanded,
            uncertainty_goal_pct=analyte.desirable_imprecision_pct,
            uncertainty_limit_pct=regulatory,
            meets_uncertainty_goal=u_combined <= analyte.desirable_imprecision_pct,
            within_uncertainty_limit=expanded <= regulatory,
            calibrator_share_of_variance=u_calibrator ** 2 / u_combined ** 2
            if u_combined > 0 else 0.0)

        # ---- external quality assessment --------------------------------
        eqa_views = []
        for event in procedure.eqa_events:
            z = (event.result - event.peer_mean) / event.peer_sd
            deviation = (event.result - event.peer_mean) / event.peer_mean * 100.0
            eqa_views.append(EqaView(
                event_id=event.event_id, collected_utc=event.collected_utc,
                result=event.result, peer_mean=event.peer_mean, peer_sd=event.peer_sd,
                peer_laboratories=event.peer_laboratories, z_score=z,
                deviation_pct=deviation,
                acceptable=abs(z) <= policy.eqa_z_unacceptable
                and abs(deviation) <= regulatory))
        recent = eqa_views[-policy.eqa_window_for_performance:]
        recent_failures = sum(1 for e in recent if not e.acceptable)

        # ---- stable, stepping or drifting? -------------------------------
        spread = decision_level.laboratory_sd or 1.0
        zeds = [(v - decision_level.laboratory_mean) / spread
                for v in decision_level.results]
        count = len(zeds)
        lot_change = procedure.reagent_lot_change_run
        split = lot_change if lot_change is not None else count // 2
        step, t_value, degrees = (welch(zeds[:split], zeds[split:])
                                  if 1 < split < count - 1 else (0.0, 0.0, 0))
        stepped = (degrees > 0 and abs(t_value) > t_critical(degrees)
                   and abs(step) >= policy.shift_materiality_sd)
        slope, slope_error, slope_degrees = ols_slope(zeds)
        drift = slope * max(count - 1, 0)
        drifting = (slope_degrees > 0 and slope_error > 0
                    and abs(slope / slope_error) > t_critical(slope_degrees)
                    and abs(drift) >= policy.drift_materiality_sd)
        if 1 < split < count - 1:
            before, after = zeds[:split], zeds[split:]
            residual_step = (sum((v - mean_of(before)) ** 2 for v in before)
                             + sum((v - mean_of(after)) ** 2 for v in after))
        else:
            residual_step = None
        line = mean_of(zeds) - slope * (count - 1) / 2.0
        residual_drift = sum((zeds[i] - line - slope * i) ** 2 for i in range(count))
        # A step and a drift each make the other's test significant, so both are
        # fitted and the one that explains more of the scatter is reported. Two means
        # and a line cost the same two parameters, which is what makes the residual
        # sums comparable without an information criterion.
        if stepped and drifting:
            pattern = ("STEP" if residual_step is not None
                       and residual_step <= residual_drift else "DRIFT")
        elif stepped:
            pattern = "STEP"
        elif drifting:
            pattern = "DRIFT"
        else:
            pattern = "STABLE"
        if lot_change is not None and stepped:
            pattern = "STEP"
        violations = series_violations(procedure.levels,
                                       self.rules[rule_id].components)
        stability = StabilityView(
            pattern=pattern, split_at_run=split, declared_lot_change_run=lot_change,
            step_sd=step, step_t=t_value, step_significant=stepped,
            drift_sd_over_window=drift,
            drift_t=slope / slope_error if slope_error else 0.0,
            drift_significant=drifting, residual_step=residual_step,
            residual_drift=residual_drift, violations=violations,
            limit_violations=sum(1 for v in violations if v["kind"] == "LIMIT"),
            trend_violations=sum(1 for v in violations if v["kind"] == "TREND"))

        # ---- the site's reference analyser --------------------------------
        comparison_view = None
        comparison = self.comparison_of.get(procedure.procedure_id)
        if comparison is not None:
            reference_cv = self.cv_of.get(comparison.reference_procedure_id, 0.0)
            if reference_cv > 0:
                xs = comparison.reference_values
                ys = comparison.test_values
                lam = (cv_pct / reference_cv) ** 2
                slope_v, slope_err, intercept, intercept_err = deming_jackknife(
                    xs, ys, lam)
                critical_t = t_critical(len(xs) - 2)
                level_value = max(analyte.medical_decision_level, 1e-9)
                predicted = intercept + slope_v * level_value
                bias_at_level = (predicted - level_value) / level_value * 100.0
                differences = [ys[i] - xs[i] for i in range(len(xs))]
                difference_sd = sd_of(differences)
                low = slope_v - critical_t * slope_err
                high = slope_v + critical_t * slope_err
                comparison_view = ComparisonView(
                    comparison_id=comparison.comparison_id,
                    reference_procedure_id=comparison.reference_procedure_id,
                    specimens=len(xs), error_variance_ratio=lam, slope=slope_v,
                    slope_ci_low=low, slope_ci_high=high,
                    slope_includes_unity=low <= 1.0 <= high, intercept=intercept,
                    intercept_ci_low=intercept - critical_t * intercept_err,
                    intercept_ci_high=intercept + critical_t * intercept_err,
                    decision_level=analyte.medical_decision_level,
                    predicted_at_decision_level=predicted,
                    bias_at_decision_level_pct=bias_at_level,
                    allowable_bias_pct=analyte.desirable_bias_pct,
                    agrees_at_decision_level=abs(bias_at_level)
                    <= analyte.desirable_bias_pct,
                    mean_difference=mean_of(differences), difference_sd=difference_sd,
                    limit_of_agreement_low=mean_of(differences) - 1.96 * difference_sd,
                    limit_of_agreement_high=mean_of(differences) + 1.96 * difference_sd)

        return {"levels": level_views, "total_points": total_points,
                "performance": performance, "control": control,
                "uncertainty": uncertainty, "stability": stability, "eqa": eqa_views,
                "eqa_recent_failures": recent_failures, "comparison": comparison_view,
                "sigma": sigma}

    # ------------------------------------------------------------------ #
    def flags_for(self, procedure: Procedure, view: dict[str, Any]) -> list[str]:
        policy = self.policy
        rule_id, _, _ = self.current_design(procedure)
        rule = self.rules[rule_id]
        performance = view["performance"]
        control = view["control"]
        uncertainty = view["uncertainty"]
        stability = view["stability"]
        flags: list[str] = []

        if min(level.points for level in view["levels"]) < policy.minimum_qc_points:
            flags.append("INSUFFICIENT_QC_POINTS")
        if not performance.meets_imprecision_goal:
            flags.append("IMPRECISION_EXCEEDS_GOAL")
        if not performance.meets_bias_goal:
            flags.append("BIAS_EXCEEDS_GOAL")
        if not performance.within_allowable_total_error:
            flags.append("TOTAL_ERROR_EXCEEDS_TEA")
        if performance.sigma < policy.sigma_unacceptable:
            flags.append("SIGMA_BELOW_THREE")
        if performance.sigma >= policy.sigma_world_class:
            flags.append("SIGMA_WORLD_CLASS")
        if not control.meets_detection_target:
            flags.append("QC_RULE_UNDER_POWERED")
        if not control.within_false_rejection_limit:
            flags.append("QC_RULE_OVER_REJECTING")
        if performance.sigma >= policy.sigma_world_class and len(rule.components) > 1:
            flags.append("QC_DESIGN_WASTEFUL")
        if not control.within_patient_risk_limit:
            flags.append("PATIENT_RISK_EXCEEDS_LIMIT")
        if not uncertainty.within_uncertainty_limit:
            flags.append("UNCERTAINTY_EXCEEDS_GOAL")
        if uncertainty.calibrator_share_of_variance > policy.calibrator_dominance_share:
            flags.append("CALIBRATOR_UNCERTAINTY_DOMINATES")
        if stability.limit_violations:
            flags.append("WESTGARD_RULE_VIOLATION_IN_SERIES")
        if stability.trend_violations:
            flags.append("CONTROL_TREND_RULE_TRIPPED")
        if stability.pattern == "STEP":
            if procedure.reagent_lot_change_run is not None:
                flags.append("REAGENT_LOT_SHIFT")
            else:
                flags.append("SHIFT_DETECTED")
        elif stability.pattern == "DRIFT":
            flags.append("TREND_DETECTED")
        if any(level.sd_ratio > policy.control_sd_ratio_limit
               for level in view["levels"]):
            flags.append("CONTROL_SD_EXCEEDS_ASSIGNED")
        if view["eqa"] and not view["eqa"][-1].acceptable:
            flags.append("EQA_FAILURE")
        if view["eqa_recent_failures"] >= policy.eqa_failures_unsuccessful:
            flags.append("EQA_UNSUCCESSFUL_PERFORMANCE")
        if procedure.reference_interval_study.outside_interval \
                > policy.reference_interval_max_outside:
            flags.append("REFERENCE_INTERVAL_NOT_VERIFIED")
        comparison = view["comparison"]
        if comparison is not None:
            if not comparison.agrees_at_decision_level:
                flags.append("COMPARABILITY_FAILS_AT_DECISION_LEVEL")
            if not comparison.slope_includes_unity:
                flags.append("PROPORTIONAL_BIAS_BETWEEN_ANALYSERS")
        return sorted(set(flags))

    # ------------------------------------------------------------------ #
    def row(self, procedure: Procedure) -> ProcedureRow:
        with self.lock:
            cached = self._rows.get(procedure.procedure_id)
            if cached is None:
                cached = self._build_row(procedure)
                self._rows[procedure.procedure_id] = cached
            return cached

    def _build_row(self, procedure: Procedure) -> ProcedureRow:
        analyte = self.analytes[procedure.analyte_id]
        instrument = self.instruments[procedure.instrument_id]
        site = self.sites[procedure.site_id]
        view = self.evaluate(procedure)
        flags = self.flags_for(procedure, view)
        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                           key=lambda s: SEVERITY_RANK[s])
        study = procedure.reference_interval_study
        applied = self.applied.get(procedure.procedure_id)
        return ProcedureRow(
            procedure_id=procedure.procedure_id, analyte_id=procedure.analyte_id,
            analyte_name=analyte.name, unit=analyte.unit,
            instrument_id=procedure.instrument_id,
            instrument_is_site_reference=instrument.is_site_reference,
            site_id=procedure.site_id, site_name=site.name,
            platform_id=procedure.platform_id, reagent_lot=procedure.reagent_lot,
            calibrator_lot=procedure.calibrator_lot, levels=view["levels"],
            total_points=view["total_points"], performance=view["performance"],
            control_design=view["control"], uncertainty=view["uncertainty"],
            stability=view["stability"], eqa=view["eqa"],
            eqa_recent_failures=view["eqa_recent_failures"],
            reference_interval={
                "specimens": study.specimens,
                "outside_interval": study.outside_interval,
                "maximum_outside": self.policy.reference_interval_max_outside,
                "verified": study.outside_interval
                <= self.policy.reference_interval_max_outside,
                "low": analyte.reference_low, "high": analyte.reference_high,
                "method": study.method},
            comparison=view["comparison"], severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags],
            design_id=applied["design_id"] if applied else None)

    # ------------------------------------------------------------------ #
    def candidate_designs(self, procedure: Procedure, allow_replicates: bool,
                          allow_more_runs: bool) -> list[tuple[str, int, int]]:
        """Every control design worth costing for this procedure.

        The three levers are the rule, how many control measurements go in a run, and
        how many runs the day is divided into. The third is the one laboratories forget
        and the only one that reduces the number of patients behind a single control
        event.
        """
        levels = len(procedure.levels)
        replicates = [1, 2] if allow_replicates else [1]
        replicates = [r for r in replicates if r <= settings.max_replicates_per_level]
        runs = [procedure.runs_per_day]
        if allow_more_runs:
            runs = sorted({procedure.runs_per_day, procedure.runs_per_day + 1,
                           procedure.runs_per_day * 2, 4, 6})
        runs = [r for r in runs if 1 <= r <= settings.max_runs_per_day]
        out = []
        for rule_id, rule in self.rules.items():
            for replicate in replicates:
                measurements = levels * replicate
                if measurements < rule.minimum_measurements:
                    continue
                for runs_per_day in runs:
                    out.append((rule_id, measurements, runs_per_day))
        out.sort()
        return out

    def recommend(self, procedure: Procedure, sigma: float, targets: dict[str, float],
                  allow_replicates: bool, allow_more_runs: bool
                  ) -> tuple[ControlDesignView | None, ControlDesignView | None]:
        """The cheapest design that meets every target, and the best one that exists.

        The second matters when the first does not exist: an operator told only that
        nothing works will go looking for a rule, when what the answer depends on is
        which target is out of reach and by how much.
        """
        best: ControlDesignView | None = None
        effort: ControlDesignView | None = None
        for rule_id, measurements, runs_per_day in self.candidate_designs(
                procedure, allow_replicates, allow_more_runs):
            candidate = self.design_view(procedure, sigma, rule_id, measurements,
                                         runs_per_day, targets)
            if candidate.within_false_rejection_limit:
                if effort is None or (candidate.probability_of_detection,
                                      -float(candidate.daily_cost)) \
                        > (effort.probability_of_detection,
                           -float(effort.daily_cost)):
                    effort = candidate
            if not (candidate.meets_detection_target
                    and candidate.within_false_rejection_limit
                    and candidate.within_patient_risk_limit):
                continue
            if best is None or (candidate.daily_cost, candidate.rule_id,
                                candidate.measurements_per_run,
                                candidate.runs_per_day) \
                    < (best.daily_cost, best.rule_id, best.measurements_per_run,
                       best.runs_per_day):
                best = candidate
        return best, effort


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
    logger.info("Loaded %d measurement procedures over %d analysers at %d sites",
                len(state.engine.procedures), len(state.engine.instruments),
                len(state.engine.sites))
    if settings.require_api_key and DEV_API_KEY in settings.api_keys:
        logger.warning("Default development API key is active -- set LABQ_API_KEYS.")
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
            "procedures": len(engine.procedures), "analytes": len(engine.analytes),
            "instruments": len(engine.instruments), "sites": len(engine.sites),
            "qc_rules": len(engine.rules), "comparisons": len(engine.comparisons),
            "as_of_utc": engine.as_of.isoformat(),
            "designs_recorded": len(engine.designs),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/procedures/performance                                           #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/procedures/performance", response_model=PerformancePage,
         tags=["performance"])
def procedures_performance(
    _: Annotated[str, Depends(require_api_key)],
    site_id: Annotated[list[str] | None, Query(max_length=20)] = None,
    instrument_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    analyte_id: Annotated[list[str] | None, Query(max_length=40)] = None,
    platform_id: Annotated[list[str] | None, Query(max_length=8)] = None,
    qc_rule_id: Annotated[list[str] | None, Query(max_length=10)] = None,
    flag: Annotated[list[str] | None, Query(max_length=25)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    pattern: Annotated[Literal["STABLE", "STEP", "DRIFT"] | None, Query()] = None,
    site_reference: Annotated[bool | None, Query()] = None,
    meets_detection_target: Annotated[bool | None, Query()] = None,
    has_comparison: Annotated[bool | None, Query()] = None,
    max_sigma: Annotated[float | None, Query(ge=0, le=50)] = None,
    min_sigma: Annotated[float | None, Query(ge=0, le=50)] = None,
    sort_by: Annotated[Literal["sigma", "cv", "bias", "patient_risk", "uncertainty",
                               "procedure_id"], Query()] = "sigma",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "asc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> PerformancePage:
    engine = state.engine
    if site_id:
        unknown = sorted(set(site_id) - set(engine.sites))
        if unknown:
            raise api_error(404, "SITE_NOT_FOUND", "Unknown laboratory.",
                            {"unknown": unknown})
    if instrument_id:
        unknown_instrument = sorted(set(instrument_id) - set(engine.instruments))
        if unknown_instrument:
            raise api_error(404, "INSTRUMENT_NOT_FOUND", "Unknown analyser.",
                            {"unknown": unknown_instrument})
    if analyte_id:
        unknown_analyte = sorted(set(analyte_id) - set(engine.analytes))
        if unknown_analyte:
            raise api_error(404, "ANALYTE_NOT_FOUND", "Unknown measurand.",
                            {"unknown": unknown_analyte,
                             "known": sorted(engine.analytes)})
    if platform_id:
        unknown_platform = sorted(set(platform_id) - set(engine.platforms))
        if unknown_platform:
            raise api_error(404, "PLATFORM_NOT_FOUND", "Unknown platform.",
                            {"unknown": unknown_platform,
                             "known": sorted(engine.platforms)})
    if qc_rule_id:
        unknown_rule = sorted(set(qc_rule_id) - set(engine.rules))
        if unknown_rule:
            raise api_error(404, "QC_RULE_NOT_FOUND", "Unknown control rule.",
                            {"unknown": unknown_rule, "known": sorted(engine.rules)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})

    rows = [engine.row(p) for p in engine.procedures.values()]
    all_rows = list(rows)
    if site_id:
        rows = [r for r in rows if r.site_id in set(site_id)]
    if instrument_id:
        rows = [r for r in rows if r.instrument_id in set(instrument_id)]
    if analyte_id:
        rows = [r for r in rows if r.analyte_id in set(analyte_id)]
    if platform_id:
        rows = [r for r in rows if r.platform_id in set(platform_id)]
    if qc_rule_id:
        rows = [r for r in rows if r.control_design.rule_id in set(qc_rule_id)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if pattern is not None:
        rows = [r for r in rows if r.stability.pattern == pattern]
    if site_reference is not None:
        rows = [r for r in rows if r.instrument_is_site_reference is site_reference]
    if meets_detection_target is not None:
        rows = [r for r in rows
                if r.control_design.meets_detection_target is meets_detection_target]
    if has_comparison is not None:
        rows = [r for r in rows if (r.comparison is not None) is has_comparison]
    if min_sigma is not None:
        rows = [r for r in rows if r.performance.sigma >= min_sigma]
    if max_sigma is not None:
        rows = [r for r in rows if r.performance.sigma <= max_sigma]

    keys = {
        "sigma": lambda r: (r.performance.sigma,),
        "cv": lambda r: (r.performance.cv_pct,),
        "bias": lambda r: (abs(r.performance.bias_pct),),
        "patient_risk": lambda r: (
            r.control_design.unreliable_results_per_run
            if r.control_design.unreliable_results_per_run is not None else 1e18,),
        "uncertainty": lambda r: (r.uncertainty.expanded_uncertainty_pct,),
        "procedure_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.procedure_id)
    if sort_by != "procedure_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return PerformancePage(as_of_utc=engine.as_of, standard=engine.policy.standard,
                           data=window, pagination=meta,
                           summary=performance_summary(engine, rows, all_rows))


def performance_summary(engine: Engine, rows: list[ProcedureRow],
                        all_rows: list[ProcedureRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    pattern_counts: dict[str, int] = defaultdict(int)
    by_site: dict[str, int] = defaultdict(int)
    by_analyte: dict[str, int] = defaultdict(int)
    sigmas: list[float] = []
    risk: list[float] = []
    cost = Decimal("0")
    meeting = 0
    world_class = 0
    uncontrollable = 0
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        pattern_counts[row.stability.pattern] += 1
        by_site[row.site_id] += 1
        by_analyte[row.analyte_id] += 1
        sigmas.append(row.performance.sigma)
        if row.control_design.unreliable_results_per_run is not None:
            risk.append(row.control_design.unreliable_results_per_run)
        cost += row.control_design.daily_cost
        meeting += 1 if row.control_design.meets_detection_target else 0
        world_class += 1 if row.performance.sigma >= engine.policy.sigma_world_class \
            else 0
        uncontrollable += 1 if row.performance.sigma < engine.policy.sigma_unacceptable \
            else 0
    sigmas.sort()
    risk.sort()
    return {
        "procedures": len(rows),
        "procedures_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "control_patterns": dict(sorted(pattern_counts.items())),
        "meeting_detection_target": meeting,
        "six_sigma_or_better": world_class,
        "below_three_sigma": uncontrollable,
        "daily_control_cost": str(money(cost)),
        "sigma": {
            "p10": round(sigmas[int(0.10 * (len(sigmas) - 1))], 4) if sigmas else None,
            "median": round(sigmas[len(sigmas) // 2], 4) if sigmas else None,
            "p90": round(sigmas[int(0.90 * (len(sigmas) - 1))], 4) if sigmas else None},
        "unreliable_results_per_run": {
            "median": round(risk[len(risk) // 2], 4) if risk else None,
            "worst": round(risk[-1], 4) if risk else None},
        "by_site": dict(sorted(by_site.items())),
        "by_analyte": dict(sorted(by_analyte.items())),
        "policy": {
            "target_detection_probability":
                engine.policy.target_detection_probability,
            "max_false_rejection": engine.policy.max_false_rejection,
            "max_unreliable_results_per_run":
                engine.policy.max_unreliable_results_per_run,
            "sigma_unacceptable": engine.policy.sigma_unacceptable,
            "sigma_world_class": engine.policy.sigma_world_class,
            "coverage_factor": engine.policy.coverage_factor},
        "explanation":
            "Imprecision is read from the control nearest the medical decision level "
            "and bias from the peer group, because a control's assigned value is a "
            "property of the lot and not of the method. The sigma metric is the "
            "allowable total error less the bias, over the imprecision; everything "
            "about the control design follows from it.",
        "flag_catalogue": dict(sorted(FLAGS.items())),
        "flag_severity": dict(sorted(SEVERITY_OF_FLAG.items())),
    }


# --------------------------------------------------------------------------- #
# POST /api/v1/qc/design                                                       #
# --------------------------------------------------------------------------- #
@app.post("/api/v1/qc/design", response_model=DesignResponse, tags=["design"])
def qc_design(req: DesignRequest,
              actor: Annotated[str, Depends(require_api_key)]) -> DesignResponse:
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

    for field, known, code, label in (
            ("site_id", engine.sites, "SITE_NOT_FOUND", "laboratory"),
            ("instrument_id", engine.instruments, "INSTRUMENT_NOT_FOUND", "analyser"),
            ("analyte_id", engine.analytes, "ANALYTE_NOT_FOUND", "measurand"),
            ("procedure_id", engine.procedures, "PROCEDURE_NOT_FOUND", "procedure")):
        value = getattr(req, field)
        if value:
            unknown = sorted(set(value) - set(known))
            if unknown:
                raise api_error(404, code, f"Unknown {label}.", {"unknown": unknown})

    with engine.lock:
        if req.mode == "COMMIT" and req.design_id in engine.designs:
            previous = engine.designs[req.design_id]
            raise api_error(409, "DESIGN_ALREADY_COMMITTED",
                            "This design has already been committed.",
                            {"design_id": req.design_id,
                             "decided_at": previous["decided_at"]})

        scope = list(engine.procedures.values())
        if req.procedure_id:
            wanted = set(req.procedure_id)
            scope = [p for p in scope if p.procedure_id in wanted]
        if req.site_id:
            sites = set(req.site_id)
            scope = [p for p in scope if p.site_id in sites]
        if req.instrument_id:
            instruments = set(req.instrument_id)
            scope = [p for p in scope if p.instrument_id in instruments]
        if req.analyte_id:
            analytes = set(req.analyte_id)
            scope = [p for p in scope if p.analyte_id in analytes]
        if not scope:
            raise api_error(422, "NO_PROCEDURES_IN_SCOPE",
                            "No measurement procedure matches this scope.",
                            {"site_id": req.site_id, "instrument_id": req.instrument_id,
                             "analyte_id": req.analyte_id,
                             "procedure_id": req.procedure_id})
        if len(scope) > settings.max_design_procedures:
            raise api_error(413, "TOO_MANY_PROCEDURES",
                            f"At most {settings.max_design_procedures} procedures in "
                            "one design review; narrow the scope.",
                            {"in_scope": len(scope)})

        targets = engine.default_targets()
        if req.detection_target is not None:
            targets["detection"] = req.detection_target
        if req.false_rejection_limit is not None:
            targets["false_rejection"] = req.false_rejection_limit
        if req.unreliable_results_limit is not None:
            targets["unreliable"] = req.unreliable_results_limit

        scope.sort(key=lambda p: p.procedure_id)
        rows: list[DesignRow] = []
        changed = 0
        compliant = 0
        uncontrollable = 0
        cost_before = Decimal("0")
        cost_after = Decimal("0")
        risk_before = 0.0
        risk_after = 0.0
        chosen: dict[str, dict[str, Any]] = {}
        for procedure in scope:
            existing = engine.row(procedure)
            sigma = existing.performance.sigma
            rule_id, measurements, runs_per_day = engine.current_design(procedure)
            current = engine.design_view(procedure, sigma, rule_id, measurements,
                                         runs_per_day, targets)
            already = (current.meets_detection_target
                       and current.within_false_rejection_limit
                       and current.within_patient_risk_limit)
            recommended, attainable = engine.recommend(
                procedure, sigma, targets, req.allow_extra_replicates,
                req.allow_more_frequent_runs)
            if already and recommended is not None \
                    and recommended.daily_cost >= current.daily_cost:
                recommended = current
            is_uncontrollable = recommended is None
            if is_uncontrollable:
                uncontrollable += 1
                if attainable is None:
                    reason = ("Every control design rejects acceptable runs more "
                              f"often than {targets['false_rejection']:.1%} allows, so "
                              "there is nothing to choose between. The method has to "
                              "be improved, not the chart.")
                else:
                    unmet = []
                    if not attainable.meets_detection_target:
                        unmet.append(
                            f"detection reaches only "
                            f"{attainable.probability_of_detection:.3f} against a "
                            f"target of {targets['detection']:.2f}")
                    if not attainable.within_patient_risk_limit:
                        risk = attainable.unreliable_results_per_run
                        unmet.append(
                            "the best design still leaves "
                            + (f"{risk:.1f}" if risk is not None else "an unbounded "
                               "number of")
                            + f" patient results at risk against a limit of "
                            f"{targets['unreliable']:.0f}")
                    reason = (f"At {sigma:.2f} sigma the error that has to be caught "
                              f"is {critical_label(attainable)}, and "
                              + " and ".join(unmet)
                              + ". The method has to be improved, not the chart.")
            elif (recommended.rule_id, recommended.measurements_per_run,
                  recommended.runs_per_day) == (rule_id, measurements, runs_per_day):
                compliant += 1
                reason = ("The design in use is already the cheapest that meets the "
                          "targets.")
            else:
                changed += 1
                reason = (f"{recommended.rule_name} with "
                          f"{recommended.measurements_per_run} control measurements "
                          f"over {recommended.runs_per_day} runs a day raises "
                          f"detection from {current.probability_of_detection:.3f} to "
                          f"{recommended.probability_of_detection:.3f} and leaves "
                          f"{recommended.unreliable_results_per_run:.1f} patient "
                          "results at risk.")
                chosen[procedure.procedure_id] = {
                    "design_id": req.design_id, "rule_id": recommended.rule_id,
                    "measurements": recommended.measurements_per_run,
                    "runs_per_day": recommended.runs_per_day}
            after = recommended if recommended is not None else current
            cost_before += current.daily_cost
            cost_after += after.daily_cost
            risk_before += current.unreliable_results_per_run \
                if current.unreliable_results_per_run is not None else 0.0
            risk_after += after.unreliable_results_per_run \
                if after.unreliable_results_per_run is not None else 0.0
            rows.append(DesignRow(
                procedure_id=procedure.procedure_id, analyte_id=procedure.analyte_id,
                instrument_id=procedure.instrument_id, sigma=sigma, current=current,
                recommended=recommended,
                changed=procedure.procedure_id in chosen,
                uncontrollable=is_uncontrollable, reason=reason,
                daily_cost_delta=money(after.daily_cost - current.daily_cost)))

        warnings: list[str] = []
        if uncontrollable:
            warnings.append(f"{uncontrollable} procedures are below "
                            f"{engine.policy.sigma_unacceptable:.0f} sigma and cannot "
                            "be brought inside the targets by any control design.")
        if cost_after > cost_before:
            warnings.append("Meeting the targets costs more in control material and "
                            "reruns than the designs in use.")
        if req.detection_target is not None \
                and req.detection_target < engine.policy.target_detection_probability:
            warnings.append("The detection target asked for is below the laboratory's "
                            "own policy.")

        response = DesignResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", design_id=req.design_id,
            design_name=req.design_name, requested_by=req.requested_by,
            decided_at=utcnow(),
            scope={"site_id": req.site_id, "instrument_id": req.instrument_id,
                   "analyte_id": req.analyte_id, "procedure_id": req.procedure_id,
                   "allow_extra_replicates": req.allow_extra_replicates,
                   "allow_more_frequent_runs": req.allow_more_frequent_runs},
            targets=targets, procedures_in_scope=len(scope),
            procedures_changed=changed, procedures_already_compliant=compliant,
            procedures_uncontrollable=uncontrollable,
            daily_cost_before=money(cost_before), daily_cost_after=money(cost_after),
            daily_cost_delta=money(cost_after - cost_before),
            unreliable_results_before=round(risk_before, 4),
            unreliable_results_after=round(risk_after, 4),
            rows=rows, warnings=warnings)

        if req.mode == "COMMIT":
            engine.designs[req.design_id] = {
                "design_id": req.design_id, "design_name": req.design_name,
                "decided_at": response.decided_at.isoformat(),
                "requested_by": req.requested_by, "request_id": key, "actor": actor,
                "procedures": sorted(chosen)}
            engine.applied.update(chosen)
            for procedure_id in chosen:
                engine._rows.pop(procedure_id, None)

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("qc design %s id=%s mode=%s scope=%d changed=%d uncontrollable=%d "
                "actor=%s", key, req.design_id, req.mode, len(scope), changed,
                uncontrollable, actor)
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/methods/comparison                                               #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/methods/comparison", response_model=ComparisonPage,
         tags=["comparison"])
def methods_comparison(
    _: Annotated[str, Depends(require_api_key)],
    site_id: Annotated[list[str] | None, Query(max_length=20)] = None,
    analyte_id: Annotated[list[str] | None, Query(max_length=40)] = None,
    instrument_id: Annotated[list[str] | None, Query(max_length=60)] = None,
    verdict: Annotated[list[Literal["AGREES", "PROPORTIONAL_BIAS",
                                    "DISAGREES_AT_DECISION_LEVEL"]] | None,
                       Query()] = None,
    agrees: Annotated[bool | None, Query()] = None,
    slope_includes_unity: Annotated[bool | None, Query()] = None,
    min_abs_bias_pct: Annotated[float | None, Query(ge=0, le=500)] = None,
    sort_by: Annotated[Literal["bias", "slope", "intercept", "comparison_id"],
                       Query()] = "bias",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ComparisonPage:
    engine = state.engine
    if site_id:
        unknown = sorted(set(site_id) - set(engine.sites))
        if unknown:
            raise api_error(404, "SITE_NOT_FOUND", "Unknown laboratory.",
                            {"unknown": unknown})
    if analyte_id:
        unknown_analyte = sorted(set(analyte_id) - set(engine.analytes))
        if unknown_analyte:
            raise api_error(404, "ANALYTE_NOT_FOUND", "Unknown measurand.",
                            {"unknown": unknown_analyte})
    if instrument_id:
        unknown_instrument = sorted(set(instrument_id) - set(engine.instruments))
        if unknown_instrument:
            raise api_error(404, "INSTRUMENT_NOT_FOUND", "Unknown analyser.",
                            {"unknown": unknown_instrument})

    rows: list[ComparisonRow] = []
    for comparison in engine.comparisons.values():
        procedure = engine.procedures[comparison.procedure_id]
        row = engine.row(procedure)
        if row.comparison is None:
            continue
        analyte = engine.analytes[comparison.analyte_id]
        reference = engine.procedures[comparison.reference_procedure_id]
        if not row.comparison.agrees_at_decision_level:
            decision = "DISAGREES_AT_DECISION_LEVEL"
            note = (f"At {analyte.medical_decision_level} {analyte.unit} this "
                    f"analyser reads "
                    f"{row.comparison.bias_at_decision_level_pct:+.2f} per cent "
                    f"against the site's reference, and the allowable difference is "
                    f"{analyte.desirable_bias_pct:.2f} per cent.")
        elif not row.comparison.slope_includes_unity:
            decision = "PROPORTIONAL_BIAS"
            note = (f"The Deming slope is {row.comparison.slope:.4f} with a "
                    f"confidence interval of {row.comparison.slope_ci_low:.4f} to "
                    f"{row.comparison.slope_ci_high:.4f}, which excludes one; the two "
                    "analysers diverge across the range even though they agree at "
                    "the decision level.")
        else:
            decision = "AGREES"
            note = ("The two analysers agree at the decision level and the slope's "
                    "interval includes one.")
        rows.append(ComparisonRow(
            comparison_id=comparison.comparison_id,
            procedure_id=comparison.procedure_id,
            reference_procedure_id=comparison.reference_procedure_id,
            analyte_id=comparison.analyte_id, analyte_name=analyte.name,
            unit=analyte.unit, site_id=comparison.site_id,
            site_name=engine.sites[comparison.site_id].name,
            instrument_id=procedure.instrument_id,
            reference_instrument_id=reference.instrument_id,
            performed_utc=comparison.performed_utc, comparison=row.comparison,
            verdict=decision, note=note))

    all_rows = list(rows)
    if site_id:
        rows = [r for r in rows if r.site_id in set(site_id)]
    if analyte_id:
        rows = [r for r in rows if r.analyte_id in set(analyte_id)]
    if instrument_id:
        wanted = set(instrument_id)
        rows = [r for r in rows
                if r.instrument_id in wanted or r.reference_instrument_id in wanted]
    if verdict:
        rows = [r for r in rows if r.verdict in set(verdict)]
    if agrees is not None:
        rows = [r for r in rows
                if r.comparison.agrees_at_decision_level is agrees]
    if slope_includes_unity is not None:
        rows = [r for r in rows
                if r.comparison.slope_includes_unity is slope_includes_unity]
    if min_abs_bias_pct is not None:
        rows = [r for r in rows
                if abs(r.comparison.bias_at_decision_level_pct) >= min_abs_bias_pct]

    keys = {
        "bias": lambda r: (abs(r.comparison.bias_at_decision_level_pct),),
        "slope": lambda r: (r.comparison.slope,),
        "intercept": lambda r: (r.comparison.intercept,),
        "comparison_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.comparison_id)
    if sort_by != "comparison_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)

    verdicts: dict[str, int] = defaultdict(int)
    by_analyte: dict[str, int] = defaultdict(int)
    biases: list[float] = []
    for row in rows:
        verdicts[row.verdict] += 1
        by_analyte[row.analyte_id] += 1
        biases.append(abs(row.comparison.bias_at_decision_level_pct))
    biases.sort()
    return ComparisonPage(
        as_of_utc=engine.as_of, standard=engine.policy.standard, data=window,
        pagination=meta,
        summary={
            "comparisons": len(rows),
            "comparisons_before_filters": len(all_rows),
            "verdicts": dict(sorted(verdicts.items())),
            "by_analyte": dict(sorted(by_analyte.items())),
            "absolute_bias_at_decision_level_pct": {
                "median": round(biases[len(biases) // 2], 4) if biases else None,
                "p90": round(biases[int(0.90 * (len(biases) - 1))], 4)
                if biases else None,
                "worst": round(biases[-1], 4) if biases else None},
            "explanation":
                "Deming regression, weighted by the ratio of the two methods' error "
                "variances, with Linnet's jackknife for the confidence limits. The "
                "verdict is taken at the medical decision level rather than over the "
                "whole range, because that is the only concentration where a "
                "disagreement changes what happens to the patient.",
        })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
