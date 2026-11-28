"""
LLM Inference Serving Capacity & GPU Fleet Economics
====================================================

A service over a model-serving fleet: 3,000 deployments of 28 model
architectures on 12 accelerator types, each with its own parallelism,
quantization, batching limits and 24-hour traffic profile.

What it is for
--------------
Serving capacity is not a number you measure once. It falls out of the
architecture, the silicon and the traffic, and it moves the moment any of
them does. This service computes it from first principles, says which
deployments miss their service objectives and why, and rightsizes the fleet
against a budget.

The model, in one paragraph
---------------------------
Decode is memory-bound and prefill is compute-bound, and almost everything
else follows from that. A decode step has to read every weight and every
cached key and value out of memory once, so it costs
``bytes / bandwidth`` seconds no matter how small the batch is; the
arithmetic costs ``2 x active parameters x batch / throughput`` seconds, which
is nothing until the batch is large. The batch that makes those equal is the
roofline crossover, and below it you are paying for silicon that is waiting on
memory. The batch you can actually reach is set by how much key-value cache
fits beside the weights, which is set by the attention scheme, the context
length and the paged-attention block size. Prefill is the other way round: it
is dense arithmetic over the whole prompt, so it is compute-bound, and
chunking it to protect the decode stream is what turns time-to-first-token
into a queueing problem.

What it computes
----------------
* **Memory.** Weights per accelerator at this parallelism and quantization,
  the key-value bytes per token under grouped-query attention, the paged
  block rounding, and how many sequences are left room for.
* **Time.** A decode step as the greater of the memory time and the compute
  time, plus the tensor-parallel all-reduce and the pipeline bubble. Prefill
  as chunked dense arithmetic. Queueing on top of both.
* **The roofline.** Where the crossover batch sits, which side of it this
  deployment is on, and what that means for whether speculative decoding is
  worth anything.
* **Money.** Cost per million tokens over the day, against the class target.

Endpoints
---------
GET  /api/v1/deployments/capacity   Per-deployment sizing, timing and findings.
POST /api/v1/fleet/plan             Rightsize the fleet (SIMULATE/COMMIT).
GET  /api/v1/models/roofline        Model x accelerator roofline analysis.
GET  /health                        Liveness and readiness.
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
from dataclasses import dataclass

BASE_DIR = Path(__file__).resolve().parent
GIB = 1024 ** 3

# =========================================================================== #
# Service infrastructure: settings base, errors, security, dataset IO         #
# =========================================================================== #
DEV_API_KEY = "dev-infer-key-change-me"
CENT = Decimal("0.01")


class ServiceSettings(BaseSettings):
    """Common runtime settings. Every field can be overridden with ``INFER_<FIELD_NAME>``."""

    model_config = SettingsConfigDict(env_prefix="INFER_", env_file=".env", extra="ignore")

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
        logging.getLogger("security").warning("Default development API key is active -- set INFER_API_KEYS.")


class Settings(ServiceSettings):
    dataset_path: Path = BASE_DIR / "inference_fleet.json"
    max_plan_deployments: int = Field(default=600, ge=1, le=10_000)
    max_replicas_searched: int = Field(default=64, ge=1, le=4096)
    roofline_batch_sizes: list[int] = Field(
        default_factory=lambda: [1, 4, 16, 64, 256, 1024])


settings = Settings()
logger = configure_logging("infer")

NANO = Decimal("0.000000001")


def unit_price(value: Decimal) -> Decimal:
    """Round a per-million-token price finely, not to the cent.

    Rounding a unit price to cents turns every cheap deployment into zero and makes the
    comparison against a target meaningless.
    """
    return value.quantize(NANO, rounding=ROUND_HALF_UP)

FLAGS = {
    "WEIGHTS_DO_NOT_FIT": "The weights alone exceed the memory available at this "
                          "parallelism and quantization; nothing serves.",
    "KV_BUDGET_EXHAUSTED": "Not even one sequence of this length fits beside the weights.",
    "BATCH_LIMITED_BY_MEMORY": "The configured batch is larger than the key-value cache "
                               "can hold, so the extra slots do nothing.",
    "KV_HEADS_NOT_DIVISIBLE_BY_TP": "The key-value heads do not divide across the tensor "
                                    "shards, so some of them are replicated and the cache "
                                    "costs more than it should.",
    "TENSOR_PARALLEL_CROSSES_NODE": "The tensor shards span more than one node, putting "
                                    "every all-reduce on the slow fabric.",
    "QUANTIZATION_UNSUPPORTED_BY_ACCELERATOR": "This accelerator has no throughput at the "
                                               "numeric format configured.",
    "QUANTIZATION_QUALITY_RISK": "The quality this format costs is more than the service "
                                 "class allows.",
    "KV_QUANTIZATION_UNSUPPORTED": "This format is not usable for the key-value cache.",
    "CONTEXT_EXCEEDS_MODEL_LIMIT": "The prompt and the answer together are longer than the "
                                   "model's window.",
    "SINGLE_POINT_OF_FAILURE": "Fewer replicas than the service class requires to survive "
                               "losing one.",
    "TTFT_SLO_BREACH": "Time to first token is over the class target.",
    "TPOT_SLO_BREACH": "Time per output token is over the class target.",
    "CAPACITY_EXCEEDED": "The busiest hour asks for more than the fleet can serve; the "
                         "queue does not drain.",
    "UNDERUTILISED": "The busiest hour uses almost none of what is deployed.",
    "MFU_BELOW_FLOOR": "The accelerators are busy and still doing very little arithmetic.",
    "MEMORY_BOUND_LOW_BATCH": "The batch is below the roofline crossover, so throughput is "
                              "limited by memory bandwidth and there is headroom to batch "
                              "further.",
    "COMPUTE_BOUND_SATURATED": "The batch is at or past the crossover; more batching buys "
                               "latency, not throughput.",
    "TENSOR_PARALLEL_COMMS_DOMINATES": "The all-reduce is a large share of the step; the "
                                       "parallelism is costing more than it buys.",
    "PIPELINE_BUBBLE_EXCESSIVE": "Too few microbatches in flight for this pipeline depth; "
                                 "the stages spend their time idle.",
    "FRAGMENTATION_WASTE_HIGH": "The paged block size wastes a large share of the cache on "
                                "short sequences.",
    "SPECULATIVE_DECODING_UNPROFITABLE": "At this acceptance rate, or at this batch, the "
                                         "draft costs more than it saves.",
    "COST_PER_MTOK_ABOVE_TARGET": "A million tokens costs more than the class target.",
}

SEVERITY_OF_FLAG = {
    "WEIGHTS_DO_NOT_FIT": "CRITICAL", "KV_BUDGET_EXHAUSTED": "CRITICAL",
    "CAPACITY_EXCEEDED": "CRITICAL", "TTFT_SLO_BREACH": "HIGH", "TPOT_SLO_BREACH": "HIGH",
    "BATCH_LIMITED_BY_MEMORY": "MEDIUM", "KV_HEADS_NOT_DIVISIBLE_BY_TP": "LOW",
    "TENSOR_PARALLEL_CROSSES_NODE": "MEDIUM",
    "QUANTIZATION_UNSUPPORTED_BY_ACCELERATOR": "HIGH",
    "QUANTIZATION_QUALITY_RISK": "HIGH", "KV_QUANTIZATION_UNSUPPORTED": "HIGH",
    "CONTEXT_EXCEEDS_MODEL_LIMIT": "CRITICAL", "SINGLE_POINT_OF_FAILURE": "HIGH",
    "UNDERUTILISED": "MEDIUM", "MFU_BELOW_FLOOR": "MEDIUM",
    "MEMORY_BOUND_LOW_BATCH": "LOW", "COMPUTE_BOUND_SATURATED": "LOW",
    "TENSOR_PARALLEL_COMMS_DOMINATES": "MEDIUM", "PIPELINE_BUBBLE_EXCESSIVE": "MEDIUM",
    "FRAGMENTATION_WASTE_HIGH": "LOW", "SPECULATIVE_DECODING_UNPROFITABLE": "MEDIUM",
    "COST_PER_MTOK_ABOVE_TARGET": "MEDIUM",
}
SEVERITY_RANK = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}

BLOCKING_FLAGS = ("WEIGHTS_DO_NOT_FIT", "KV_BUDGET_EXHAUSTED",
                  "QUANTIZATION_UNSUPPORTED_BY_ACCELERATOR", "CONTEXT_EXCEEDS_MODEL_LIMIT")


# =========================================================================== #
# Dataset models                                                              #
# =========================================================================== #
class Platform(StrictModel):
    name: str
    standard: str
    as_of_utc: datetime
    paged_attention_block_tokens: int = Field(ge=1, le=4096)
    framework_overhead_fraction: float = Field(ge=0, lt=1)
    activation_workspace_gib: float = Field(ge=0, le=256)
    mfu_prefill: float = Field(gt=0, le=1)
    mfu_decode: float = Field(gt=0, le=1)
    mfu_floor: float = Field(ge=0, le=1)
    target_peak_utilisation: float = Field(gt=0, le=1)
    underutilised_floor: float = Field(ge=0, le=1)
    comms_dominates_fraction: float = Field(gt=0, le=1)
    pipeline_bubble_max_fraction: float = Field(gt=0, le=1)
    fragmentation_waste_max_pct: float = Field(ge=0, le=100)
    speculative_decoding_min_speedup: float = Field(ge=1)
    speculative_decoding_draft_cost_ratio: float = Field(gt=0, le=1)
    pipeline_microbatch_seqs: int = Field(ge=1, le=4096)
    all_reduces_per_layer: int = Field(ge=1, le=16)
    activation_bytes: int = Field(ge=1, le=8)
    hours_per_day: int = Field(ge=1, le=24)
    notes: str

    @field_validator("as_of_utc")
    @classmethod
    def _aware(cls, value: datetime) -> datetime:
        return require_aware(value, "as_of_utc")


class Model(StrictModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    model_id: str
    family: str
    layers: int = Field(ge=1, le=512)
    hidden_size: int = Field(ge=1)
    intermediate_size: int = Field(ge=1)
    attention_heads: int = Field(ge=1)
    kv_heads: int = Field(ge=1)
    head_dim: int = Field(ge=1)
    vocab_size: int = Field(ge=1)
    max_context_tokens: int = Field(ge=1)
    tied_embeddings: bool
    num_experts: int = Field(ge=0)
    active_experts: int = Field(ge=0)
    total_parameters: int = Field(ge=1)
    active_parameters: int = Field(ge=1)
    attention_scheme: str
    note: str


class Accelerator(StrictModel):
    accelerator_id: str
    name: str
    hbm_gib: int = Field(ge=1)
    hbm_bandwidth_gb_s: int = Field(ge=1)
    dense_tflop_s: dict[str, float]
    interconnect_gb_s: int = Field(ge=1)
    accelerators_per_node: int = Field(ge=1, le=64)
    board_power_w: int = Field(ge=1)
    price_per_hour_usd: Decimal = Field(ge=0)
    machine_balance_flops_per_byte: float = Field(ge=0)
    note: str


class Quantization(StrictModel):
    quantization_id: str
    bytes_per_value: float = Field(gt=0, le=8)
    quality_delta: float = Field(ge=0, le=1)
    usable_for_kv_cache: bool
    throughput_field: str
    note: str


class SloClass(StrictModel):
    slo_class: str
    ttft_p95_ms: float = Field(gt=0)
    tpot_p95_ms: float = Field(gt=0)
    minimum_replicas: int = Field(ge=1)
    max_quality_delta: float = Field(ge=0, le=1)
    cost_target_per_mtok_usd: Decimal = Field(ge=0)
    note: str


class TrafficHour(StrictModel):
    hour_utc: int = Field(ge=0, le=23)
    requests_per_second: float = Field(gt=0)
    mean_input_tokens: int = Field(ge=1)
    mean_output_tokens: int = Field(ge=1)
    p95_input_tokens: int = Field(ge=1)


class Speculative(StrictModel):
    enabled: bool
    draft_model_id: str | None
    gamma: int = Field(ge=0, le=32)
    acceptance_rate: float = Field(gt=0, lt=1)


class Deployment(StrictModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    deployment_id: str
    tenant: str
    region: str
    model_id: str
    accelerator_id: str
    tensor_parallel: int = Field(ge=1, le=64)
    pipeline_parallel: int = Field(ge=1, le=32)
    replicas: int = Field(ge=1, le=4096)
    weight_quantization: str
    kv_cache_quantization: str
    max_num_seqs: int = Field(ge=1, le=16384)
    max_batch_tokens: int = Field(ge=1, le=1_048_576)
    paged_block_tokens: int = Field(ge=1, le=4096)
    speculative_decoding: Speculative
    slo_class: str
    cost_target_per_mtok_usd: float = Field(ge=0)
    hourly_traffic: list[TrafficHour] = Field(min_length=1, max_length=24)
    synthetic_scenario: str
    synthetic_expected_flags: list[str]


# =========================================================================== #
# Response models                                                             #
# =========================================================================== #
class MemoryView(BaseModel):
    accelerators_per_replica: int
    hbm_bytes_per_accelerator: int
    weight_bytes_total: int
    weight_bytes_per_accelerator: int
    activation_workspace_bytes: int
    framework_overhead_bytes: int
    usable_kv_bytes_per_accelerator: float
    weights_fit: bool
    kv_bytes_per_token: float
    kv_heads_per_shard: float
    kv_heads_divide_evenly: bool
    sequence_tokens: int
    paged_block_tokens: int
    padded_sequence_tokens: int
    fragmentation_waste_pct: float
    kv_tokens_affordable: float
    sequences_by_memory: int
    configured_max_sequences: int
    effective_batch: int
    max_context_that_fits_one_sequence: int


class StepView(BaseModel):
    memory_seconds: float
    compute_seconds: float
    bound_by: str
    all_reduce_seconds: float
    all_reduce_share_pct: float
    pipeline_microbatches: int
    pipeline_bubble_fraction: float
    step_seconds: float
    tpot_ms: float
    tpot_target_ms: float
    meets_tpot: bool


class PrefillView(BaseModel):
    prompt_tokens: int
    chunk_tokens: int
    chunks: int
    chunk_seconds: float
    prefill_seconds: float
    queue_seconds: float | None
    ttft_ms: float | None
    ttft_target_ms: float
    meets_ttft: bool


class RooflineView(BaseModel):
    machine_balance_flops_per_byte: float
    crossover_batch: float
    effective_batch: int
    below_crossover: bool
    headroom_batches: float
    arithmetic_intensity_flops_per_byte: float
    peak_tflop_s: float
    achieved_tflop_s: float
    model_flops_utilisation: float
    mfu_floor: float


class ThroughputView(BaseModel):
    output_tokens_per_second_per_replica: float
    input_tokens_per_second_per_replica: float
    replicas: int
    capacity_output_tokens_per_second: float
    capacity_input_tokens_per_second: float
    offered_output_tokens_per_second: float
    offered_input_tokens_per_second: float
    utilisation: float
    utilisation_output: float
    utilisation_input: float
    peak_hour_utc: int


class SpeculativeView(BaseModel):
    enabled: bool
    draft_model_id: str | None
    gamma: int
    acceptance_rate: float
    expected_tokens_per_verification: float
    draft_cost_factor: float
    speedup: float
    profitable: bool
    reason: str


class CostView(BaseModel):
    accelerators_total: int
    price_per_accelerator_hour_usd: str
    cost_per_hour_usd: str
    cost_per_day_usd: str
    tokens_per_day: float
    cost_per_mtok_usd: str
    cost_target_per_mtok_usd: str
    within_target: bool
    power_kw: float


class DeploymentRow(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    deployment_id: str
    tenant: str
    region: str
    model_id: str
    model_family: str
    parameters_total: int
    parameters_active: int
    attention_scheme: str
    accelerator_id: str
    accelerator_name: str
    tensor_parallel: int
    pipeline_parallel: int
    weight_quantization: str
    kv_cache_quantization: str
    slo_class: str
    memory: MemoryView
    step: StepView
    prefill: PrefillView
    roofline: RooflineView
    throughput: ThroughputView
    speculative: SpeculativeView
    cost: CostView
    severity: str | None
    flags: list[str]
    flag_notes: list[str]
    plan_id: str | None
    recommended_change: str | None


class CapacityPage(BaseModel):
    as_of_utc: datetime
    standard: str
    data: list[DeploymentRow]
    pagination: PageMeta
    summary: dict[str, Any]


class PlanRequest(StrictModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    request_id: uuid.UUID
    mode: Literal["SIMULATE", "COMMIT"] = "SIMULATE"
    plan_id: str = Field(pattern=r"^FLEET-[A-Z0-9-]{3,24}$")
    plan_name: str = Field(min_length=3, max_length=160)
    requested_by: str = Field(min_length=2, max_length=80)
    tenant: list[str] | None = Field(default=None, max_length=24)
    region: list[str] | None = Field(default=None, max_length=16)
    slo_class: list[str] | None = Field(default=None, max_length=8)
    deployment_id: list[str] | None = Field(default=None, max_length=600)
    flag: list[str] | None = Field(default=None, max_length=24)
    objective: Literal["MEET_SLO", "MINIMISE_COST"] = "MEET_SLO"
    allow_requantisation: bool = True
    allow_reshard: bool = True
    max_accelerators: int | None = Field(default=None, ge=1, le=1_000_000)
    note: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _coherent(self) -> "PlanRequest":
        for name in ("tenant", "region", "slo_class", "deployment_id", "flag"):
            value = getattr(self, name)
            if value is not None and len(set(value)) != len(value):
                raise ValueError(f"{name} must be distinct")
        return self


class Recommendation(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    deployment_id: str
    model_id: str
    action: str
    from_config: dict[str, Any]
    to_config: dict[str, Any]
    accelerators_before: int
    accelerators_after: int
    accelerator_delta: int
    cost_per_day_before_usd: str
    cost_per_day_after_usd: str
    cost_delta_usd: str
    meets_slo_before: bool
    meets_slo_after: bool
    resolved_flags: list[str]
    remaining_flags: list[str]
    rationale: str


class PlanResponse(BaseModel):
    request_id: uuid.UUID
    idempotent_replay: bool
    mode: str
    committed: bool
    plan_id: str
    plan_name: str
    requested_by: str
    planned_at: datetime
    objective: str
    scope: dict[str, Any]
    deployments_in_scope: int
    deployments_changed: int
    deployments_unfixable: int
    accelerators_before: int
    accelerators_after: int
    accelerator_delta: int
    cost_per_day_before_usd: str
    cost_per_day_after_usd: str
    cost_delta_usd: str
    slo_met_before: int
    slo_met_after: int
    recommendations: list[Recommendation]
    unfixable: list[dict[str, Any]]
    budget: dict[str, Any]
    warnings: list[str]


class RooflineRow(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    accelerator_id: str
    weight_quantization: str
    tensor_parallel: int
    accelerators_per_replica: int
    weight_bytes_per_accelerator: int
    weights_fit: bool
    kv_bytes_per_token: float
    max_context_tokens_one_sequence: int
    machine_balance_flops_per_byte: float
    crossover_batch: float
    memory_seconds_at_batch: dict[str, float]
    compute_seconds_at_batch: dict[str, float]
    tokens_per_second_at_batch: dict[str, float]
    bound_at_batch: dict[str, str]
    note: str


class RooflinePage(BaseModel):
    as_of_utc: datetime
    standard: str
    batch_sizes: list[int]
    data: list[RooflineRow]
    pagination: PageMeta
    summary: dict[str, Any]


# =========================================================================== #
# Engine                                                                      #
# =========================================================================== #
@dataclass
class Sizing:
    """Everything the performance model produces for one configuration."""

    shards: int
    weight_bytes_total: float
    weight_bytes_per_accelerator: float
    usable_bytes: float
    weights_fit: bool
    kv_heads_per_shard: float
    kv_heads_divisible: bool
    effective_kv_heads: int
    kv_bytes_per_token: float
    sequence_tokens: int
    padded_tokens: int
    fragmentation_pct: float
    kv_tokens_affordable: float
    sequences_by_memory: int
    batch: int
    memory_seconds: float
    compute_seconds: float
    comms_seconds: float
    microbatches: int
    bubble_fraction: float
    step_total_seconds: float
    tpot_ms: float
    crossover_batch: float
    chunk_tokens: int
    chunks: int
    chunk_seconds: float
    prefill_seconds: float
    queue_seconds: float
    ttft_ms: float
    utilisation: float
    utilisation_output: float
    utilisation_input: float
    output_tokens_per_second: float
    input_tokens_per_second: float
    mfu: float
    achieved_flops: float
    peak_flops: float
    quantization_supported: bool
    prompt_tokens: int
    peak_output_tokens: int
    peak_hour: TrafficHour


class Engine:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.metadata = raw.get("metadata", {})
        self.platform = Platform.model_validate(raw["platform"])
        self.models = {m.model_id: m for m in parse_rows(Model, raw, "models")}
        self.accelerators = {a.accelerator_id: a
                             for a in parse_rows(Accelerator, raw, "accelerators")}
        self.quantizations = {q.quantization_id: q
                              for q in parse_rows(Quantization, raw, "quantizations")}
        self.slo_classes = {s.slo_class: s for s in parse_rows(SloClass, raw, "slo_classes")}
        self.deployments = {d.deployment_id: d
                            for d in parse_rows(Deployment, raw, "deployments")}
        self.as_of = self.platform.as_of_utc
        self.lock = threading.RLock()
        self.plans: dict[str, dict[str, Any]] = {}
        self._rows: dict[str, DeploymentRow] = {}

        for deployment in self.deployments.values():
            for field, table, label in (
                    (deployment.model_id, self.models, "model"),
                    (deployment.accelerator_id, self.accelerators, "accelerator"),
                    (deployment.weight_quantization, self.quantizations, "weight format"),
                    (deployment.kv_cache_quantization, self.quantizations, "kv format"),
                    (deployment.slo_class, self.slo_classes, "service class")):
                if field not in table:
                    raise ValueError(f"{deployment.deployment_id}: unknown {label} {field}")

    # ------------------------------------------------------------------ #
    @staticmethod
    def ceil_div(numerator: float, denominator: float) -> int:
        return int(math.ceil(numerator / denominator)) if denominator > 0 else 0

    def peak_hour(self, deployment: Deployment) -> TrafficHour:
        """The hour the deployment is judged on: the one carrying the most tokens."""
        return max(deployment.hourly_traffic,
                   key=lambda h: h.requests_per_second
                   * (h.mean_input_tokens + h.mean_output_tokens))

    def daily_tokens(self, deployment: Deployment) -> float:
        return sum(h.requests_per_second * 3600.0
                   * (h.mean_input_tokens + h.mean_output_tokens)
                   for h in deployment.hourly_traffic)

    # ------------------------------------------------------------------ #
    def size(self, deployment: Deployment, *, tensor_parallel: int | None = None,
             pipeline_parallel: int | None = None, replicas: int | None = None,
             weight_quantization: str | None = None,
             kv_cache_quantization: str | None = None,
             max_num_seqs: int | None = None) -> Sizing:
        """Size, time and load one configuration at its busiest hour.

        Every override defaults to what the deployment is configured with, so the same
        function serves the posture view and the search the planner runs over
        alternatives.
        """
        platform = self.platform
        model = self.models[deployment.model_id]
        accelerator = self.accelerators[deployment.accelerator_id]
        weight_q = self.quantizations[weight_quantization or deployment.weight_quantization]
        kv_q = self.quantizations[kv_cache_quantization or deployment.kv_cache_quantization]
        tp = tensor_parallel or deployment.tensor_parallel
        pp = pipeline_parallel or deployment.pipeline_parallel
        reps = replicas or deployment.replicas
        configured_seqs = max_num_seqs or deployment.max_num_seqs
        shards = tp * pp
        layers_per_stage = model.layers / pp
        peak = self.peak_hour(deployment)

        # ---- memory -------------------------------------------------------
        weight_bytes_total = model.total_parameters * weight_q.bytes_per_value
        weight_bytes_per_accelerator = weight_bytes_total / shards
        hbm_bytes = accelerator.hbm_gib * GIB
        workspace_bytes = platform.activation_workspace_gib * GIB
        usable_bytes = (hbm_bytes * (1.0 - platform.framework_overhead_fraction)
                        - weight_bytes_per_accelerator - workspace_bytes)
        weights_fit = usable_bytes > 0

        kv_heads_divisible = model.kv_heads % tp == 0
        effective_kv_heads = (model.kv_heads // tp if kv_heads_divisible
                              else math.ceil(model.kv_heads / tp))
        kv_bytes_per_token = (2 * layers_per_stage * effective_kv_heads * model.head_dim
                              * kv_q.bytes_per_value)

        block = deployment.paged_block_tokens
        sequence_tokens = peak.mean_input_tokens + peak.mean_output_tokens
        padded_tokens = self.ceil_div(sequence_tokens, block) * block
        fragmentation_pct = ((padded_tokens - sequence_tokens) / padded_tokens * 100.0
                             if padded_tokens > 0 else 0.0)
        kv_tokens_affordable = (usable_bytes / kv_bytes_per_token
                                if weights_fit and kv_bytes_per_token > 0 else 0.0)
        sequences_by_memory = (int(kv_tokens_affordable // padded_tokens)
                               if padded_tokens > 0 else 0)
        batch = max(0, min(configured_seqs, sequences_by_memory))

        # ---- one decode step ----------------------------------------------
        bandwidth_bytes = accelerator.hbm_bandwidth_gb_s * 1e9
        peak_flops = accelerator.dense_tflop_s.get(weight_q.throughput_field, 0.0) * 1e12
        quantization_supported = peak_flops > 0
        if not quantization_supported:
            peak_flops = accelerator.dense_tflop_s["fp16"] * 1e12

        kv_read_bytes = batch * padded_tokens * kv_bytes_per_token
        memory_seconds = (weight_bytes_per_accelerator + kv_read_bytes) / bandwidth_bytes
        decode_flops = 2 * model.active_parameters * batch / shards
        compute_seconds = (decode_flops / (peak_flops * platform.mfu_decode)
                           if peak_flops > 0 else 0.0)
        step_seconds = max(memory_seconds, compute_seconds)

        if tp > 1:
            message_bytes = batch * model.hidden_size * platform.activation_bytes
            ring_factor = 2.0 * (tp - 1) / tp
            comms_seconds = (layers_per_stage * platform.all_reduces_per_layer * ring_factor
                             * message_bytes / (accelerator.interconnect_gb_s * 1e9))
        else:
            comms_seconds = 0.0
        microbatches = max(1, batch // platform.pipeline_microbatch_seqs)
        bubble_fraction = ((pp - 1) / (microbatches + pp - 1)) if pp > 1 else 0.0
        step_total_seconds = (step_seconds + comms_seconds) / (1.0 - bubble_fraction)
        tpot_ms = step_total_seconds * 1000.0

        crossover_batch = (weight_bytes_per_accelerator * peak_flops * platform.mfu_decode
                           * shards / (2 * model.active_parameters * bandwidth_bytes)
                           if model.active_parameters > 0 else 0.0)

        # ---- prefill -------------------------------------------------------
        prompt_tokens = peak.p95_input_tokens
        chunk_tokens = min(deployment.max_batch_tokens, max(1, prompt_tokens))
        chunks = self.ceil_div(prompt_tokens, chunk_tokens)
        chunk_flops = (2 * model.active_parameters * chunk_tokens
                       + 4 * model.layers * chunk_tokens ** 2 * model.hidden_size) / shards
        chunk_seconds = (chunk_flops / (peak_flops * platform.mfu_prefill)
                         if peak_flops > 0 else 0.0)
        if tp > 1:
            prefill_message = chunk_tokens * model.hidden_size * platform.activation_bytes
            chunk_seconds += (layers_per_stage * platform.all_reduces_per_layer
                              * (2.0 * (tp - 1) / tp) * prefill_message
                              / (accelerator.interconnect_gb_s * 1e9))
        prefill_seconds = chunks * chunk_seconds

        # ---- capacity and the queue ---------------------------------------
        output_tps = batch / step_total_seconds if step_total_seconds > 0 else 0.0
        input_tps = chunk_tokens / step_total_seconds if step_total_seconds > 0 else 0.0
        offered_output = peak.requests_per_second * peak.mean_output_tokens
        offered_input = peak.requests_per_second * peak.mean_input_tokens
        capacity_output = reps * output_tps
        capacity_input = reps * input_tps
        utilisation_output = (offered_output / capacity_output if capacity_output > 0
                              else math.inf)
        utilisation_input = (offered_input / capacity_input if capacity_input > 0
                             else math.inf)
        utilisation = max(utilisation_output, utilisation_input)
        queue_seconds = (step_total_seconds * utilisation / (1.0 - utilisation)
                         if utilisation < 1.0 else math.inf)
        ttft_ms = (queue_seconds + prefill_seconds) * 1000.0

        achieved_flops = ((offered_input + offered_output) * 2 * model.active_parameters
                          / reps / shards) if reps > 0 else 0.0
        mfu = achieved_flops / peak_flops if peak_flops > 0 else 0.0

        return Sizing(
            shards=shards, weight_bytes_total=weight_bytes_total,
            weight_bytes_per_accelerator=weight_bytes_per_accelerator,
            usable_bytes=usable_bytes, weights_fit=weights_fit,
            kv_heads_per_shard=model.kv_heads / tp, kv_heads_divisible=kv_heads_divisible,
            effective_kv_heads=effective_kv_heads, kv_bytes_per_token=kv_bytes_per_token,
            sequence_tokens=sequence_tokens, padded_tokens=padded_tokens,
            fragmentation_pct=fragmentation_pct, kv_tokens_affordable=kv_tokens_affordable,
            sequences_by_memory=sequences_by_memory, batch=batch,
            memory_seconds=memory_seconds, compute_seconds=compute_seconds,
            comms_seconds=comms_seconds, microbatches=microbatches,
            bubble_fraction=bubble_fraction, step_total_seconds=step_total_seconds,
            tpot_ms=tpot_ms, crossover_batch=crossover_batch, chunk_tokens=chunk_tokens,
            chunks=chunks, chunk_seconds=chunk_seconds, prefill_seconds=prefill_seconds,
            queue_seconds=queue_seconds, ttft_ms=ttft_ms, utilisation=utilisation,
            utilisation_output=utilisation_output, utilisation_input=utilisation_input,
            output_tokens_per_second=output_tps, input_tokens_per_second=input_tps,
            mfu=mfu, achieved_flops=achieved_flops, peak_flops=peak_flops,
            quantization_supported=quantization_supported, prompt_tokens=prompt_tokens,
            peak_output_tokens=peak.mean_output_tokens, peak_hour=peak)

    # ------------------------------------------------------------------ #
    def speculative_economics(self, deployment: Deployment,
                              sizing: Sizing) -> tuple[float, float, float, bool, str]:
        """Expected tokens per verification, the draft's cost, and whether it pays.

        A draft model proposes gamma tokens and the target verifies them in one forward
        pass. The expected number accepted is the sum of the acceptance rate's powers,
        which is where the familiar geometric expression comes from. It only pays while
        the target is memory-bound: verifying several tokens costs one pass over the
        weights either way. Past the crossover the arithmetic is the constraint, and
        verifying tokens that are then thrown away is pure waste.
        """
        spec = deployment.speculative_decoding
        ratio = self.platform.speculative_decoding_draft_cost_ratio
        alpha, gamma = spec.acceptance_rate, spec.gamma
        expected = ((1.0 - alpha ** (gamma + 1)) / (1.0 - alpha) if alpha < 1.0
                    else float(gamma + 1))
        cost_factor = 1.0 + gamma * ratio
        speedup = expected / cost_factor
        below = sizing.batch < sizing.crossover_batch
        if not spec.enabled:
            worth = (below and speedup >= self.platform.speculative_decoding_min_speedup)
            return (expected, cost_factor, speedup, worth,
                    f"Not enabled. At this batch it would be worth {speedup:.2f}x, which "
                    f"{'would' if worth else 'would not'} pay.")
        if not below:
            return (expected, cost_factor, speedup, False,
                    f"The batch of {sizing.batch} is at or past the crossover of "
                    f"{sizing.crossover_batch:.0f}, so the step is already compute-bound "
                    "and verifying speculative tokens only adds arithmetic.")
        if speedup < self.platform.speculative_decoding_min_speedup:
            return (expected, cost_factor, speedup, False,
                    f"An acceptance rate of {alpha:.2f} over {gamma} draft tokens yields "
                    f"{expected:.2f} accepted per verification against a draft cost of "
                    f"{cost_factor:.2f}, a speed-up of {speedup:.2f} which is below the "
                    f"{self.platform.speculative_decoding_min_speedup:.2f} threshold.")
        return (expected, cost_factor, speedup, True,
                f"{expected:.2f} tokens accepted per verification for a draft cost of "
                f"{cost_factor:.2f}, a speed-up of {speedup:.2f} while the step is still "
                "memory-bound.")

    def cost_of(self, deployment: Deployment, sizing: Sizing,
                replicas: int | None = None) -> tuple[Decimal, Decimal, float, Decimal]:
        accelerator = self.accelerators[deployment.accelerator_id]
        reps = replicas or deployment.replicas
        total = sizing.shards * reps
        per_hour = accelerator.price_per_hour_usd * total
        per_day = per_hour * 24
        tokens = self.daily_tokens(deployment)
        per_mtok = (per_day / Decimal(str(tokens / 1e6)) if tokens > 0
                    else Decimal("999999"))
        return per_hour, per_day, tokens, per_mtok

    def flags_for(self, deployment: Deployment, sizing: Sizing, profitable: bool,
                  cost_per_mtok: Decimal) -> list[str]:
        platform = self.platform
        model = self.models[deployment.model_id]
        accelerator = self.accelerators[deployment.accelerator_id]
        weight_q = self.quantizations[deployment.weight_quantization]
        kv_q = self.quantizations[deployment.kv_cache_quantization]
        slo = self.slo_classes[deployment.slo_class]
        flags: list[str] = []

        if not sizing.weights_fit:
            flags.append("WEIGHTS_DO_NOT_FIT")
        if sizing.weights_fit and sizing.sequences_by_memory < 1:
            flags.append("KV_BUDGET_EXHAUSTED")
        if sizing.weights_fit and sizing.sequences_by_memory >= 1 \
                and deployment.max_num_seqs > sizing.sequences_by_memory:
            flags.append("BATCH_LIMITED_BY_MEMORY")
        if not sizing.kv_heads_divisible:
            flags.append("KV_HEADS_NOT_DIVISIBLE_BY_TP")
        if deployment.tensor_parallel > accelerator.accelerators_per_node:
            flags.append("TENSOR_PARALLEL_CROSSES_NODE")
        if not sizing.quantization_supported:
            flags.append("QUANTIZATION_UNSUPPORTED_BY_ACCELERATOR")
        if weight_q.quality_delta > slo.max_quality_delta:
            flags.append("QUANTIZATION_QUALITY_RISK")
        if not kv_q.usable_for_kv_cache:
            flags.append("KV_QUANTIZATION_UNSUPPORTED")
        if sizing.prompt_tokens + sizing.peak_output_tokens > model.max_context_tokens:
            flags.append("CONTEXT_EXCEEDS_MODEL_LIMIT")
        if deployment.replicas < slo.minimum_replicas:
            flags.append("SINGLE_POINT_OF_FAILURE")

        if sizing.batch > 0:
            if sizing.tpot_ms > slo.tpot_p95_ms:
                flags.append("TPOT_SLO_BREACH")
            if sizing.ttft_ms > slo.ttft_p95_ms:
                flags.append("TTFT_SLO_BREACH")
            if sizing.utilisation >= 1.0:
                flags.append("CAPACITY_EXCEEDED")
            elif sizing.utilisation < platform.underutilised_floor:
                flags.append("UNDERUTILISED")
            if sizing.utilisation >= platform.underutilised_floor \
                    and sizing.mfu < platform.mfu_floor:
                flags.append("MFU_BELOW_FLOOR")
            below = sizing.batch < sizing.crossover_batch
            if below and sizing.utilisation >= platform.underutilised_floor:
                flags.append("MEMORY_BOUND_LOW_BATCH")
            if not below:
                flags.append("COMPUTE_BOUND_SATURATED")
            denominator = sizing.step_total_seconds * (1.0 - sizing.bubble_fraction)
            if denominator > 0 and sizing.comms_seconds / denominator \
                    > platform.comms_dominates_fraction:
                flags.append("TENSOR_PARALLEL_COMMS_DOMINATES")
            if sizing.bubble_fraction > platform.pipeline_bubble_max_fraction:
                flags.append("PIPELINE_BUBBLE_EXCESSIVE")
            if sizing.fragmentation_pct > platform.fragmentation_waste_max_pct:
                flags.append("FRAGMENTATION_WASTE_HIGH")
            if deployment.speculative_decoding.enabled and not profitable:
                flags.append("SPECULATIVE_DECODING_UNPROFITABLE")
            if float(cost_per_mtok) > deployment.cost_target_per_mtok_usd:
                flags.append("COST_PER_MTOK_ABOVE_TARGET")
        return sorted(set(flags))

    # ------------------------------------------------------------------ #
    def max_context_one_sequence(self, deployment: Deployment, sizing: Sizing) -> int:
        if not sizing.weights_fit or sizing.kv_bytes_per_token <= 0:
            return 0
        model = self.models[deployment.model_id]
        tokens = int(sizing.usable_bytes // sizing.kv_bytes_per_token)
        return min(tokens, model.max_context_tokens)

    def row(self, deployment: Deployment) -> DeploymentRow:
        with self.lock:
            cached = self._rows.get(deployment.deployment_id)
            if cached is None:
                cached = self._build_row(deployment)
                self._rows[deployment.deployment_id] = cached
            return cached

    def _build_row(self, deployment: Deployment) -> DeploymentRow:
        platform = self.platform
        model = self.models[deployment.model_id]
        accelerator = self.accelerators[deployment.accelerator_id]
        slo = self.slo_classes[deployment.slo_class]
        sizing = self.size(deployment)
        expected, cost_factor, speedup, profitable, reason = \
            self.speculative_economics(deployment, sizing)
        per_hour, per_day, tokens, per_mtok = self.cost_of(deployment, sizing)
        flags = self.flags_for(deployment, sizing, profitable, per_mtok)
        severity = None
        if flags:
            severity = max((SEVERITY_OF_FLAG[f] for f in flags),
                           key=lambda s: SEVERITY_RANK[s])
        finite_ttft = None if math.isinf(sizing.ttft_ms) else sizing.ttft_ms
        denominator = sizing.step_total_seconds * (1.0 - sizing.bubble_fraction)
        plan_id, change = None, None
        for plan in self.plans.values():
            if deployment.deployment_id in plan["changes"]:
                plan_id = plan["plan_id"]
                change = plan["changes"][deployment.deployment_id]
                break
        return DeploymentRow(
            deployment_id=deployment.deployment_id, tenant=deployment.tenant,
            region=deployment.region, model_id=deployment.model_id,
            model_family=model.family, parameters_total=model.total_parameters,
            parameters_active=model.active_parameters,
            attention_scheme=model.attention_scheme,
            accelerator_id=deployment.accelerator_id, accelerator_name=accelerator.name,
            tensor_parallel=deployment.tensor_parallel,
            pipeline_parallel=deployment.pipeline_parallel,
            weight_quantization=deployment.weight_quantization,
            kv_cache_quantization=deployment.kv_cache_quantization,
            slo_class=deployment.slo_class,
            memory=MemoryView(
                accelerators_per_replica=sizing.shards,
                hbm_bytes_per_accelerator=accelerator.hbm_gib * GIB,
                weight_bytes_total=int(sizing.weight_bytes_total),
                weight_bytes_per_accelerator=int(sizing.weight_bytes_per_accelerator),
                activation_workspace_bytes=int(platform.activation_workspace_gib * GIB),
                framework_overhead_bytes=int(accelerator.hbm_gib * GIB
                                             * platform.framework_overhead_fraction),
                usable_kv_bytes_per_accelerator=round(sizing.usable_bytes, 2),
                weights_fit=sizing.weights_fit,
                kv_bytes_per_token=sizing.kv_bytes_per_token,
                kv_heads_per_shard=sizing.kv_heads_per_shard,
                kv_heads_divide_evenly=sizing.kv_heads_divisible,
                sequence_tokens=sizing.sequence_tokens,
                paged_block_tokens=deployment.paged_block_tokens,
                padded_sequence_tokens=sizing.padded_tokens,
                fragmentation_waste_pct=round(sizing.fragmentation_pct, 6),
                kv_tokens_affordable=round(sizing.kv_tokens_affordable, 2),
                sequences_by_memory=sizing.sequences_by_memory,
                configured_max_sequences=deployment.max_num_seqs,
                effective_batch=sizing.batch,
                max_context_that_fits_one_sequence=self.max_context_one_sequence(
                    deployment, sizing)),
            step=StepView(
                memory_seconds=sizing.memory_seconds, compute_seconds=sizing.compute_seconds,
                bound_by="MEMORY" if sizing.memory_seconds >= sizing.compute_seconds
                else "COMPUTE",
                all_reduce_seconds=sizing.comms_seconds,
                all_reduce_share_pct=round(sizing.comms_seconds / denominator * 100.0, 6)
                if denominator > 0 else 0.0,
                pipeline_microbatches=sizing.microbatches,
                pipeline_bubble_fraction=round(sizing.bubble_fraction, 6),
                step_seconds=sizing.step_total_seconds, tpot_ms=sizing.tpot_ms,
                tpot_target_ms=slo.tpot_p95_ms,
                meets_tpot=sizing.batch > 0 and sizing.tpot_ms <= slo.tpot_p95_ms),
            prefill=PrefillView(
                prompt_tokens=sizing.prompt_tokens, chunk_tokens=sizing.chunk_tokens,
                chunks=sizing.chunks, chunk_seconds=sizing.chunk_seconds,
                prefill_seconds=sizing.prefill_seconds,
                queue_seconds=None if math.isinf(sizing.queue_seconds)
                else sizing.queue_seconds,
                ttft_ms=finite_ttft, ttft_target_ms=slo.ttft_p95_ms,
                meets_ttft=sizing.batch > 0 and sizing.ttft_ms <= slo.ttft_p95_ms),
            roofline=RooflineView(
                machine_balance_flops_per_byte=accelerator.machine_balance_flops_per_byte,
                crossover_batch=round(sizing.crossover_batch, 4),
                effective_batch=sizing.batch,
                below_crossover=sizing.batch < sizing.crossover_batch,
                headroom_batches=round(sizing.crossover_batch - sizing.batch, 4),
                arithmetic_intensity_flops_per_byte=round(
                    sizing.achieved_flops / (sizing.weight_bytes_per_accelerator
                                             / max(sizing.step_total_seconds, 1e-12)), 6)
                if sizing.weight_bytes_per_accelerator > 0 else 0.0,
                peak_tflop_s=round(sizing.peak_flops / 1e12, 4),
                achieved_tflop_s=round(sizing.achieved_flops / 1e12, 6),
                model_flops_utilisation=round(sizing.mfu, 8),
                mfu_floor=platform.mfu_floor),
            throughput=ThroughputView(
                output_tokens_per_second_per_replica=round(sizing.output_tokens_per_second, 4),
                input_tokens_per_second_per_replica=round(sizing.input_tokens_per_second, 4),
                replicas=deployment.replicas,
                capacity_output_tokens_per_second=round(
                    sizing.output_tokens_per_second * deployment.replicas, 4),
                capacity_input_tokens_per_second=round(
                    sizing.input_tokens_per_second * deployment.replicas, 4),
                offered_output_tokens_per_second=round(
                    sizing.peak_hour.requests_per_second * sizing.peak_hour.mean_output_tokens,
                    4),
                offered_input_tokens_per_second=round(
                    sizing.peak_hour.requests_per_second * sizing.peak_hour.mean_input_tokens,
                    4),
                utilisation=sizing.utilisation
                if not math.isinf(sizing.utilisation) else 999999.0,
                utilisation_output=sizing.utilisation_output
                if not math.isinf(sizing.utilisation_output) else 999999.0,
                utilisation_input=sizing.utilisation_input
                if not math.isinf(sizing.utilisation_input) else 999999.0,
                peak_hour_utc=sizing.peak_hour.hour_utc),
            speculative=SpeculativeView(
                enabled=deployment.speculative_decoding.enabled,
                draft_model_id=deployment.speculative_decoding.draft_model_id,
                gamma=deployment.speculative_decoding.gamma,
                acceptance_rate=deployment.speculative_decoding.acceptance_rate,
                expected_tokens_per_verification=expected,
                draft_cost_factor=cost_factor, speedup=speedup,
                profitable=profitable, reason=reason),
            cost=CostView(
                accelerators_total=sizing.shards * deployment.replicas,
                price_per_accelerator_hour_usd=str(money(accelerator.price_per_hour_usd)),
                cost_per_hour_usd=str(money(per_hour)), cost_per_day_usd=str(money(per_day)),
                tokens_per_day=round(tokens, 2),
                cost_per_mtok_usd=str(unit_price(per_mtok)),
                cost_target_per_mtok_usd=str(unit_price(
                    Decimal(str(deployment.cost_target_per_mtok_usd)))),
                within_target=unit_price(per_mtok)
                <= unit_price(Decimal(str(deployment.cost_target_per_mtok_usd))),
                power_kw=round(sizing.shards * deployment.replicas
                               * accelerator.board_power_w / 1000.0, 3)),
            severity=severity, flags=flags,
            flag_notes=[f"{f}: {FLAGS[f]}" for f in flags],
            plan_id=plan_id, recommended_change=change)

    def row_scope(self, req: "PlanRequest") -> list[DeploymentRow]:
        """The deployments a plan request selects."""
        rows = [self.row(d) for d in self.deployments.values()]
        if req.deployment_id:
            wanted = set(req.deployment_id)
            rows = [r for r in rows if r.deployment_id in wanted]
        if req.tenant:
            tenants = set(req.tenant)
            rows = [r for r in rows if r.tenant in tenants]
        if req.region:
            regions = set(req.region)
            rows = [r for r in rows if r.region in regions]
        if req.slo_class:
            classes = set(req.slo_class)
            rows = [r for r in rows if r.slo_class in classes]
        if req.flag:
            flags = set(req.flag)
            rows = [r for r in rows if flags & set(r.flags)]
        return rows

    # ------------------------------------------------------------------ #
    def candidate_configurations(self, deployment: Deployment, *, allow_requantisation: bool,
                                 allow_reshard: bool) -> list[dict[str, Any]]:
        """The configurations the planner is allowed to consider for one deployment."""
        accelerator = self.accelerators[deployment.accelerator_id]
        slo = self.slo_classes[deployment.slo_class]
        # When requantising is allowed, only formats the class tolerates and the silicon
        # can actually run are offered -- a plan that keeps a quality violation or an
        # unrunnable format is not a plan. When it is not allowed, the deployment keeps
        # what it has and stays flagged for it.
        if allow_requantisation:
            formats = sorted(q.quantization_id for q in self.quantizations.values()
                             if q.quality_delta <= slo.max_quality_delta
                             and accelerator.dense_tflop_s.get(q.throughput_field, 0.0) > 0)
        else:
            formats = []
        if not formats:
            formats = [deployment.weight_quantization]
        if allow_reshard:
            widths = [w for w in (1, 2, 4, 8)
                      if w <= accelerator.accelerators_per_node]
        else:
            widths = []
        if not widths:
            widths = [deployment.tensor_parallel]
        out = []
        for weight_format in formats:
            for width in widths:
                out.append({"weight_quantization": weight_format, "tensor_parallel": width})
        return out

    def meets_slo(self, deployment: Deployment, sizing: Sizing) -> bool:
        slo = self.slo_classes[deployment.slo_class]
        return (sizing.batch > 0 and sizing.tpot_ms <= slo.tpot_p95_ms
                and sizing.ttft_ms <= slo.ttft_p95_ms
                and sizing.utilisation <= self.platform.target_peak_utilisation)

    def smallest_replicas(self, deployment: Deployment, config: dict[str, Any]) -> int | None:
        """The fewest replicas that meet the class, found by doubling and then bisecting."""
        slo = self.slo_classes[deployment.slo_class]
        floor = slo.minimum_replicas
        probe = self.size(deployment, replicas=floor, **config)
        if probe.batch <= 0 or probe.tpot_ms > slo.tpot_p95_ms:
            # Replicas do not change the step; if the step is already too slow, or the
            # configuration does not serve at all, no number of them will help.
            return None
        low, high = floor, floor
        while high <= settings.max_replicas_searched:
            if self.meets_slo(deployment, self.size(deployment, replicas=high, **config)):
                break
            high *= 2
        else:
            return None
        while low < high:
            middle = (low + high) // 2
            if self.meets_slo(deployment, self.size(deployment, replicas=middle, **config)):
                high = middle
            else:
                low = middle + 1
        return low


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
        logger.warning("Default development API key is active -- set INFER_API_KEYS.")
    logger.info("Loaded %d deployments over %d models", len(state.engine.deployments),
                len(state.engine.models))
    yield


app = FastAPI(
    title="LLM Inference Serving Capacity & GPU Fleet Economics",
    version=settings.app_version,
    description="Key-value cache sizing, roofline analysis, continuous batching and "
                "chunked prefill, speculative-decoding economics and fleet rightsizing "
                "over a model-serving estate.",
    lifespan=lifespan)
install_infra(app)


@app.get("/health", tags=["ops"])
def health() -> dict[str, Any]:
    engine = state.engine
    return {"status": "ok", "version": settings.app_version,
            "deployments": len(engine.deployments), "models": len(engine.models),
            "accelerators": len(engine.accelerators),
            "quantizations": len(engine.quantizations),
            "slo_classes": len(engine.slo_classes),
            "as_of_utc": engine.as_of.isoformat(),
            "plans_recorded": len(engine.plans),
            "uptime_seconds": int((utcnow() - state.started_at).total_seconds())}


# --------------------------------------------------------------------------- #
# GET /api/v1/deployments/capacity                                             #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/deployments/capacity", response_model=CapacityPage, tags=["capacity"])
def deployments_capacity(
    _: Annotated[str, Depends(require_api_key)],
    tenant: Annotated[list[str] | None, Query(max_length=24)] = None,
    region: Annotated[list[str] | None, Query(max_length=16)] = None,
    model_id: Annotated[list[str] | None, Query(max_length=32)] = None,
    model_family: Annotated[list[str] | None, Query(max_length=16)] = None,
    accelerator_id: Annotated[list[str] | None, Query(max_length=16)] = None,
    slo_class: Annotated[list[str] | None, Query(max_length=8)] = None,
    weight_quantization: Annotated[list[str] | None, Query(max_length=8)] = None,
    flag: Annotated[list[str] | None, Query(max_length=24)] = None,
    severity: Annotated[list[Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]] | None,
                        Query()] = None,
    bound_by: Annotated[Literal["MEMORY", "COMPUTE"] | None, Query()] = None,
    meets_slo: Annotated[bool | None, Query()] = None,
    below_crossover: Annotated[bool | None, Query()] = None,
    min_utilisation: Annotated[float | None, Query(ge=0)] = None,
    max_utilisation: Annotated[float | None, Query(ge=0)] = None,
    min_cost_per_mtok: Annotated[float | None, Query(ge=0)] = None,
    sort_by: Annotated[Literal["cost_per_mtok", "utilisation", "tpot", "ttft",
                               "accelerators", "crossover_headroom", "deployment_id"],
                       Query()] = "cost_per_mtok",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CapacityPage:
    engine = state.engine
    if model_id:
        unknown = sorted(set(model_id) - set(engine.models))
        if unknown:
            raise api_error(404, "MODEL_NOT_FOUND", "Unknown model.", {"unknown": unknown})
    if accelerator_id:
        unknown_acc = sorted(set(accelerator_id) - set(engine.accelerators))
        if unknown_acc:
            raise api_error(404, "ACCELERATOR_NOT_FOUND", "Unknown accelerator.",
                            {"unknown": unknown_acc, "known": sorted(engine.accelerators)})
    if slo_class:
        unknown_slo = sorted(set(slo_class) - set(engine.slo_classes))
        if unknown_slo:
            raise api_error(404, "SLO_CLASS_NOT_FOUND", "Unknown service class.",
                            {"unknown": unknown_slo, "known": sorted(engine.slo_classes)})
    if flag:
        unknown_flag = sorted(set(flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})
    known_tenants = {d.tenant for d in engine.deployments.values()}
    if tenant:
        unknown_tenant = sorted(set(tenant) - known_tenants)
        if unknown_tenant:
            raise api_error(404, "TENANT_NOT_FOUND", "Unknown tenant.",
                            {"unknown": unknown_tenant, "known": sorted(known_tenants)})

    rows = [engine.row(d) for d in engine.deployments.values()]
    all_rows = list(rows)
    if tenant:
        rows = [r for r in rows if r.tenant in set(tenant)]
    if region:
        rows = [r for r in rows if r.region in set(region)]
    if model_id:
        rows = [r for r in rows if r.model_id in set(model_id)]
    if model_family:
        rows = [r for r in rows if r.model_family in set(model_family)]
    if accelerator_id:
        rows = [r for r in rows if r.accelerator_id in set(accelerator_id)]
    if slo_class:
        rows = [r for r in rows if r.slo_class in set(slo_class)]
    if weight_quantization:
        rows = [r for r in rows if r.weight_quantization in set(weight_quantization)]
    if flag:
        wanted = set(flag)
        rows = [r for r in rows if wanted & set(r.flags)]
    if severity:
        rows = [r for r in rows if r.severity in set(severity)]
    if bound_by is not None:
        rows = [r for r in rows if r.step.bound_by == bound_by]
    if meets_slo is not None:
        rows = [r for r in rows if (r.step.meets_tpot and r.prefill.meets_ttft) is meets_slo]
    if below_crossover is not None:
        rows = [r for r in rows if r.roofline.below_crossover is below_crossover]
    if min_utilisation is not None:
        rows = [r for r in rows if r.throughput.utilisation >= min_utilisation]
    if max_utilisation is not None:
        rows = [r for r in rows if r.throughput.utilisation <= max_utilisation]
    if min_cost_per_mtok is not None:
        rows = [r for r in rows if float(r.cost.cost_per_mtok_usd) >= min_cost_per_mtok]

    keys = {
        "cost_per_mtok": lambda r: (float(r.cost.cost_per_mtok_usd),),
        "utilisation": lambda r: (r.throughput.utilisation,),
        "tpot": lambda r: (r.step.tpot_ms,),
        "ttft": lambda r: (r.prefill.ttft_ms if r.prefill.ttft_ms is not None else 1e12,),
        "accelerators": lambda r: (float(r.cost.accelerators_total),),
        "crossover_headroom": lambda r: (r.roofline.headroom_batches,),
        "deployment_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: r.deployment_id)
    if sort_by != "deployment_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    return CapacityPage(as_of_utc=engine.as_of, standard=engine.platform.standard,
                        data=window, pagination=meta,
                        summary=capacity_summary(engine, rows, all_rows))


def capacity_summary(engine: Engine, rows: list[DeploymentRow],
                     all_rows: list[DeploymentRow]) -> dict[str, Any]:
    flag_counts: dict[str, int] = defaultdict(int)
    severity_counts: dict[str, int] = defaultdict(int)
    by_accelerator: dict[str, int] = defaultdict(int)
    by_class: dict[str, int] = defaultdict(int)
    by_bound: dict[str, int] = defaultdict(int)
    accelerators = 0
    power = 0.0
    cost = Decimal("0")
    tokens = 0.0
    meeting = 0
    utilisations: list[float] = []
    costs: list[float] = []
    for row in rows:
        for code in row.flags:
            flag_counts[code] += 1
        if row.severity is not None:
            severity_counts[row.severity] += 1
        by_accelerator[row.accelerator_id] += row.cost.accelerators_total
        by_class[row.slo_class] += 1
        by_bound[row.step.bound_by] += 1
        accelerators += row.cost.accelerators_total
        power += row.cost.power_kw
        cost += Decimal(row.cost.cost_per_day_usd)
        tokens += row.cost.tokens_per_day
        if row.step.meets_tpot and row.prefill.meets_ttft:
            meeting += 1
        if row.throughput.utilisation < 999999.0:
            utilisations.append(row.throughput.utilisation)
        costs.append(float(row.cost.cost_per_mtok_usd))
    utilisations.sort()
    costs.sort()
    return {
        "deployments": len(rows),
        "deployments_before_filters": len(all_rows),
        "flags": dict(sorted(flag_counts.items())),
        "severities": dict(sorted(severity_counts.items())),
        "accelerators_total": accelerators,
        "power_kw": round(power, 3),
        "cost_per_day_usd": str(money(cost)),
        "cost_per_year_usd": str(money(cost * 365)),
        "tokens_per_day": round(tokens, 2),
        "blended_cost_per_mtok_usd": str(unit_price(cost / Decimal(str(tokens / 1e6))))
        if tokens > 0 else None,
        "meeting_slo": meeting,
        "missing_slo": len(rows) - meeting,
        "accelerators_by_type": dict(sorted(by_accelerator.items())),
        "deployments_by_class": dict(sorted(by_class.items())),
        "step_bound_by": dict(sorted(by_bound.items())),
        "utilisation": {
            "median": round(utilisations[len(utilisations) // 2], 4) if utilisations else None,
            "p10": round(utilisations[int(0.10 * (len(utilisations) - 1))], 4)
            if utilisations else None,
            "p90": round(utilisations[int(0.90 * (len(utilisations) - 1))], 4)
            if utilisations else None},
        "cost_per_mtok_usd": {
            "median": round(costs[len(costs) // 2], 4) if costs else None,
            "worst": round(costs[-1], 4) if costs else None},
        "platform": {
            "mfu_decode": engine.platform.mfu_decode,
            "mfu_prefill": engine.platform.mfu_prefill,
            "mfu_floor": engine.platform.mfu_floor,
            "target_peak_utilisation": engine.platform.target_peak_utilisation,
            "underutilised_floor": engine.platform.underutilised_floor,
            "paged_attention_block_tokens": engine.platform.paged_attention_block_tokens,
            "speculative_decoding_min_speedup":
                engine.platform.speculative_decoding_min_speedup},
        "flag_catalogue": dict(sorted(FLAGS.items())),
        "flag_severity": dict(sorted(SEVERITY_OF_FLAG.items())),
    }


# --------------------------------------------------------------------------- #
# POST /api/v1/fleet/plan                                                      #
# --------------------------------------------------------------------------- #
@app.post("/api/v1/fleet/plan", response_model=PlanResponse, tags=["planning"])
def fleet_plan(req: PlanRequest,
               actor: Annotated[str, Depends(require_api_key)]) -> PlanResponse:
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

    if req.deployment_id:
        unknown = sorted(set(req.deployment_id) - set(engine.deployments))
        if unknown:
            raise api_error(404, "DEPLOYMENT_NOT_FOUND", "Unknown deployment.",
                            {"unknown": unknown})
    if req.slo_class:
        unknown_slo = sorted(set(req.slo_class) - set(engine.slo_classes))
        if unknown_slo:
            raise api_error(404, "SLO_CLASS_NOT_FOUND", "Unknown service class.",
                            {"unknown": unknown_slo, "known": sorted(engine.slo_classes)})
    if req.flag:
        unknown_flag = sorted(set(req.flag) - set(FLAGS))
        if unknown_flag:
            raise api_error(404, "FLAG_NOT_FOUND", "Unknown flag.",
                            {"unknown": unknown_flag, "known": sorted(FLAGS)})

    with engine.lock:
        if req.mode == "COMMIT" and req.plan_id in engine.plans:
            previous = engine.plans[req.plan_id]
            raise api_error(409, "PLAN_ALREADY_COMMITTED",
                            "This plan has already been committed.",
                            {"plan_id": req.plan_id, "planned_at": previous["planned_at"]})

        scoped = [engine.deployments[r.deployment_id]
                  for r in engine.row_scope(req)]
        if not scoped:
            raise api_error(422, "NO_DEPLOYMENTS_IN_SCOPE",
                            "No deployment matches this scope; there is nothing to plan.",
                            {"tenant": req.tenant, "region": req.region,
                             "slo_class": req.slo_class, "flag": req.flag})
        if len(scoped) > settings.max_plan_deployments:
            raise api_error(413, "TOO_MANY_DEPLOYMENTS",
                            f"At most {settings.max_plan_deployments} deployments in one "
                            "plan; narrow the scope.", {"in_scope": len(scoped)})

        recommendations: list[Recommendation] = []
        unfixable: list[dict[str, Any]] = []
        warnings: list[str] = []
        accelerators_before = accelerators_after = 0
        cost_before = cost_after = Decimal("0")
        met_before = met_after = 0

        for deployment in scoped:
            row = engine.row(deployment)
            current = engine.size(deployment)
            _h, day_before, _t, _m = engine.cost_of(deployment, current)
            accelerators_before += current.shards * deployment.replicas
            cost_before += day_before
            before_ok = engine.meets_slo(deployment, current)
            met_before += 1 if before_ok else 0

            best: tuple[Decimal, int, dict[str, Any], Sizing] | None = None
            for config in engine.candidate_configurations(
                    deployment, allow_requantisation=req.allow_requantisation,
                    allow_reshard=req.allow_reshard):
                replicas = engine.smallest_replicas(deployment, config)
                if replicas is None:
                    continue
                sizing = engine.size(deployment, replicas=replicas, **config)
                price = engine.accelerators[deployment.accelerator_id].price_per_hour_usd
                day = price * sizing.shards * replicas * 24
                candidate = (day, sizing.shards * replicas, {**config, "replicas": replicas},
                             sizing)
                if best is None or (candidate[0], candidate[1]) < (best[0], best[1]):
                    best = candidate
            if best is None:
                unfixable.append({
                    "deployment_id": deployment.deployment_id,
                    "model_id": deployment.model_id,
                    "flags": row.flags,
                    "reason": "No configuration inside the allowed changes meets the class. "
                              "The step itself is too slow, so replicas cannot help: this "
                              "needs a different accelerator, a smaller model or a looser "
                              "class."})
                accelerators_after += current.shards * deployment.replicas
                cost_after += day_before
                continue

            day_after, accelerator_count, config, sizing = best
            accelerators_after += accelerator_count
            cost_after += day_after
            after_ok = engine.meets_slo(deployment, sizing)
            met_after += 1 if after_ok else 0
            after_row_flags = engine.flags_for(
                deployment, sizing, True,
                day_after / Decimal(str(max(engine.daily_tokens(deployment), 1.0) / 1e6)))
            changed = (config["weight_quantization"] != deployment.weight_quantization
                       or config["tensor_parallel"] != deployment.tensor_parallel
                       or config["replicas"] != deployment.replicas)
            if not changed:
                continue
            parts = []
            if config["weight_quantization"] != deployment.weight_quantization:
                parts.append(f"requantise to {config['weight_quantization']}")
            if config["tensor_parallel"] != deployment.tensor_parallel:
                parts.append(f"reshard to tensor parallel {config['tensor_parallel']}")
            if config["replicas"] != deployment.replicas:
                direction = ("scale out to" if config["replicas"] > deployment.replicas
                             else "scale in to")
                parts.append(f"{direction} {config['replicas']} replicas")
            action = ("SCALE_IN" if accelerator_count
                      < current.shards * deployment.replicas else
                      "SCALE_OUT" if accelerator_count
                      > current.shards * deployment.replicas else "RECONFIGURE")
            recommendations.append(Recommendation(
                deployment_id=deployment.deployment_id, model_id=deployment.model_id,
                action=action,
                from_config={"weight_quantization": deployment.weight_quantization,
                             "tensor_parallel": deployment.tensor_parallel,
                             "replicas": deployment.replicas},
                to_config=config,
                accelerators_before=current.shards * deployment.replicas,
                accelerators_after=accelerator_count,
                accelerator_delta=accelerator_count - current.shards * deployment.replicas,
                cost_per_day_before_usd=str(money(day_before)),
                cost_per_day_after_usd=str(money(day_after)),
                cost_delta_usd=str(money(day_after - day_before)),
                meets_slo_before=before_ok, meets_slo_after=after_ok,
                resolved_flags=sorted(set(row.flags) - set(after_row_flags)),
                remaining_flags=sorted(set(after_row_flags)),
                rationale=(", ".join(parts).capitalize()
                           + f". At the busiest hour this serves "
                             f"{sizing.output_tokens_per_second * config['replicas']:.0f} "
                             f"output tokens a second against "
                             f"{sizing.peak_hour.requests_per_second * sizing.peak_hour.mean_output_tokens:.0f} "
                             f"offered, a utilisation of {sizing.utilisation:.2f}.")))

        if req.objective == "MINIMISE_COST":
            recommendations.sort(key=lambda r: (Decimal(r.cost_delta_usd), r.deployment_id))
        else:
            recommendations.sort(key=lambda r: (not r.meets_slo_after, r.meets_slo_before,
                                                r.deployment_id))
        budget = {"max_accelerators": req.max_accelerators,
                  "accelerators_after": accelerators_after,
                  "within_budget": (req.max_accelerators is None
                                    or accelerators_after <= req.max_accelerators)}
        if not budget["within_budget"]:
            warnings.append(
                f"The plan needs {accelerators_after} accelerators against a ceiling of "
                f"{req.max_accelerators}; the recommendations that scale out cannot all be "
                "taken.")
        if unfixable:
            warnings.append(f"{len(unfixable)} deployments cannot meet their class by "
                            "requantising, resharding or scaling alone.")
        if cost_after > cost_before:
            warnings.append(f"Meeting the classes costs "
                            f"{money(cost_after - cost_before)} more a day than running "
                            "them as they are.")

        response = PlanResponse(
            request_id=req.request_id, idempotent_replay=False, mode=req.mode,
            committed=req.mode == "COMMIT", plan_id=req.plan_id, plan_name=req.plan_name,
            requested_by=req.requested_by, planned_at=utcnow(), objective=req.objective,
            scope={"tenant": req.tenant, "region": req.region, "slo_class": req.slo_class,
                   "deployment_id": req.deployment_id, "flag": req.flag,
                   "allow_requantisation": req.allow_requantisation,
                   "allow_reshard": req.allow_reshard},
            deployments_in_scope=len(scoped), deployments_changed=len(recommendations),
            deployments_unfixable=len(unfixable),
            accelerators_before=accelerators_before, accelerators_after=accelerators_after,
            accelerator_delta=accelerators_after - accelerators_before,
            cost_per_day_before_usd=str(money(cost_before)),
            cost_per_day_after_usd=str(money(cost_after)),
            cost_delta_usd=str(money(cost_after - cost_before)),
            slo_met_before=met_before, slo_met_after=met_after,
            recommendations=recommendations, unfixable=unfixable, budget=budget,
            warnings=warnings)
        if req.mode == "COMMIT":
            engine.plans[req.plan_id] = {
                "plan_id": req.plan_id, "plan_name": req.plan_name,
                "planned_at": response.planned_at.isoformat(),
                "changes": {r.deployment_id: r.rationale for r in recommendations},
                "requested_by": req.requested_by, "request_id": key, "actor": actor}
            engine._rows.clear()

    state.idempotency.put(key, response)
    state.payloads[key] = fingerprint
    logger.info("fleet plan %s id=%s mode=%s scope=%d changed=%d actor=%s", key, req.plan_id,
                req.mode, len(scoped), len(recommendations), actor)
    return response


# --------------------------------------------------------------------------- #
# GET /api/v1/models/roofline                                                  #
# --------------------------------------------------------------------------- #
@app.get("/api/v1/models/roofline", response_model=RooflinePage, tags=["roofline"])
def models_roofline(
    _: Annotated[str, Depends(require_api_key)],
    model_id: Annotated[list[str] | None, Query(max_length=32)] = None,
    accelerator_id: Annotated[list[str] | None, Query(max_length=16)] = None,
    weight_quantization: Annotated[str, Query(max_length=8)] = "BF16",
    kv_cache_quantization: Annotated[str, Query(max_length=8)] = "BF16",
    tensor_parallel: Annotated[int, Query(ge=1, le=64)] = 1,
    context_tokens: Annotated[int, Query(ge=1, le=1_048_576)] = 4096,
    fits_only: Annotated[bool | None, Query()] = None,
    sort_by: Annotated[Literal["crossover", "parameters", "context", "model_id"],
                       Query()] = "parameters",
    sort_dir: Annotated[Literal["asc", "desc"], Query()] = "desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=200)] = 50,
) -> RooflinePage:
    engine = state.engine
    platform = engine.platform
    if weight_quantization not in engine.quantizations:
        raise api_error(404, "QUANTIZATION_NOT_FOUND", "Unknown numeric format.",
                        {"quantization": weight_quantization,
                         "known": sorted(engine.quantizations)})
    if kv_cache_quantization not in engine.quantizations:
        raise api_error(404, "QUANTIZATION_NOT_FOUND", "Unknown numeric format.",
                        {"quantization": kv_cache_quantization,
                         "known": sorted(engine.quantizations)})
    if model_id:
        unknown = sorted(set(model_id) - set(engine.models))
        if unknown:
            raise api_error(404, "MODEL_NOT_FOUND", "Unknown model.", {"unknown": unknown})
    if accelerator_id:
        unknown_acc = sorted(set(accelerator_id) - set(engine.accelerators))
        if unknown_acc:
            raise api_error(404, "ACCELERATOR_NOT_FOUND", "Unknown accelerator.",
                            {"unknown": unknown_acc})

    weight_q = engine.quantizations[weight_quantization]
    kv_q = engine.quantizations[kv_cache_quantization]
    batches = settings.roofline_batch_sizes
    models = [m for m in engine.models.values()
              if not model_id or m.model_id in set(model_id)]
    accelerators = [a for a in engine.accelerators.values()
                    if not accelerator_id or a.accelerator_id in set(accelerator_id)]

    rows: list[RooflineRow] = []
    for model in models:
        for accelerator in accelerators:
            shards = tensor_parallel
            weight_bytes = model.total_parameters * weight_q.bytes_per_value / shards
            hbm_bytes = accelerator.hbm_gib * GIB
            usable = (hbm_bytes * (1.0 - platform.framework_overhead_fraction)
                      - weight_bytes - platform.activation_workspace_gib * GIB)
            fits = usable > 0
            effective_kv_heads = max(1, math.ceil(model.kv_heads / shards))
            kv_bytes_per_token = (2 * model.layers * effective_kv_heads * model.head_dim
                                  * kv_q.bytes_per_value)
            max_context = (min(int(usable // kv_bytes_per_token), model.max_context_tokens)
                           if fits and kv_bytes_per_token > 0 else 0)
            peak_flops = accelerator.dense_tflop_s.get(weight_q.throughput_field, 0.0) * 1e12
            if peak_flops <= 0:
                peak_flops = accelerator.dense_tflop_s["fp16"] * 1e12
            bandwidth = accelerator.hbm_bandwidth_gb_s * 1e9
            crossover = (weight_bytes * peak_flops * platform.mfu_decode * shards
                         / (2 * model.active_parameters * bandwidth))
            memory_at: dict[str, float] = {}
            compute_at: dict[str, float] = {}
            tokens_at: dict[str, float] = {}
            bound_at: dict[str, str] = {}
            for batch in batches:
                kv_bytes = batch * context_tokens * kv_bytes_per_token
                memory_seconds = (weight_bytes + kv_bytes) / bandwidth
                compute_seconds = (2 * model.active_parameters * batch / shards
                                   / (peak_flops * platform.mfu_decode))
                step = max(memory_seconds, compute_seconds)
                memory_at[str(batch)] = memory_seconds
                compute_at[str(batch)] = compute_seconds
                tokens_at[str(batch)] = batch / step if step > 0 else 0.0
                bound_at[str(batch)] = ("MEMORY" if memory_seconds >= compute_seconds
                                        else "COMPUTE")
            if fits_only is not None and fits is not fits_only:
                continue
            rows.append(RooflineRow(
                model_id=model.model_id, accelerator_id=accelerator.accelerator_id,
                weight_quantization=weight_quantization, tensor_parallel=tensor_parallel,
                accelerators_per_replica=shards,
                weight_bytes_per_accelerator=int(weight_bytes), weights_fit=fits,
                kv_bytes_per_token=kv_bytes_per_token,
                max_context_tokens_one_sequence=max_context,
                machine_balance_flops_per_byte=accelerator.machine_balance_flops_per_byte,
                crossover_batch=round(crossover, 4),
                memory_seconds_at_batch=memory_at, compute_seconds_at_batch=compute_at,
                tokens_per_second_at_batch=tokens_at, bound_at_batch=bound_at,
                note=(f"{model.attention_scheme} with {model.kv_heads} key-value heads: "
                      f"{kv_bytes_per_token / 1024:.1f} KiB of cache per token at "
                      f"{kv_cache_quantization}." if fits else
                      f"The weights need "
                      f"{model.total_parameters * weight_q.bytes_per_value / shards / GIB:.1f} "
                      f"GiB per accelerator and only "
                      f"{hbm_bytes * (1.0 - platform.framework_overhead_fraction) / GIB:.1f} "
                      f"GiB is addressable.")))

    keys = {
        "crossover": lambda r: (r.crossover_batch,),
        "parameters": lambda r: (float(engine.models[r.model_id].total_parameters),),
        "context": lambda r: (float(r.max_context_tokens_one_sequence),),
        "model_id": lambda r: (0.0,),
    }
    rows.sort(key=lambda r: (r.model_id, r.accelerator_id))
    if sort_by != "model_id":
        rows.sort(key=keys[sort_by], reverse=(sort_dir == "desc"))
    elif sort_dir == "desc":
        rows.reverse()
    window, meta = paginate(rows, page, page_size)
    fitting = sum(1 for r in rows if r.weights_fit)
    return RooflinePage(
        as_of_utc=engine.as_of, standard=engine.platform.standard, batch_sizes=batches,
        data=window, pagination=meta,
        summary={
            "pairs": len(rows), "weights_fit": fitting, "weights_do_not_fit": len(rows) - fitting,
            "weight_quantization": weight_quantization,
            "kv_cache_quantization": kv_cache_quantization,
            "tensor_parallel": tensor_parallel, "context_tokens": context_tokens,
            "crossover_batch": {
                "min": round(min((r.crossover_batch for r in rows), default=0.0), 4),
                "max": round(max((r.crossover_batch for r in rows), default=0.0), 4)},
            "explanation":
                "A decode step reads every weight once whatever the batch is, so below the "
                "crossover the accelerator is waiting on memory and throughput rises with "
                "the batch for free. Above it the arithmetic is the constraint and more "
                "batching buys latency, not throughput.",
            "mfu_decode": platform.mfu_decode})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000)
