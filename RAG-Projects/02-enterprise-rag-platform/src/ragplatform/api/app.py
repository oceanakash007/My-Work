"""The platform HTTP API.

Route design note: every data route derives its tenant from the **token**, never
from a path or query parameter. `/v1/tenants/{tenant_id}/documents` exists
because it is the natural REST shape and because platform administrators need
it, but the handler compares the path segment against the token's tenant and
refuses a mismatch. A tenant id that a caller can choose is not a tenant
boundary.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from pathlib import Path as FilePath

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from ragplatform.api.auth import AuthError, scope_from_token
from ragplatform.logging_setup import configure_logging, get_logger, set_request_id
from ragplatform.models import (
    AccessScope,
    AuditAction,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    Role,
)
from ragplatform.rate_limit import SlidingWindowRateLimiter
from ragplatform.service import PlatformService, QueryBlockedError
from ragplatform.settings import Settings, get_settings
from ragplatform.telemetry import ACCESS_DENIED, QUERIES, configure_tracing, metrics_payload
from ragplatform.tenancy.registry import UnknownTenantError

log = get_logger(__name__)

_state: dict[str, object] = {}
_bearer = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.observability.log_level, settings.observability.log_json)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.otel_exporter,
        settings.observability.otel_endpoint,
    )
    service = PlatformService(settings)
    _state.update(
        {
            "service": service,
            "settings": settings,
            "limiter": SlidingWindowRateLimiter(settings.auth.rate_limit_per_minute),
        }
    )
    try:
        yield
    finally:
        service.close()
        _state.clear()


app = FastAPI(
    title="Enterprise RAG Platform",
    version="1.0.0",
    description=(
        "A governed, multi-tenant RAG platform. ACL-enforcing retrieval, per-tenant "
        "PII policy, tamper-evident audit, cost-aware model routing and a "
        "role-scoped semantic cache."
    ),
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
# Dependencies
# --------------------------------------------------------------------------- #


def get_service() -> PlatformService:
    service = _state.get("service")
    if service is None:  # pragma: no cover - only outside lifespan
        raise HTTPException(status_code=503, detail="service not ready")
    return service  # type: ignore[return-value]


def get_app_settings() -> Settings:
    return _state.get("settings") or get_settings()  # type: ignore[return-value]


def get_limiter() -> SlidingWindowRateLimiter:
    limiter = _state.get("limiter")
    if limiter is None:  # pragma: no cover
        raise HTTPException(status_code=503, detail="service not ready")
    return limiter  # type: ignore[return-value]


async def current_scope(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_app_settings),
    service: PlatformService = Depends(get_service),
    limiter: SlidingWindowRateLimiter = Depends(get_limiter),
) -> AccessScope:
    """Authenticate, resolve the tenant, and rate limit. The trust boundary."""
    request_id = getattr(request.state, "request_id", "")

    if not settings.auth.require_auth:
        # Development convenience only, and it is loud about it.
        scope = AccessScope(
            tenant_id=request.headers.get("x-dev-tenant", "acme"),
            principal=request.headers.get("x-dev-principal", "dev@example.com"),
            roles=frozenset(
                Role(r) for r in request.headers.get("x-dev-roles", "reader").split(",") if r
            ),
            request_id=request_id,
        )
        log.warning("auth_disabled_dev_scope_used", **scope.redacted())
    else:
        if credentials is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="missing bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            scope = scope_from_token(credentials.credentials, settings, request_id=request_id)
        except AuthError as exc:
            log.warning("auth_failed", reason=exc.detail)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=exc.public_reason,
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    if not service.tenants.exists(scope.tenant_id):
        ACCESS_DENIED.labels(tenant=scope.tenant_id, reason="unknown_tenant").inc()
        # 403, not 404: a 404 here would let a caller enumerate which tenant ids
        # exist on the platform.
        raise HTTPException(status_code=403, detail="tenant not active")

    # Rate-limit per (tenant, principal). Keying on tenant alone lets one noisy
    # user exhaust their colleagues' budget; keying on IP breaks behind NAT.
    allowed, _remaining, retry_after = limiter.check(f"{scope.tenant_id}:{scope.principal}")
    if not allowed:
        QUERIES.labels(tenant=scope.tenant_id, outcome="rate_limited").inc()
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="rate limit exceeded",
            headers={"Retry-After": str(int(retry_after) + 1)},
        )
    return scope


def require_roles(*required: Role) -> Callable[[AccessScope], AccessScope]:
    def _dependency(scope: AccessScope = Depends(current_scope)) -> AccessScope:
        if not (scope.roles & set(required)):
            ACCESS_DENIED.labels(tenant=scope.tenant_id, reason="insufficient_role").inc()
            raise HTTPException(
                status_code=403,
                detail=f"requires one of: {', '.join(r.value for r in required)}",
            )
        return scope

    return _dependency


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    rid = set_request_id(request.headers.get("x-request-id"))
    request.state.request_id = rid
    response = await call_next(request)
    response.headers["x-request-id"] = rid
    return response


# --------------------------------------------------------------------------- #
# Operational routes (unauthenticated: a probe must not fail closed)
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(service: PlatformService = Depends(get_service)) -> HealthResponse:
    ok, detail = service.health()
    chain_valid, _problems = service.audit.verify_chain()
    return HealthResponse(
        status="ok" if ok else "degraded",
        version=service.settings.version,
        store_backend=service.store.name,
        tenants=len(service.tenants.list()),
        chunks=service.store.count(),
        llm_chain=service.chain.names,
        audit_chain_valid=chain_valid,
        detail=detail,
    )


@app.get("/metrics", tags=["ops"])
def metrics() -> Response:
    return Response(content=metrics_payload(), media_type="text/plain; version=0.0.4")


# --------------------------------------------------------------------------- #
# Data routes
# --------------------------------------------------------------------------- #


@app.post("/v1/ingest", response_model=IngestResponse, tags=["ingest"])
def ingest(
    body: IngestRequest,
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(require_roles(Role.TENANT_ADMIN, Role.ANALYST)),
) -> IngestResponse:
    try:
        return service.ingest(
            scope,
            body.path,
            acl=set(body.acl),
            classification=body.classification,
            force=body.force,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/query", tags=["query"])
def query(
    body: QueryRequest,
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(current_scope),
) -> JSONResponse:
    try:
        answer = service.query(
            scope,
            body.query,
            top_k=body.top_k,
            force_tier=body.force_tier,
            bypass_cache=body.bypass_cache,
        )
    except QueryBlockedError as exc:
        raise HTTPException(
            status_code=400, detail={"error": "query rejected", "reasons": exc.reasons}
        ) from exc
    return JSONResponse(content=json.loads(answer.model_dump_json()))


@app.get("/v1/tenants/{tenant_id}/documents", tags=["documents"])
def list_documents(
    tenant_id: str = Path(..., min_length=1, max_length=64),
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(current_scope),
) -> JSONResponse:
    """List documents the caller may read.

    The path parameter is checked against the token rather than trusted. It
    exists for REST shape and for platform tooling; it is not an input to the
    access decision.
    """
    if tenant_id != scope.tenant_id:
        ACCESS_DENIED.labels(tenant=scope.tenant_id, reason="tenant_path_mismatch").inc()
        service.audit.record(
            AuditAction.ACCESS_DENIED,
            scope.tenant_id,
            scope=scope,
            detail={"reason": "tenant_path_mismatch", "requested": tenant_id},
        )
        raise HTTPException(status_code=403, detail="tenant mismatch")

    documents = service.documents(scope)
    return JSONResponse(content=[json.loads(d.model_dump_json()) for d in documents])


@app.delete("/v1/tenants/{tenant_id}/documents/{doc_id:path}", tags=["documents"])
def delete_document(
    tenant_id: str,
    doc_id: str,
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(require_roles(Role.TENANT_ADMIN, Role.ANALYST)),
) -> JSONResponse:
    if tenant_id != scope.tenant_id:
        raise HTTPException(status_code=403, detail="tenant mismatch")
    removed = service.delete_document(scope, doc_id)
    if removed == 0:
        raise HTTPException(status_code=404, detail=f"no document {doc_id!r}")
    return JSONResponse(content={"doc_id": doc_id, "chunks_removed": removed})


# --------------------------------------------------------------------------- #
# Admin routes
# --------------------------------------------------------------------------- #


@app.get("/v1/admin/audit-log", tags=["admin"])
def audit_log(
    action: str | None = Query(None),
    principal_hash: str | None = Query(None),
    since_hours: int = Query(24, ge=1, le=24 * 365),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(require_roles(Role.TENANT_ADMIN, Role.PLATFORM_ADMIN)),
) -> JSONResponse:
    """Read the audit log.

    A tenant admin is confined to their own tenant's records -- the filter is
    applied from the token, so there is no parameter to omit. Reading the audit
    log is itself audited: an access review that cannot be reviewed is not one.
    """
    parsed_action = None
    if action:
        try:
            parsed_action = AuditAction(action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"unknown action {action!r}") from exc

    records = service.audit.query(
        tenant_id=scope.tenant_id,
        action=parsed_action,
        principal_hash=principal_hash,
        since=datetime.now(UTC) - timedelta(hours=since_hours),
        limit=limit,
        offset=offset,
    )
    service.audit.record(
        AuditAction.QUERY_RECEIVED,
        scope.tenant_id,
        scope=scope,
        detail={"admin_action": "audit_log_read", "returned": len(records)},
    )
    return JSONResponse(
        content={
            "records": [json.loads(r.model_dump_json()) for r in records],
            "checkpoint": service.audit.checkpoint(),
        }
    )


@app.get("/v1/admin/audit-log/verify", tags=["admin"])
def verify_audit(
    service: PlatformService = Depends(get_service),
    _scope: AccessScope = Depends(require_roles(Role.TENANT_ADMIN, Role.PLATFORM_ADMIN)),
) -> JSONResponse:
    valid, problems = service.audit.verify_chain()
    return JSONResponse(
        content={"valid": valid, "problems": problems, "checkpoint": service.audit.checkpoint()}
    )


@app.get("/v1/admin/access-review", tags=["admin"])
def access_review(
    principal_hash: str = Query(..., min_length=4),
    since_hours: int = Query(24 * 30, ge=1, le=24 * 365 * 7),
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(require_roles(Role.TENANT_ADMIN, Role.PLATFORM_ADMIN)),
) -> JSONResponse:
    """ "What did this person see?" — the review a regulator actually asks for."""
    now = datetime.now(UTC)
    return JSONResponse(
        content=service.audit.what_did_they_see(
            scope.tenant_id, principal_hash, now - timedelta(hours=since_hours), now
        )
    )


@app.get("/v1/admin/cache-stats", tags=["admin"])
def cache_stats(
    service: PlatformService = Depends(get_service),
    scope: AccessScope = Depends(require_roles(Role.TENANT_ADMIN, Role.PLATFORM_ADMIN)),
) -> JSONResponse:
    return JSONResponse(content=service.cache.stats(scope.tenant_id))


# --------------------------------------------------------------------------- #


@app.exception_handler(UnknownTenantError)
async def _unknown_tenant(_request: Request, exc: UnknownTenantError) -> JSONResponse:
    return JSONResponse(status_code=403, content={"detail": "tenant not active"})


@app.get("/v1/tenants", tags=["tenants"])
def list_tenants(service: PlatformService = Depends(get_service)) -> JSONResponse:
    tenants = service.tenants.list()
    return JSONResponse(
        content=[
            {
                "tenant_id": t.tenant_id,
                "name": t.name,
                "active": t.active,
                "chunks": service.store.count(t.tenant_id),
            }
            for t in tenants
        ]
    )


# --------------------------------------------------------------------------- #
# Static Web Interface Mount
# --------------------------------------------------------------------------- #
_STATIC_DIR = FilePath(__file__).resolve().parent / "static"

if _STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return FileResponse(FilePath(__file__).resolve())

