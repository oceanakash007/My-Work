"""The HTTP API. Serving, the registry, and the two operational endpoints.

Deliberately small. A feature store's API is on the critical path of every
prediction, so every endpoint here is one that a serving tier or an operator
actually calls, and the training path is *not* exposed: building a training set
takes minutes and holds a dataset in memory, and an HTTP endpoint that does that
is an HTTP endpoint that will be called in a loop.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from fstore.api.auth import Principal, RateLimiter, build_guard
from fstore.api.schemas import (
    FeatureRequest,
    FeatureResponse,
    FeatureVectorOut,
    ServedValueOut,
    SkewResponse,
)
from fstore.logging_setup import get_logger
from fstore.models import LeakageError
from fstore.online.store import OnlineStoreUnavailableError
from fstore.registry import RegistryError
from fstore.service import FeatureStore

log = get_logger(__name__)


def create_app(store: FeatureStore) -> FastAPI:
    settings = store.settings
    limiter = RateLimiter(per_minute=settings.auth.rate_limit_per_minute)
    guard = build_guard(settings, limiter)
    app = FastAPI(
        title="fstore",
        version="0.1.0",
        summary="Point-in-time correct feature serving",
    )

    @app.exception_handler(RegistryError)
    def _registry_error(request: Request, exc: RegistryError) -> Response:  # noqa: ARG001
        # 400, not 500: an unknown view is the caller asking for something that does
        # not exist, and a 500 sends the wrong team to investigate.
        return PlainTextResponse(str(exc), status_code=status.HTTP_400_BAD_REQUEST)

    @app.exception_handler(LeakageError)
    def _leakage_error(request: Request, exc: LeakageError) -> Response:  # noqa: ARG001
        # 500 and loud. A refused join is this system working correctly and the data
        # being wrong, which is a page rather than a client error.
        log.error("leakage_refused_over_http", detail=str(exc)[:400])
        return PlainTextResponse(f"refused: {exc}", status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)

    @app.post("/features", response_model=FeatureResponse)
    def features(body: FeatureRequest, principal: Principal = Depends(guard)) -> FeatureResponse:
        principal.require("features:read")
        try:
            vectors = store.serve(
                body.entity,
                body.keys,
                body.features,
                as_of=body.as_of,
                scopes=principal.scopes,
            )
        except OnlineStoreUnavailableError as exc:
            # Only reachable with the offline fallback disabled; 503 rather than 500
            # so a load balancer treats it as a dependency failure and retries
            # elsewhere instead of counting it against this process.
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None

        return FeatureResponse(
            entity=body.entity,
            vectors=[
                FeatureVectorOut(
                    entity_key=vector.entity_key,
                    as_of=vector.as_of,
                    values={
                        reference: ServedValueOut(
                            value=served.value,
                            freshness=served.freshness.value,
                            age_seconds=served.age_seconds,
                            event_time=served.event_time,
                            created_time=served.created_time,
                        )
                        for reference, served in vector.values.items()
                    },
                    stale=vector.stale,
                    missing=vector.missing,
                    degraded=vector.degraded,
                    degraded_reason=vector.degraded_reason,
                    source=vector.source,
                )
                for vector in vectors
            ],
        )

    @app.get("/views")
    def views(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("features:read")
        return {
            name: {
                "entity": view.entity,
                "version": view.version,
                "features": [
                    {"name": item.name, "dtype": item.dtype.value, "pii_derived": item.pii_derived}
                    for item in view.features
                ],
                "ttl_seconds": None if view.ttl is None else int(view.ttl.total_seconds()),
                "freshness_sla_seconds": (
                    None if view.freshness_sla is None else int(view.freshness_sla.total_seconds())
                ),
                "online": view.online,
                "owner": view.owner,
            }
            for name, view in sorted(store.registry.views.items())
        }

    @app.get("/lineage")
    def lineage(principal: Principal = Depends(guard)) -> list[dict[str, Any]]:
        principal.require("features:read")
        return [item.model_dump() for item in store.registry.lineage()]

    @app.post("/skew/{view}", response_model=SkewResponse)
    def skew(view: str, principal: Principal = Depends(guard)) -> SkewResponse:
        # Its own scope: a skew report quotes feature values for many entities,
        # including the PII-derived ones it has to read in order to check them.
        principal.require("features:admin")
        report = store.skew(view)
        return SkewResponse(
            view=view,
            checked=report.checked,
            mismatches=report.mismatches,
            missing_online=report.missing_online,
            rate=report.rate,
            ok=report.ok,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        # Unauthenticated on purpose: a load balancer cannot hold a token, and this
        # returns no feature values -- only freshness ages and whether the store is
        # reachable.
        return store.health()

    @app.get("/status")
    def status_endpoint(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("features:admin")
        return store.status()

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
