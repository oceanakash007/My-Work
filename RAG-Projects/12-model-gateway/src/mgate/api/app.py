"""The HTTP API.

The scopes matter more here than in most services. `/predict` is on the critical path
of every request; `/deploy/*` changes what production serves. Giving those the same
scope means anything that can score a transaction can also promote a model, which is
not a distinction worth losing to brevity.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import PlainTextResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from mgate.api.auth import Principal, RateLimiter, build_guard
from mgate.api.schemas import (
    CanaryRequest,
    DecisionResponse,
    PredictRequest,
    PredictResponse,
    ReplayRequest,
    ReplayResponse,
    ShadowRequest,
)
from mgate.gateway import ShadowLeakError
from mgate.logging_setup import get_logger
from mgate.registry import RegistryError
from mgate.service import GatewayService

log = get_logger(__name__)


def create_app(service: GatewayService) -> FastAPI:
    settings = service.settings
    limiter = RateLimiter(per_minute=settings.auth.rate_limit_per_minute)
    guard = build_guard(settings, limiter)
    app = FastAPI(title="mgate", version="0.1.0", summary="Model gateway with honest canaries")

    @app.exception_handler(RegistryError)
    def _registry_error(request: Request, exc: RegistryError) -> Response:  # noqa: ARG001
        # 400: an unknown version is the caller naming something that does not exist,
        # and a 500 sends the wrong team to investigate.
        return PlainTextResponse(str(exc), status_code=status.HTTP_400_BAD_REQUEST)

    @app.exception_handler(ShadowLeakError)
    def _shadow_leak(request: Request, exc: ShadowLeakError) -> Response:  # noqa: ARG001
        # 500 and loud. If this can happen the gateway's central safety property is
        # gone, and returning a shadow's answer to a caller is worse than failing.
        log.error("shadow_leak", detail=str(exc)[:300])
        return PlainTextResponse(f"refused: {exc}", status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)

    @app.post("/predict", response_model=PredictResponse)
    async def predict(body: PredictRequest, principal: Principal = Depends(guard)) -> PredictResponse:
        principal.require("predict")
        try:
            result = await service.apredict(body.features, body.request_id)
        except ShadowLeakError:
            raise
        except Exception as exc:
            # The *served* variant failed. Surfaced as a 502 rather than a 500: the
            # gateway is working and the model it routed to is not, and the two send
            # different people to different dashboards.
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY, detail=f"the serving model failed: {exc}"
            ) from None
        return PredictResponse(**result.dump())

    @app.get("/deployment")
    def deployment(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("predict")
        return {
            "deployment": service.gateway.deployment.describe(),
            "variants": [variant.model_dump() for variant in service.gateway.deployment.variants],
            "last_known_good": service.gateway.last_known_good.describe(),
        }

    @app.post("/deploy/canary")
    def deploy_canary(body: CanaryRequest, principal: Principal = Depends(guard)) -> dict[str, Any]:
        # Its own scope: this changes what production serves.
        principal.require("deploy")
        deployment = service.deploy_canary(body.reference, body.weight)
        return {"deployment": deployment.describe()}

    @app.post("/deploy/shadow")
    def deploy_shadow(body: ShadowRequest, principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("deploy")
        deployment = service.deploy_shadow(body.reference)
        return {"deployment": deployment.describe()}

    @app.post("/evaluate", response_model=DecisionResponse | None)
    def evaluate(principal: Principal = Depends(guard)) -> DecisionResponse | None:
        principal.require("deploy")
        decision = service.evaluate()
        return None if decision is None else DecisionResponse(**decision.dump())

    @app.post("/replay", response_model=ReplayResponse)
    def replay(body: ReplayRequest, principal: Principal = Depends(guard)) -> ReplayResponse:
        # `admin`, not `deploy`: a replay report quotes the features of logged
        # requests, which is production input data.
        principal.require("admin")
        result = service.replay(body.reference)
        return ReplayResponse(
            reference=body.reference,
            requests=result.requests,
            matched=result.matched,
            agreement=round(result.agreement, 6),
            mean_absolute_difference=result.mean_absolute_difference,
            differed=result.differed,
            errors=result.errors,
        )

    @app.get("/routing/{request_id}")
    def routing(request_id: str, principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("predict")
        return service.explain_routing(request_id)

    @app.get("/health")
    def health() -> dict[str, Any]:
        # Unauthenticated: a load balancer cannot hold a token, and this returns no
        # predictions and no features.
        return service.health()

    @app.get("/status")
    def status_endpoint(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("admin")
        return service.status()

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
