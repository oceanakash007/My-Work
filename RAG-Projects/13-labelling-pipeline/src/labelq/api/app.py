"""The HTTP API.

Three audiences, three scopes, and the separation is the point. `annotate` is held by every
annotator — often contractors on a crowd platform. `review` is held by the people who work the
disagreement queue. `admin` reads the gold labels and the annotator scores.

Collapsing them means an annotator can read the gold labels, which are the answers to the
honeypots they are about to be given, and the quality measurement stops measuring anything.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from labelq.adjudicate import AdjudicationError
from labelq.agreement import AgreementError
from labelq.api.auth import Principal, RateLimiter, build_guard
from labelq.api.schemas import (
    BatchRequest,
    BatchResponse,
    QueuedItem,
    SubmitRequest,
    SubmitResponse,
)
from labelq.logging_setup import get_logger
from labelq.models import Annotation
from labelq.service import LabelService
from labelq.store import StoreError

log = get_logger(__name__)


def create_app(service: LabelService) -> FastAPI:
    settings = service.settings
    limiter = RateLimiter(per_minute=settings.auth.rate_limit_per_minute)
    guard = build_guard(settings, limiter)
    app = FastAPI(title="labelq", version="0.1.0", summary="Annotation quality, measured honestly")

    @app.exception_handler(StoreError)
    def _store_error(request: Request, exc: StoreError) -> Response:  # noqa: ARG001
        # 400: an unknown item or an out-of-schema label is the caller naming something that
        # does not exist, and a 500 sends the wrong team to investigate.
        return PlainTextResponse(str(exc), status_code=status.HTTP_400_BAD_REQUEST)

    @app.exception_handler(AdjudicationError)
    def _adjudication_error(request: Request, exc: AdjudicationError) -> Response:  # noqa: ARG001
        # 409, not 400: the request is well formed and the *data* is in a state that cannot be
        # aggregated -- mixed guideline versions, or one annotator twice on an item.
        return PlainTextResponse(str(exc), status_code=status.HTTP_409_CONFLICT)

    @app.exception_handler(AgreementError)
    def _agreement_error(request: Request, exc: AgreementError) -> Response:  # noqa: ARG001
        return PlainTextResponse(str(exc), status_code=status.HTTP_409_CONFLICT)

    @app.get("/queue/{task}", response_model=list[QueuedItem])
    def queue(task: str, count: int = 10, principal: Principal = Depends(guard)) -> list[QueuedItem]:
        """Items for this annotator. Honeypots are in here and indistinguishable."""
        principal.require("annotate")
        rows = service.next_items(task, principal.subject, count=count)
        # Built through the response model rather than returned raw, so a honeypot answer has
        # nowhere to go even if a future change puts one in the dict.
        return [
            QueuedItem(item_id=row["item_id"], text=str(row["text"]), labels=list(row["labels"]))
            for row in rows
        ]

    @app.post("/annotations", response_model=SubmitResponse)
    def submit(body: SubmitRequest, principal: Principal = Depends(guard)) -> SubmitResponse:
        principal.require("annotate")
        annotator = principal.subject
        if body.annotator is not None and body.annotator != principal.subject:
            # Submitting under somebody else's name needs its own scope. Without that check, one
            # annotator can file labels as a colleague, and every measurement here -- agreement,
            # leave-one-out scoring, the honeypot record -- assumes the author is who the row
            # says.
            principal.require("annotate:onbehalf")
            annotator = body.annotator
        stored = service.submit(
            Annotation(
                item_id=body.item_id,
                annotator=annotator,
                label=body.label,
                guideline=body.guideline,
                seconds=body.seconds,
                confidence=body.confidence,
                note=body.note,
            )
        )
        return SubmitResponse(
            item_id=stored.item_id,
            annotator=stored.annotator,
            label=stored.label,
            guideline=stored.guideline,
        )

    @app.post("/batch", response_model=BatchResponse)
    def batch(body: BatchRequest, principal: Principal = Depends(guard)) -> BatchResponse:
        # `review`, not `annotate`: this returns the agreement figures and the annotator scores,
        # and an annotator who can see their own leave-one-out score can optimise for it, which
        # is optimising for agreeing with the majority rather than for reading the guideline.
        principal.require("review")
        report, _ = service.batch(body.task, body.guideline, body.exclude)
        payload = report.dump()
        return BatchResponse(**{**payload, "scores": payload["scores"]})

    @app.get("/review/{task}")
    def review(
        task: str,
        guideline: str | None = None,
        limit: int = 20,
        principal: Principal = Depends(guard),
    ) -> list[dict[str, Any]]:
        """The disagreement queue, worst first."""
        principal.require("review")
        return service.queue(task, guideline, limit=limit)

    @app.get("/annotators/{task}")
    def annotators(
        task: str, guideline: str | None = None, principal: Principal = Depends(guard)
    ) -> list[dict[str, Any]]:
        # `guideline` is optional and omitting it is answered with a 409 when the log holds more
        # than one version, because scores pooled across a guideline edit are scores of two
        # different tasks. The refusal names the versions.
        principal.require("admin")
        return service.annotators(task, guideline)

    @app.get("/gold/{task}")
    def gold(task: str, principal: Principal = Depends(guard)) -> dict[str, Any]:
        # `admin`. The gold labels include the answers to every honeypot an annotator is about
        # to be shown, so this is not a read an annotator may have.
        principal.require("admin")
        report, labels = service.batch(task)
        if report.verdict.value == "reject":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"this batch was rejected ({report.reason.value}): {report.detail} "
                    "Gold labels from a rejected batch are the thing this service exists to "
                    "prevent shipping, so they are not served."
                ),
            )
        return {
            "task": task,
            "verdict": report.verdict.value,
            "labels": {item_id: label.model_dump() for item_id, label in labels.items()},
        }

    @app.get("/honeypots/{task}")
    def honeypots(task: str, principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("admin")
        return service.honeypots(task)

    @app.get("/health")
    def health() -> dict[str, Any]:
        # Unauthenticated: a load balancer cannot hold a token, and this returns no item text,
        # no labels and no annotator scores.
        return service.health()

    @app.get("/status")
    def status_endpoint(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("admin")
        return service.status()

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
