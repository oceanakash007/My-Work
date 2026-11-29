"""The HTTP surface.

Six endpoints, and the interesting thing about them is that `POST /research` is
not the whole API. The human-in-the-loop checkpoint needs `POST /plan` and
`POST /approve` to exist as separate calls, because approval is a *different
actor at a different time*: a plan is produced, a person reads it, and later —
possibly from a different client — the signed plan comes back to be executed.
Folding approval into a flag on the research call would make that impossible
and turn the checkpoint into a formality.

The plan travels in the approval request rather than being looked up by id. The
service holds no session state, so the approver signs exactly the plan they
read; a lookup would let the plan change between the reading and the signing,
which is the failure the checkpoint exists to prevent.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import PlainTextResponse

from researchagent.api.auth import Guard, Principal
from researchagent.api.schemas import (
    ApprovalRequest,
    CheckResponse,
    HealthResponse,
    PlanRequest,
    PlanResponse,
    ResearchRequest,
    ResearchResponse,
)
from researchagent.logging_setup import get_logger
from researchagent.models import ResearchPlan
from researchagent.planner import approve, revise
from researchagent.report.render import render_plan
from researchagent.report.schema import overall_confidence
from researchagent.service import ApprovalRequired, Outcome, ResearchService
from researchagent.telemetry import metrics_payload

log = get_logger(__name__)


def _response(outcome: Outcome, service: ResearchService) -> ResearchResponse:
    report = outcome.report
    return ResearchResponse(
        report_id=report.report_id,
        question=report.question,
        confidence=overall_confidence(report),
        stop_reason=report.stop_reason,
        sources=len(report.bibliography),
        claims=report.claim_count,
        disagreements=report.disagreement_count,
        markdown=outcome.markdown,
        report=report.dump(),
        check=CheckResponse(
            citation_integrity=outcome.verdict.citation_integrity,
            claim_grounding=outcome.verdict.claim_grounding,
            uncited_sentences=len(outcome.verdict.uncited),
            problems=outcome.verdict.problems,
            passed=outcome.ok(service.settings),
        ),
    )


def create_app(service: ResearchService | None = None, env: str | None = None) -> FastAPI:
    service = service or ResearchService.build(env)
    guard = Guard(service.settings)
    app = FastAPI(
        title="researchagent",
        version="0.1.0",
        summary="Plans research, reads real sources, reconciles them, and writes a cited report.",
    )
    app.state.service = service

    @app.post("/plan", response_model=PlanResponse)
    def plan_endpoint(body: PlanRequest, principal: Principal = Depends(guard)) -> PlanResponse:
        principal.require("research:read")
        plan = service.plan(body.question)
        return PlanResponse(
            plan=plan.dump(),
            markdown=render_plan_only(plan),
            approval_required=service.settings.plan.require_approval,
        )

    @app.post("/approve", response_model=ResearchResponse)
    def approve_endpoint(body: ApprovalRequest, principal: Principal = Depends(guard)) -> ResearchResponse:
        """Sign a plan — optionally editing it first — and run it."""
        principal.require("research:write")
        try:
            plan = ResearchPlan.model_validate(body.plan)
        except Exception as exc:
            # Renamed upstream: HTTP_422_UNPROCESSABLE_ENTITY is deprecated in
            # favour of HTTP_422_UNPROCESSABLE_CONTENT (RFC 9110 dropped the
            # "entity" wording). The suite turns DeprecationWarnings into
            # failures, which is how this was caught the week it landed.
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=f"invalid plan: {exc}") from exc
        for sub_id, replacement in body.revisions.items():
            try:
                revise(plan, sub_id, replacement)
            except KeyError as exc:
                raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        approve(plan, body.approver)
        outcome = service.research(plan)
        return _response(outcome, service)

    @app.post("/research", response_model=ResearchResponse)
    def research_endpoint(body: ResearchRequest, principal: Principal = Depends(guard)) -> ResearchResponse:
        principal.require("research:write")
        try:
            outcome = service.research(body.question, approver=body.approver)
        except ApprovalRequired as exc:
            # 409 rather than 403: the request is well-formed and the caller is
            # permitted; the workflow state is what is wrong, and the body
            # carries the plan they need to approve.
            raise HTTPException(
                status.HTTP_409_CONFLICT,
                detail={"error": str(exc), "plan": exc.plan.dump()},
            ) from exc
        return _response(outcome, service)

    @app.get("/report/{report_id}", response_class=PlainTextResponse)
    def report_endpoint(report_id: str, principal: Principal = Depends(guard)) -> str:
        principal.require("research:read")
        import json  # noqa: PLC0415 - only this endpoint reads stored runs

        for path in service.stored_runs():
            if path.stem == report_id:
                return str(json.loads(path.read_text(encoding="utf-8"))["markdown"])
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=f"no stored run {report_id}")

    @app.get("/health", response_model=HealthResponse)
    def health_endpoint(response: Response) -> HealthResponse:
        problems = service.health()
        if problems:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(status="ok" if not problems else "degraded", env=service.settings.env, problems=problems)

    @app.get("/status")
    def status_endpoint(principal: Principal = Depends(guard)) -> dict[str, Any]:
        principal.require("research:read")
        return service.status()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics_endpoint() -> Response:
        return Response(content=metrics_payload(), media_type="text/plain; version=0.0.4")

    @app.middleware("http")
    async def rate_limit_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        remaining = getattr(request.state, "rate_remaining", None)
        if remaining is not None:
            response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response

    return app


def render_plan_only(plan: ResearchPlan) -> str:
    """Render a plan without constructing a report around it."""
    from researchagent.models import Report  # noqa: PLC0415 - avoids a cycle at import time

    return render_plan(Report(question=plan.question, plan=plan))
