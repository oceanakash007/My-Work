"""The HTTP service.

The service object is built once in the lifespan handler and stored on
``app.state``. Endpoints read it through a dependency, which is what makes
``dependency_overrides`` work in tests -- a module-level global would be
constructed at import time and could not be replaced, and the test suite would
be reduced to testing against the real graph on disk.

Endpoints:
  GET  /health   readiness, graph statistics, insecure-default warnings
  GET  /metrics  Prometheus exposition
  POST /query    ask a question
  GET  /entity/{name}      provenance for one entity
  GET  /communities        community summaries at a level
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from kgrag.api.auth import require_auth
from kgrag.api.schemas import (
    CommunityView,
    EntityView,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from kgrag.logging_setup import configure_logging, get_logger
from kgrag.models import RetrievalMode
from kgrag.retrieval.link import EntityLinker
from kgrag.service import GraphRagService
from kgrag.settings import Settings, get_settings
from kgrag.telemetry import configure_tracing, metrics_payload

log = get_logger(__name__)


def get_service(request: Request) -> GraphRagService:
    service: GraphRagService | None = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - lifespan always sets it
        raise HTTPException(status_code=503, detail="service is not ready")
    return service


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.observability.log_level, settings.observability.log_json)
    configure_tracing(
        settings.observability.service_name,
        settings.observability.trace_exporter,
        settings.observability.otlp_endpoint,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Only load if a test has not already injected a service. Overwriting
        # an injected one is a subtle and expensive bug: the tests appear to
        # pass while exercising the on-disk graph instead of their fixture.
        if getattr(app.state, "service", None) is None:
            app.state.service = GraphRagService.load(settings)
            log.info("service_loaded", **app.state.service.health().stats.model_dump(mode="json"))
        yield

    app = FastAPI(
        title="kgrag",
        version="0.1.0",
        description="GraphRAG with local and global retrieval modes.",
        lifespan=lifespan,
    )
    app.state.settings = settings

    @app.get("/health", response_model=HealthResponse)
    def health(service: Annotated[GraphRagService, Depends(get_service)]) -> HealthResponse:
        report = service.health()
        return HealthResponse(
            ready=report.ready,
            entities=report.stats.entities,
            relations=report.stats.relations,
            communities=report.stats.communities,
            levels=report.stats.levels,
            isolated_entities=report.stats.isolated_entities,
            largest_component=report.stats.largest_component,
            chunks_indexed=report.chunk_index,
            embedder=report.embedder,
            generator=report.generator,
            insecure_defaults=report.insecure,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=metrics_payload(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/query", response_model=QueryResponse)
    def query(
        body: QueryRequest,
        service: Annotated[GraphRagService, Depends(get_service)],
        _: Annotated[None, Depends(require_auth)],
    ) -> QueryResponse:
        answer = service.answer(body.question, RetrievalMode(body.mode))
        return QueryResponse(
            question=answer.question,
            answer=answer.answer,
            mode=answer.mode.value,
            classifier=answer.decision.classifier,
            confidence=answer.decision.confidence,
            reason=answer.decision.reason,
            linked_entities=answer.decision.linked_entities,
            abstained=answer.abstained,
            degraded=answer.degraded,
            degraded_reason=answer.degraded_reason,
            latency_ms=answer.latency_ms,
            model=answer.model,
            citations=[c.model_dump() for c in answer.citations],
            context=(
                [u.model_dump() for u in answer.context_units] if body.include_context else []
            ),
        )

    @app.get("/entity/{name}", response_model=EntityView)
    def entity(
        name: str,
        service: Annotated[GraphRagService, Depends(get_service)],
        _: Annotated[None, Depends(require_auth)],
    ) -> EntityView:
        links = EntityLinker(service.store, service.embedder).link(name, top_k=1, min_score=0.3)
        if not links:
            raise HTTPException(status_code=404, detail=f"no entity matching {name!r}")
        found = links[0].entity
        neighbours = [
            {
                "predicate": relation.predicate,
                "direction": "out" if relation.subject_id == found.entity_id else "in",
                "other": getattr(service.store.get_entity(other), "name", other),
                "support": relation.support,
                "doc_ids": sorted(relation.doc_ids),
            }
            for relation, other in service.store.neighbours(found.entity_id)[:50]
        ]
        return EntityView(
            entity_id=found.entity_id,
            name=found.name,
            type=found.type.value,
            description=found.description,
            aliases=sorted(found.aliases),
            support=found.support,
            doc_ids=sorted(found.doc_ids),
            degree=service.store.degree(found.entity_id),
            neighbours=neighbours,
        )

    @app.get("/communities", response_model=list[CommunityView])
    def communities(
        service: Annotated[GraphRagService, Depends(get_service)],
        _: Annotated[None, Depends(require_auth)],
        level: int = 1,
        limit: int = 20,
    ) -> list[CommunityView]:
        found = sorted(service.store.communities(level), key=lambda c: -c.rank)[:limit]
        return [
            CommunityView(
                community_id=c.community_id,
                level=c.level,
                title=c.title,
                summary=c.summary,
                summary_model=c.summary_model,
                size=c.size,
                rank=c.rank,
                entities=[
                    getattr(service.store.get_entity(e), "name", e) for e in c.entity_ids[:40]
                ],
            )
            for c in found
        ]

    return app
