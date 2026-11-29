"""The build pipeline: corpus in, knowledge graph out.

Ordered so that each stage's output is a complete, inspectable artefact rather
than a value passed straight into the next call. That matters operationally:
when a graph looks wrong, the first question is always *which stage* made it
wrong, and a pipeline that only materialises the final graph cannot answer it.
Every stage's output is therefore available on the returned ``BuildResult``
and written to disk by ``kg build``.

Stages:
  documents -> chunks -> extraction -> resolution -> graph -> communities -> summaries
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from kgrag.community.summarize import CommunitySummariser
from kgrag.embeddings import Embedder, build_embedder
from kgrag.extract import build_extractor
from kgrag.graph.hierarchy import assemble_hierarchy, detect_communities
from kgrag.graph.memory import MemoryGraphStore
from kgrag.ingest.chunker import chunk_document
from kgrag.ingest.loader import load_corpus
from kgrag.logging_setup import get_logger
from kgrag.models import (
    Chunk,
    Community,
    Document,
    Entity,
    ExtractionResult,
    GraphStats,
    Relation,
)
from kgrag.resolve import EntityResolver, ResolutionReport
from kgrag.settings import Settings
from kgrag.telemetry import DOCS_INGESTED, MENTIONS, stage_span

log = get_logger(__name__)


@dataclass
class BuildResult:
    documents: list[Document] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    extractions: list[ExtractionResult] = field(default_factory=list)
    resolution: ResolutionReport | None = None
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    communities: list[Community] = field(default_factory=list)
    modularities: list[float] = field(default_factory=list)
    stats: GraphStats = field(default_factory=GraphStats)
    elapsed_seconds: float = 0.0

    @property
    def chunks_by_id(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks}


def chunk_documents(documents: list[Document], settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(document.doc_id, document.text, settings.chunk, title=document.title)
        )
    return chunks


def relations_from_triples(
    extractions: list[ExtractionResult],
    surface_to_entity: dict[str, str],
    min_support: int,
) -> list[Relation]:
    """Bind extracted triples to canonical entities and deduplicate.

    A triple whose subject or object did not survive resolution is dropped
    rather than attached to a placeholder. The alternative -- inventing a node
    for an unresolved surface form -- produces a graph full of one-edge
    entities that no query ever reaches and that inflate every structural
    statistic operators use to judge graph health.
    """
    merged: dict[str, Relation] = {}
    for extraction in extractions:
        for triple in extraction.triples:
            subject_id = surface_to_entity.get(triple.subject)
            object_id = surface_to_entity.get(triple.object)
            if not subject_id or not object_id or subject_id == object_id:
                continue
            relation = Relation.make(subject_id, triple.predicate, object_id, triple.description)
            existing = merged.get(relation.relation_id)
            if existing is None:
                relation.chunk_ids = [triple.chunk_id]
                relation.doc_ids = [triple.doc_id]
                merged[relation.relation_id] = relation
            else:
                if triple.chunk_id not in existing.chunk_ids:
                    existing.chunk_ids.append(triple.chunk_id)
                if triple.doc_id not in existing.doc_ids:
                    existing.doc_ids.append(triple.doc_id)
    return [r for r in merged.values() if r.support >= min_support]


def build_graph(
    settings: Settings,
    corpus_dir: Path | None = None,
    embedder: Embedder | None = None,
    chat_model: object | None = None,
    store: MemoryGraphStore | None = None,
    summarise: bool = True,
) -> tuple[MemoryGraphStore, BuildResult]:
    started = time.perf_counter()
    embedder = embedder or build_embedder(settings)
    store = store or MemoryGraphStore()
    result = BuildResult()

    with stage_span("load") as span:
        result.documents = load_corpus(corpus_dir or settings.resolved_path(settings.corpus_dir))
        span["documents"] = len(result.documents)
        DOCS_INGESTED.labels(outcome="loaded").inc(len(result.documents))

    with stage_span("chunk") as span:
        result.chunks = chunk_documents(result.documents, settings)
        span["chunks"] = len(result.chunks)

    with stage_span("extract") as span:
        extractor = build_extractor(settings, chat_model)
        result.extractions = extractor.extract_corpus(result.chunks)
        mentions = [m for e in result.extractions for m in e.mentions]
        for mention in mentions:
            MENTIONS.labels(type=mention.type.value).inc()
        span["mentions"] = len(mentions)
        span["triples"] = sum(len(e.triples) for e in result.extractions)
        span["extractor"] = extractor.name

    with stage_span("resolve") as span:
        resolver = EntityResolver(settings.resolution, embedder=embedder)
        result.resolution = resolver.resolve(mentions)
        result.entities = result.resolution.entities
        span["entities"] = len(result.entities)
        span["candidate_pairs"] = result.resolution.candidate_pairs
        span["merges"] = len(result.resolution.merges)

    with stage_span("graph") as span:
        result.relations = relations_from_triples(
            result.extractions,
            result.resolution.surface_to_entity,
            settings.graph.min_relation_support,
        )
        store.upsert_entities(result.entities)
        store.upsert_relations(result.relations)
        for document in result.documents:
            store.record_document(document.doc_id, document.content_hash)
        span["relations"] = len(result.relations)

    with stage_span("communities") as span:
        leiden_result, order = detect_communities(
            result.entities, result.relations, settings.community
        )
        result.communities = assemble_hierarchy(
            leiden_result, order, result.entities, result.relations
        )
        result.modularities = leiden_result.modularities
        store.set_communities(result.communities)
        span["levels"] = leiden_result.depth
        span["communities"] = len(result.communities)

    if summarise:
        with stage_span("summarise") as span:
            summariser = CommunitySummariser(
                settings.community, store, result.chunks_by_id, chat_model
            )
            summarised = summariser.summarise_all(result.communities)
            store.set_communities(result.communities)
            span["summaries"] = summarised

    result.stats = store.stats()
    result.elapsed_seconds = round(time.perf_counter() - started, 3)
    log.info(
        "build_complete",
        documents=len(result.documents),
        chunks=len(result.chunks),
        entities=result.stats.entities,
        relations=result.stats.relations,
        communities=result.stats.communities,
        levels=result.stats.levels,
        modularity=result.modularities[-1] if result.modularities else 0.0,
        seconds=result.elapsed_seconds,
    )
    return store, result
