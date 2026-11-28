"""Incremental ingestion: adding documents without rebuilding the graph.

A full rebuild on every new document is the default in most GraphRAG
implementations and it is fine right up until it is not. The cost is dominated
by extraction -- one model call per chunk -- so re-extracting 50,000 unchanged
documents to add one is not a slow operation, it is an expensive one, and on a
corpus that grows daily it is the whole budget.

What can and cannot be done incrementally is not symmetric, and pretending
otherwise is where these systems go wrong:

**Extraction is trivially incremental.** Chunks are independent; only the new
document's chunks need extracting.

**Entity resolution is incremental with care.** New mentions are resolved
against the EXISTING canonical entities rather than from scratch. The cost is
real and is documented here rather than hidden: resolution becomes
order-dependent. If "ACA" arrives before "Atlantic Commerce Authority", the
canonical name is the acronym, where a full rebuild would have chosen the
expansion. The graph is correct either way; the labels differ.

**Community detection is NOT incremental, and no amount of engineering makes
it so.** Communities are a global property of the graph: one new edge between
two previously unconnected regions can legitimately merge two communities, and
every summary in both is then stale. What CAN be done is to decide *when* to
recompute, and to know what is stale in the meantime. That is what
``staleness`` measures and what ``plan`` reports. Recomputation policy lives in
OPERATIONS.md, driven by that ratio rather than by a fixed schedule.

The honest summary: ingestion is cheap, community recomputation is periodic,
and between recomputations global search is answering from summaries that do
not know about the newest documents. The system says so rather than hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from kgrag.build import chunk_documents, relations_from_triples
from kgrag.embeddings import Embedder
from kgrag.extract import build_extractor
from kgrag.graph.hierarchy import assemble_hierarchy, detect_communities
from kgrag.graph.memory import MemoryGraphStore
from kgrag.ingest.loader import load_document
from kgrag.logging_setup import get_logger
from kgrag.models import Chunk, Document, Entity, Mention
from kgrag.resolve import EntityResolver
from kgrag.retrieval.vector import ChunkIndex
from kgrag.settings import Settings
from kgrag.telemetry import COMMUNITY_STALENESS, DOCS_INGESTED

log = get_logger(__name__)


@dataclass
class IngestReport:
    documents: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    chunks: int = 0
    new_entities: int = 0
    matched_entities: int = 0
    new_relations: int = 0
    communities_recomputed: bool = False
    staleness_before: float = 0.0
    staleness_after: float = 0.0

    @property
    def summary(self) -> str:
        return (
            f"{len(self.documents)} ingested, {len(self.skipped)} unchanged; "
            f"+{self.new_entities} entities ({self.matched_entities} matched existing), "
            f"+{self.new_relations} relations; "
            f"communities {'recomputed' if self.communities_recomputed else 'unchanged'} "
            f"(staleness {self.staleness_before:.3f} -> {self.staleness_after:.3f})"
        )


class IncrementalIngestor:
    def __init__(
        self,
        settings: Settings,
        store: MemoryGraphStore,
        index: ChunkIndex,
        embedder: Embedder,
        chat_model: object | None = None,
    ) -> None:
        self._s = settings
        self._store = store
        self._index = index
        self._embedder = embedder
        self._model = chat_model
        # Entities present at the last community computation. The denominator
        # of the staleness ratio, captured rather than recomputed so that it
        # reflects the graph the summaries were actually written from.
        self._entities_at_last_partition = len(store.all_entities())

    # -- staleness ---------------------------------------------------------- #

    def staleness(self) -> float:
        """Fraction of the graph's entities that the summaries do not know about.

        The number that drives recomputation policy. It is deliberately about
        ENTITIES rather than documents: ingesting fifty documents that mention
        only existing entities changes the community structure very little,
        while one document introducing a new supplier that bridges two
        previously separate regions can change it a lot.
        """
        current = len(self._store.all_entities())
        if current == 0:
            return 0.0
        added = max(0, current - self._entities_at_last_partition)
        ratio = added / current
        COMMUNITY_STALENESS.set(ratio)
        return round(ratio, 4)

    # -- ingestion ---------------------------------------------------------- #

    def ingest_paths(
        self, paths: list[Path], recompute_threshold: float | None = 0.10
    ) -> IngestReport:
        documents = [load_document(p) for p in paths]
        return self.ingest(documents, recompute_threshold)

    def ingest(
        self, documents: list[Document], recompute_threshold: float | None = 0.10
    ) -> IngestReport:
        report = IngestReport(staleness_before=self.staleness())

        known = self._store.document_hashes()
        fresh: list[Document] = []
        for document in documents:
            if known.get(document.doc_id) == document.content_hash:
                report.skipped.append(document.doc_id)
                DOCS_INGESTED.labels(outcome="unchanged").inc()
                continue
            if document.doc_id in known:
                # A changed document is a delete followed by an insert. Adding
                # the new mentions without removing the old ones leaves the
                # graph asserting both the old and new versions of every fact
                # the edit changed -- a contradiction the system has no way to
                # detect later.
                self._store.delete_document(document.doc_id)
            fresh.append(document)

        if not fresh:
            report.staleness_after = report.staleness_before
            return report

        chunks = chunk_documents(fresh, self._s)
        report.chunks = len(chunks)
        report.documents = [d.doc_id for d in fresh]

        extractor = build_extractor(self._s, self._model)
        extractions = extractor.extract_corpus(chunks)
        mentions = [m for e in extractions for m in e.mentions]

        new_entities, surface_to_entity, matched = self._resolve_against_existing(mentions)
        # `new_entities` is every entity the resolver returned, existing ones
        # included -- they are re-emitted so their provenance can be merged.
        # Reporting that number as "new" made a no-op ingest look like it had
        # added the whole graph.
        report.new_entities = len(new_entities) - matched
        report.matched_entities = matched

        self._store.upsert_entities(new_entities)
        relations = relations_from_triples(
            extractions, surface_to_entity, self._s.graph.min_relation_support
        )
        before = len(self._store.all_relations())
        self._store.upsert_relations(relations)
        report.new_relations = len(self._store.all_relations()) - before

        self._index.add(chunks)
        for document in fresh:
            self._store.record_document(document.doc_id, document.content_hash)
        DOCS_INGESTED.labels(outcome="ingested").inc(len(fresh))

        report.staleness_after = self.staleness()
        if recompute_threshold is not None and report.staleness_after >= recompute_threshold:
            self.recompute_communities()
            report.communities_recomputed = True
            report.staleness_after = self.staleness()

        log.info("incremental_ingest", **{"summary": report.summary})
        return report

    def _resolve_against_existing(
        self, mentions: list[Mention]
    ) -> tuple[list[Entity], dict[str, str], int]:
        """Resolve new mentions against the entities already in the graph.

        Existing entities are injected as synthetic single mentions so the
        ordinary resolver runs unchanged -- one code path, one set of
        thresholds, one set of tests. The alternative (a separate "incremental
        resolve" routine) is how the batch and incremental paths drift apart
        until they produce different graphs from the same corpus.
        """
        existing = self._store.all_entities()
        synthetic = [
            Mention.make(
                surface=entity.name,
                type=entity.type,
                chunk_id=entity.chunk_ids[0] if entity.chunk_ids else "existing",
                doc_id=entity.doc_ids[0] if entity.doc_ids else "existing",
                description=entity.description,
            )
            for entity in existing
        ]
        by_name = {e.name: e for e in existing}

        resolver = EntityResolver(self._s.resolution, embedder=self._embedder)
        report = resolver.resolve(synthetic + mentions)

        new_entities: list[Entity] = []
        matched = 0
        for entity in report.entities:
            prior = by_name.get(entity.name)
            if prior is None and any(alias in by_name for alias in entity.aliases):
                # The cluster contains an existing entity under an alias: keep
                # the EXISTING canonical name so ids stay stable across
                # ingests. Letting the new surface win would change the entity
                # id, orphan every relation pointing at the old one, and look
                # like the entity had been deleted and replaced.
                prior = next(by_name[a] for a in entity.aliases if a in by_name)
            if prior is not None:
                matched += 1
                merged = prior.model_copy(deep=True)
                merged.aliases = sorted({*merged.aliases, *entity.aliases} - {merged.name})
                merged.mention_ids = sorted({*merged.mention_ids, *entity.mention_ids})
                merged.chunk_ids = sorted({*merged.chunk_ids, *entity.chunk_ids} - {"existing"})
                merged.doc_ids = sorted({*merged.doc_ids, *entity.doc_ids} - {"existing"})
                if len(entity.description) > len(merged.description):
                    merged.description = entity.description
                new_entities.append(merged)
                for surface in [entity.name, *entity.aliases]:
                    report.surface_to_entity[surface] = merged.entity_id
            else:
                new_entities.append(entity)

        return new_entities, report.surface_to_entity, matched

    # -- community recomputation -------------------------------------------- #

    def recompute_communities(self) -> int:
        """Recompute the whole hierarchy and resummarise.

        Deliberately whole-graph. A partial recomputation confined to the
        "affected region" is possible in principle, and it is unsound in
        practice for the reason at the top of this module: one new edge can
        merge two communities that were never near the new document. Scoping
        the recomputation to the region around new entities produces a
        partition that is locally sensible and globally inconsistent, which is
        worse than a stale one, because a stale partition at least knows what
        it does not know.
        """
        from kgrag.community.summarize import CommunitySummariser  # noqa: PLC0415 - import cycle

        entities = self._store.all_entities()
        relations = self._store.all_relations()
        result, order = detect_communities(entities, relations, self._s.community)
        communities = assemble_hierarchy(result, order, entities, relations)
        self._store.set_communities(communities)

        chunks: dict[str, Chunk] = {c.chunk_id: c for c in self._index.chunks}
        summariser = CommunitySummariser(self._s.community, self._store, chunks, self._model)
        written = summariser.summarise_all(communities)
        self._store.set_communities(communities)

        self._entities_at_last_partition = len(entities)
        COMMUNITY_STALENESS.set(0.0)
        log.info("communities_recomputed", communities=len(communities), summaries=written)
        return written
