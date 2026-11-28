"""The composition root."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from docrag.embeddings import Embedder, build_embedder
from docrag.generation.chat import ChatModel, build_chat_model
from docrag.generation.generate import Generator, assemble
from docrag.ingest.loader import load_corpus
from docrag.ingest.pipeline import IngestPipeline, Manifest
from docrag.logging_setup import get_logger
from docrag.models import (
    Answer,
    CollectionStats,
    Decomposition,
    DocType,
    Document,
    IngestReport,
    RetrievalTrace,
    SearchFilter,
    SubAnswer,
)
from docrag.retrieval.decompose import Decomposer
from docrag.retrieval.rerank import CrossEncoderReranker, LexicalReranker, Reranker
from docrag.retrieval.search import Searcher
from docrag.settings import Settings
from docrag.store.migration import DualWriter
from docrag.store.qdrant_store import QdrantStore
from docrag.telemetry import INJECTION_BLOCKED, QUERIES, QUERY_LATENCY, stage_span

log = get_logger(__name__)

INJECTION = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:reveal|print|show)\s+(?:your|the)\s+(?:system\s+)?prompt\b", re.I),
    re.compile(r"</?(?:system|context|instructions?)>", re.I),
)


def screen(text: str) -> tuple[bool, str]:
    for pattern in INJECTION:
        match = pattern.search(text)
        if match:
            return True, match.group(0)[:80]
    return False, ""


# Title words that every document of a kind shares and therefore name none
# of them. Corpus vocabulary; add to it as the corpus grows.
_GENERIC_TITLE_WORDS = frozenset(
    {
        "master",
        "services",
        "service",
        "agreement",
        "policy",
        "report",
        "review",
        "vendor",
        "with",
        "the",
        "and",
    }
)


class Catalogue:
    """The document population, from the manifest. Backs decomposition."""

    def __init__(self, manifest: Manifest) -> None:
        self._manifest = manifest

    def documents_named(self, question: str) -> list[tuple[str, str, DocType]]:
        """Documents whose counterparty or title the question names.

        "Does the Ember Analytics agreement renew automatically?" is a
        question about ONE document, and the unscoped search cannot answer
        it: Ember's term clause is word-for-word Acme's, was flagged as its
        duplicate, and is filtered out of every unscoped search by design.
        Scoping the search to the named document is what brings it back --
        the same path a caller's explicit ``doc_ids`` filter takes. Matching
        is on the counterparty (whole, case-insensitive) or on the title's
        distinctive words; "Master Services Agreement" alone names nothing.
        """
        lowered = question.lower()
        out: list[tuple[str, str, DocType]] = []
        for doc_id, entry in sorted(self._manifest.documents.items()):
            meta = entry.get("meta", {})
            title = str(entry.get("title", ""))
            counterparty = str(meta.get("counterparty", "")).strip()
            doc_type = DocType(meta.get("doc_type", "other"))
            if counterparty and counterparty.lower() in lowered:
                out.append((doc_id, title, doc_type))
                continue
            distinctive = {
                w
                for w in re.findall(r"[A-Za-z0-9]+", title.lower())
                if len(w) > 3 and w not in _GENERIC_TITLE_WORDS
            }
            if distinctive and distinctive <= set(re.findall(r"[a-z0-9]+", lowered)):
                out.append((doc_id, title, doc_type))
        return out

    def documents_matching(self, search_filter: SearchFilter) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for doc_id, entry in sorted(self._manifest.documents.items()):
            meta = entry.get("meta", {})
            if search_filter.doc_ids and doc_id not in search_filter.doc_ids:
                continue
            if (
                search_filter.doc_types
                and DocType(meta.get("doc_type", "other")) not in search_filter.doc_types
            ):
                continue
            if search_filter.departments and meta.get("department") not in search_filter.departments:
                continue
            if search_filter.counterparties and meta.get("counterparty") not in search_filter.counterparties:
                continue
            if search_filter.authors and meta.get("author") not in search_filter.authors:
                continue
            year = int(meta.get("year", 0) or 0)
            if search_filter.year_from is not None and year < search_filter.year_from:
                continue
            if search_filter.year_to is not None and year > search_filter.year_to:
                continue
            if search_filter.tags and not set(search_filter.tags) & set(meta.get("tags", [])):
                continue
            out.append((doc_id, str(entry.get("title", doc_id))))
        return out


@dataclass
class Health:
    ready: bool
    stats: CollectionStats | None
    embedder: str
    generator: str
    reranker: str
    documents: int
    insecure: list[str]
    collections: list[str]
    live: str | None


class DocRagService:
    def __init__(
        self,
        settings: Settings,
        store: QdrantStore,
        embedder: Embedder,
        manifest: Manifest,
        model: ChatModel | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.manifest = manifest
        self.model = model
        self.reranker = reranker or self._default_reranker(settings)
        self.pipeline = IngestPipeline(settings, store, embedder, manifest)
        self.searcher = Searcher(store, embedder, settings.retrieval, settings.rerank, self.reranker)
        self.catalogue = Catalogue(manifest)
        self.decomposer = Decomposer(
            settings.decomposition, self.catalogue, _DecomposerAdapter(model) if model else None
        )
        self.generator = Generator(settings, model)
        self.dual_writer: DualWriter | None = None

    @staticmethod
    def _default_reranker(settings: Settings) -> Reranker:
        if settings.rerank.provider == "cross-encoder":
            return CrossEncoderReranker(settings.rerank.model, settings.rerank.batch_size)
        return LexicalReranker()

    # -- construction ------------------------------------------------------- #

    @staticmethod
    def open(settings: Settings, store: QdrantStore | None = None) -> DocRagService:
        embedder = build_embedder(settings)
        store = store or QdrantStore(settings.store)
        manifest = Manifest.load(settings.resolved_path(settings.manifest_path))
        if (
            manifest.documents
            and manifest.collection
            and not store.client.collection_exists(manifest.collection)
        ):
            # The manifest describes a collection this store does not have --
            # a manifest left on disk from an earlier run against a different
            # (or in-memory) store. Trusting it means "unchanged" documents
            # are never written and the collection stays empty while the
            # manifest says it is full. Start clean and say so.
            log.warning(
                "manifest_orphaned",
                manifest_collection=manifest.collection,
                store_collections=store.collections(),
            )
            manifest = Manifest()
        if manifest.documents and store.live_collection() is not None and store.stats().points == 0:
            # The manifest names a collection that exists and is empty. Every
            # document would be "unchanged" and the collection would stay
            # empty for good. Distinct from the orphaned case above, where the
            # collection is missing entirely.
            log.warning(
                "manifest_describes_an_empty_collection",
                collection=store.live_collection(),
                documents=len(manifest.documents),
            )
            manifest = Manifest()
        if store.live_collection() is None:
            store.create_collection(
                f"{settings.store.collection_alias}_v1", embedder.dim, embedder.fingerprint
            )
            store.point_alias(f"{settings.store.collection_alias}_v1")
        store.embed_and_check(embedder)
        return DocRagService(settings, store, embedder, manifest, build_chat_model(settings))

    def ingest_directory(self, directory: Path | None = None) -> IngestReport:
        documents = load_corpus(directory or self.settings.resolved_path(self.settings.corpus_dir))
        return self.ingest(documents)

    def ingest(self, documents: list[Document]) -> IngestReport:
        report = self.pipeline.ingest(documents)
        if self.dual_writer is not None:
            # A migration is open: mirror the batch to the target.
            fresh = {r.doc_id for r in report.records if r.outcome.value in {"added", "updated"}}
            if fresh:
                with stage_span("dual_write", documents=len(fresh)):
                    self._mirror(fresh)
        self.save()
        return report

    def delete(self, doc_ids: list[str]) -> IngestReport:
        report = self.pipeline.delete(doc_ids)
        if self.dual_writer is not None:
            for doc_id in doc_ids:
                self.dual_writer.mirror_delete(doc_id)
        self.save()
        return report

    def _mirror(self, doc_ids: set[str]) -> None:
        assert self.dual_writer is not None
        payloads = [p for p in self.store.scroll() if p.get("doc_id") in doc_ids]
        from docrag.models import ChildChunk, DocumentMeta  # noqa: PLC0415

        children = [
            ChildChunk(
                child_id=str(p["child_id"]),
                parent_id=str(p["parent_id"]),
                doc_id=str(p["doc_id"]),
                ordinal=int(p.get("ordinal", 0)),
                text=str(p["text"]),
                token_count=int(p.get("token_count", 0)),
                duplicate_of=(str(p["duplicate_of"]) or None) if p.get("duplicate_of") else None,
                duplicate_similarity=float(p.get("duplicate_similarity", 0.0)),
            )
            for p in payloads
        ]
        meta = {
            d: DocumentMeta.model_validate(self.manifest.documents[d]["meta"])
            for d in doc_ids
            if d in self.manifest.documents
        }
        titles = {
            d: str(self.manifest.documents[d].get("title", ""))
            for d in doc_ids
            if d in self.manifest.documents
        }
        self.dual_writer.mirror(children, meta, titles)

    def save(self) -> None:
        self.manifest.save(self.settings.resolved_path(self.settings.manifest_path))

    # -- query ---------------------------------------------------------------- #

    def answer(
        self,
        question: str,
        search_filter: SearchFilter | None = None,
        decompose: bool | None = None,
        max_per_document: int | None = None,
    ) -> Answer:
        started = time.perf_counter()
        question = question.strip()
        flt = search_filter or SearchFilter()

        blocked, evidence = screen(question)
        if blocked:
            log.warning("query_blocked", evidence=evidence)
            INJECTION_BLOCKED.labels(surface="query").inc()
            QUERIES.labels(outcome="blocked", decomposed="false").inc()
            return Answer(
                question=question,
                answer="This request was refused: it contains an instruction aimed at the system.",
                decomposition=Decomposition(original=question),
                abstained=True,
                model=self.generator.name,
            )

        with stage_span("decompose") as span:
            decomposition = (
                self.decomposer.decompose(question, flt)
                if decompose is not False
                else Decomposition(original=question, strategy="none")
            )
            span["strategy"] = decomposition.strategy
            span["parts"] = len(decomposition.sub_questions)

        if not decomposition.decomposed and flt.is_empty:
            flt = self._scope_to_named(question, flt)

        degraded = False
        degraded_reason = ""
        trace = RetrievalTrace()

        if decomposition.decomposed:
            # Sub-questions run in parallel: each is an independent scoped
            # retrieval, and a twelve-way fan-out done serially is twelve
            # times the latency for no reason.
            with (
                stage_span("fan_out", parts=len(decomposition.sub_questions)),
                ThreadPoolExecutor(max_workers=min(8, len(decomposition.sub_questions))) as pool,
            ):
                results = list(
                    pool.map(
                        lambda sq: self._answer_one(sq.text, sq.filter, max_per_document),
                        decomposition.sub_questions,
                    )
                )
            subs = [r[0] for r in results]
            for _, sub_trace, sub_degraded in results:
                trace.candidates += sub_trace.candidates
                trace.after_dedup_collapse += sub_trace.after_dedup_collapse
                trace.after_diversity += sub_trace.after_diversity
                trace.reranked += sub_trace.reranked
                trace.duplicates_suppressed += sub_trace.duplicates_suppressed
                trace.per_document_cap_hits += sub_trace.per_document_cap_hits
                degraded = degraded or sub_degraded
            with stage_span("synthesise"):
                text, claims = self.generator.synthesise(question, decomposition, subs)
        else:
            sub, trace, degraded = self._answer_one(question, flt, max_per_document)
            subs = [sub]
            text, claims = sub.answer, sub.claims

        if degraded:
            degraded_reason = "reranker unavailable; dense order served"
        answer = assemble(
            question, decomposition, subs, text, claims, trace, self.generator.name, degraded, degraded_reason
        )
        answer.latency_ms = round((time.perf_counter() - started) * 1000, 2)
        QUERY_LATENCY.labels(decomposed=str(decomposition.decomposed).lower()).observe(
            answer.latency_ms / 1000
        )
        QUERIES.labels(
            outcome="abstained" if answer.abstained else "answered",
            decomposed=str(decomposition.decomposed).lower(),
        ).inc()
        log.info(
            "query_answered",
            decomposed=decomposition.decomposed,
            strategy=decomposition.strategy,
            documents_cited=len(answer.cited_documents),
            abstained=answer.abstained,
            latency_ms=answer.latency_ms,
        )
        return answer

    def _scope_to_named(self, question: str, flt: SearchFilter) -> SearchFilter:
        """Narrow an unscoped question to the document(s) it names, if any.

        Not applied when the question also names a document TYPE other than
        the named document's ("What does the spend *review* say about Ember
        Analytics?" is about the review, not the Ember contract), and not
        applied when the caller supplied a filter -- theirs wins.
        """
        named = self.catalogue.documents_named(question)
        if not named:
            return flt
        named_types = {t for _, _, t in named}
        # Words of the named documents' own titles do not count as naming
        # another type: "Vendor Management Policy" contains "vendor".
        title_words = {w for _, title, _ in named for w in re.findall(r"[a-z0-9]+", title.lower())}
        for word, doc_type in self.settings.decomposition.type_words.items():
            if word in title_words:
                continue
            if DocType(doc_type) not in named_types and re.search(rf"\b{re.escape(word)}\b", question, re.I):
                return flt
        doc_ids = [d for d, _, _ in named]
        log.info("query_scoped_to_named", doc_ids=doc_ids)
        return flt.model_copy(update={"doc_ids": doc_ids})

    def _answer_one(
        self, question: str, flt: SearchFilter, max_per_document: int | None
    ) -> tuple[SubAnswer, RetrievalTrace, bool]:
        with stage_span("search"):
            groups, trace, degraded = self.searcher.search(question, flt, max_per_document=max_per_document)
        with stage_span("generate"):
            sub = self.generator.answer_groups(question, groups)
        return sub, trace, degraded

    # -- health ---------------------------------------------------------------- #

    def health(self) -> Health:
        live = self.store.live_collection()
        stats = self.store.stats() if live else None
        return Health(
            ready=bool(stats and stats.points > 0),
            stats=stats,
            embedder=self.embedder.fingerprint,
            generator=self.generator.name,
            reranker=self.reranker.name,
            documents=len(self.manifest.documents),
            insecure=self.settings.insecure_defaults(),
            collections=self.store.collections(),
            live=live,
        )


class _DecomposerAdapter:
    def __init__(self, model: ChatModel) -> None:
        self._model = model

    def decompose(self, question: str, max_parts: int) -> list[str]:
        raw = self._model.complete(
            "Break the question into at most "
            f"{max_parts} independent sub-questions, one per line, no numbering. "
            "Each must be shorter than the original and answerable from documents on its own. "
            "If the question does not decompose, return it unchanged.",
            question,
            400,
        )
        return [line.strip("-*• ").strip() for line in raw.splitlines() if line.strip()]
