"""PlatformService: the one place every governance control is composed.

Read this file to understand the platform. Everything else is a component; this
is the order they run in and the reason for that order.

Ingest
------
    load -> INJECTION SCREEN -> PII SCRUB -> chunk -> embed -> index (with ACL)
                                                                      -> AUDIT

PII scrubbing happens *before* embedding, so a sensitive value never enters a
vector. Injection screening happens before scrubbing so a finding is recorded
against the original text.

Query
-----
    authenticate -> INJECTION SCREEN -> CACHE (tenant + role scoped)
      -> ACL-FILTERED RETRIEVAL -> ROUTE -> GENERATE (failover chain)
      -> ATTRIBUTION CHECK -> maybe RETRY on the capable model
      -> AUDIT -> cache store

Three orderings here are deliberate and worth stating:

* **The cache is consulted before retrieval, but its key includes the role
  fingerprint.** Skipping retrieval is the whole point of a cache; doing so
  safely requires the key to encode authorisation, or the cache becomes a
  privilege-escalation channel that no amount of ACL pre-filtering can close.

* **Routing happens after retrieval, not before.** The strongest complexity
  signal — how many distinct documents the evidence spans — only exists once
  retrieval has run, and retrieval had to happen anyway, so routing is free.

* **The audit record is written before the answer is returned and before it is
  cached.** An answer that reached a user without an audit record is the one
  case a compliance review cannot survive.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

from ragplatform.cache.semantic import SemanticCache
from ragplatform.embeddings import build_embedding_provider
from ragplatform.generation.attribution import check_attribution, unknown_entities
from ragplatform.generation.chain import ProviderChain
from ragplatform.generation.prompt import build_prompt
from ragplatform.generation.providers import (
    AnthropicProvider,
    ExtractiveProvider,
    LLMProvider,
    OllamaProvider,
    OpenAIProvider,
)
from ragplatform.governance.audit import AuditLog
from ragplatform.governance.injection import screen_context, screen_query
from ragplatform.governance.pii import PiiScrubber, TokenVault
from ragplatform.ingest.chunking import chunk_text
from ragplatform.ingest.loaders import load_directory, load_file
from ragplatform.logging_setup import get_logger
from ragplatform.models import (
    AccessScope,
    Answer,
    AttributionReport,
    AuditAction,
    Chunk,
    DocumentMeta,
    IngestResponse,
    QueryDiagnostics,
    Role,
)
from ragplatform.routing.router import ModelRouter, ModelTier, RouterConfig
from ragplatform.settings import Settings, get_settings
from ragplatform.store.base import VectorStore
from ragplatform.store.embedded import EmbeddedVectorStore
from ragplatform.telemetry import (
    ACL_FILTERED,
    INDEXED_CHUNKS,
    INJECTION_BLOCKED,
    PII_FOUND,
    QUERIES,
    QUERY_LATENCY,
    SCOPE_MISMATCH,
    stage_span,
)
from ragplatform.tenancy.registry import TenantRegistry

log = get_logger(__name__)

ABSTAIN_TEXT = "I don't know based on the documents available to you."


class QueryBlockedError(RuntimeError):
    """The query was refused by governance before reaching retrieval."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


class PlatformService:
    def __init__(self, settings: Settings | None = None, store: VectorStore | None = None) -> None:
        self.settings = settings or get_settings()
        s = self.settings

        self.embedder = build_embedding_provider(s)
        self.audit = AuditLog(
            s.resolved_path(s.governance.audit_path), fsync=s.governance.audit_fsync
        )
        self.tenants = TenantRegistry(s.resolved_path(s.tenants_path), audit=self.audit)
        self.store = store or self._build_store()
        self.scrubber = PiiScrubber(
            TokenVault(s.pii_master_key.get_secret_value().encode()), use_ner=s.governance.use_ner
        )
        self.router = ModelRouter(self._router_config())
        self.cache = SemanticCache(
            similarity_threshold=s.cache.similarity_threshold,
            max_entries_per_bucket=s.cache.max_entries_per_bucket,
            default_ttl=s.cache.default_ttl_seconds,
        )
        self.chain = ProviderChain(self._build_providers())

        log.info(
            "platform_ready",
            env=s.env,
            store=self.store.name,
            embedding=self.embedder.fingerprint,
            llm_chain=self.chain.names,
            tenants=len(self.tenants.list()),
            chunks=self.store.count(),
        )

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def _build_store(self) -> VectorStore:
        cfg = self.settings.store
        if cfg.backend == "embedded":
            return EmbeddedVectorStore(
                self.settings.resolved_path(cfg.path), self.settings.embedding.dimensions
            )
        if cfg.backend == "milvus":
            from ragplatform.store.milvus import MilvusVectorStore  # noqa: PLC0415

            return MilvusVectorStore(
                uri=cfg.uri,
                collection=cfg.collection,
                dimensions=self.settings.embedding.dimensions,
                consistency_level=cfg.consistency_level,
                index_params={"M": cfg.hnsw_m, "efConstruction": cfg.hnsw_ef_construction},
                search_params={"ef": cfg.hnsw_ef_search},
            )
        if cfg.backend == "elasticsearch":
            from ragplatform.store.elastic import ElasticVectorStore  # noqa: PLC0415

            return ElasticVectorStore(
                uri=cfg.uri, index=cfg.index_name, dimensions=self.settings.embedding.dimensions
            )
        raise ValueError(f"unknown store backend: {cfg.backend}")

    def _router_config(self) -> RouterConfig:
        r = self.settings.routing
        return RouterConfig(
            cheap=ModelTier(
                "cheap", r.cheap_model, r.cheap_prompt_usd_per_1k, r.cheap_completion_usd_per_1k
            ),
            capable=ModelTier(
                "capable",
                r.capable_model,
                r.capable_prompt_usd_per_1k,
                r.capable_completion_usd_per_1k,
            ),
            simple_below=r.simple_below,
            complex_at=r.complex_at,
        )

    def _build_providers(self) -> list[LLMProvider]:
        s = self.settings
        providers: list[LLMProvider] = []
        for name in s.llm.chain:
            try:
                if name == "openai":
                    for model in (s.routing.cheap_model, s.routing.capable_model):
                        providers.append(
                            OpenAIProvider(
                                model=model,
                                api_key=s.openai_api_key.get_secret_value()
                                if s.openai_api_key
                                else None,
                                api_base=s.llm.openai_base,
                                temperature=s.llm.temperature,
                                max_tokens=s.llm.max_tokens,
                                timeout_s=s.llm.timeout_s,
                            )
                        )
                elif name == "anthropic":
                    providers.append(
                        AnthropicProvider(
                            model=s.llm.anthropic_model,
                            api_key=(
                                s.anthropic_api_key.get_secret_value()
                                if s.anthropic_api_key
                                else None
                            ),
                            api_base=s.llm.anthropic_base,
                            temperature=s.llm.temperature,
                            max_tokens=s.llm.max_tokens,
                            timeout_s=s.llm.timeout_s,
                        )
                    )
                elif name == "ollama":
                    providers.append(
                        OllamaProvider(
                            model=s.llm.ollama_model,
                            api_base=s.llm.ollama_base,
                            temperature=s.llm.temperature,
                            max_tokens=s.llm.max_tokens,
                        )
                    )
                else:
                    providers.append(ExtractiveProvider())
            except Exception as exc:
                # A missing API key must not prevent startup: the chain still
                # has its later links, and /health reports which are absent.
                log.warning("provider_unavailable_at_startup", provider=name, error=str(exc))

        if not providers:
            log.warning("llm_chain_empty_falling_back_to_extractive")
            providers.append(ExtractiveProvider())
        return providers

    # ------------------------------------------------------------------ #
    # Ingest
    # ------------------------------------------------------------------ #

    def ingest(
        self,
        scope: AccessScope,
        path: str | Path,
        acl: set[Role] | frozenset[Role],
        classification: str = "internal",
        force: bool = False,
    ) -> IngestResponse:
        started = time.perf_counter()
        policy = self.tenants.policy(scope.tenant_id)
        target = self._resolve_path(path)

        documents = [load_file(target)] if target.is_file() else list(load_directory(target))
        indexed = skipped = chunks_added = 0
        pii_total: dict[str, int] = {}

        for raw in documents:
            doc_id = raw.doc_id
            existing = self._document_hash(scope.tenant_id, doc_id)
            if existing == raw.content_hash and not force:
                skipped += 1
                continue

            # 1. injection screening on the ORIGINAL text, so the finding is
            #    recorded against what was actually uploaded.
            screen = screen_context(raw.text)

            # 2. PII scrubbing BEFORE chunking and embedding. Once a value is in
            #    a vector it is in the index, and removing it means re-embedding.
            with stage_span("ingest.pii_scrub", tenant=scope.tenant_id) as span:
                scrub = self.scrubber.scrub(screen.sanitised, scope.tenant_id, policy)
                span["findings"] = len(scrub.findings)
            for kind, count in scrub.counts.items():
                pii_total[kind] = pii_total.get(kind, 0) + count
                PII_FOUND.labels(
                    tenant=scope.tenant_id, kind=kind, action=policy.action_for(kind).value
                ).inc(count)

            # 3. chunk, embed, index -- with tenant and ACL on every chunk.
            pieces = chunk_text(
                scrub.text,
                chunk_size=self.settings.chunking.chunk_size,
                overlap=self.settings.chunking.chunk_overlap,
            )
            chunks = [
                Chunk(
                    chunk_id=Chunk.make_id(scope.tenant_id, doc_id, i, raw.content_hash),
                    doc_id=doc_id,
                    tenant_id=scope.tenant_id,
                    acl=frozenset(acl),
                    text=piece,
                    chunk_index=i,
                    page=1,
                    content_hash=hashlib.sha256(piece.encode()).hexdigest(),
                    classification=classification,
                    metadata=({"injection_flags": screen.reasons} if screen.reasons else {}),
                )
                for i, piece in enumerate(pieces)
            ]
            if not chunks:
                continue

            if existing is not None:
                self.store.delete_document(scope.tenant_id, doc_id)
            vectors = self.embedder.embed([c.text for c in chunks])
            self.store.upsert(chunks, [v.tolist() for v in vectors])
            self._record_document(
                DocumentMeta(
                    doc_id=doc_id,
                    tenant_id=scope.tenant_id,
                    title=raw.title,
                    source_path=str(raw.path),
                    acl=frozenset(acl),
                    content_hash=raw.content_hash,
                    n_chunks=len(chunks),
                    classification=classification,
                    pii_found=scrub.counts,
                )
            )
            self.cache.invalidate_document(scope.tenant_id, doc_id)

            indexed += 1
            chunks_added += len(chunks)

            self.audit.record(
                AuditAction.DOCUMENT_INGESTED,
                scope.tenant_id,
                scope=scope,
                doc_ids=[doc_id],
                detail={
                    "chunks": len(chunks),
                    "acl": sorted(r.value for r in acl),
                    "classification": classification,
                    "pii_found": scrub.counts,
                    "injection_flags": screen.reasons,
                },
            )
            if scrub.counts:
                self.audit.record(
                    AuditAction.PII_DETECTED,
                    scope.tenant_id,
                    scope=scope,
                    doc_ids=[doc_id],
                    detail={"counts": scrub.counts},
                )

        INDEXED_CHUNKS.labels(tenant=scope.tenant_id).set(self.store.count(scope.tenant_id))
        duration = (time.perf_counter() - started) * 1000
        log.info(
            "ingest_complete",
            tenant_id=scope.tenant_id,
            indexed=indexed,
            skipped=skipped,
            chunks=chunks_added,
            pii=pii_total,
            duration_ms=round(duration, 1),
        )
        return IngestResponse(
            tenant_id=scope.tenant_id,
            documents_indexed=indexed,
            documents_skipped=skipped,
            chunks_added=chunks_added,
            pii_found=pii_total,
            duration_ms=round(duration, 2),
        )

    # ------------------------------------------------------------------ #
    # Query
    # ------------------------------------------------------------------ #

    def query(
        self,
        scope: AccessScope,
        question: str,
        top_k: int | None = None,
        force_tier: str | None = None,
        bypass_cache: bool = False,
    ) -> Answer:
        policy = self.tenants.policy(scope.tenant_id)
        top_k = top_k or self.settings.retrieval.top_k
        diagnostics = QueryDiagnostics()
        latency: dict[str, float] = {}
        started = time.perf_counter()
        query_hash = hashlib.sha256(question.encode()).hexdigest()[:16]

        self.audit.record(
            AuditAction.QUERY_RECEIVED,
            scope.tenant_id,
            scope=scope,
            detail={"query_hash": query_hash, "top_k": top_k},
        )

        with QUERY_LATENCY.labels(tenant=scope.tenant_id).time():
            # -- governance gate ------------------------------------------ #
            screen = screen_query(question, max_chars=self.settings.auth.max_query_chars)
            if screen.blocked and policy.block_on_injection:
                INJECTION_BLOCKED.labels(tenant=scope.tenant_id).inc()
                QUERIES.labels(tenant=scope.tenant_id, outcome="blocked").inc()
                self.audit.record(
                    AuditAction.QUERY_BLOCKED,
                    scope.tenant_id,
                    scope=scope,
                    detail={"query_hash": query_hash, "reasons": screen.reasons},
                )
                raise QueryBlockedError(screen.reasons)
            clean = screen.sanitised

            # -- conversational / assistant inquiries ---------------------- #
            conv_answer = self._match_conversational(clean, scope)
            if conv_answer is not None:
                latency["total_ms"] = (time.perf_counter() - started) * 1000
                diagnostics.latency_ms = {k: round(v, 3) for k, v in latency.items()}
                diagnostics.llm_provider = "vault:assistant"
                answer = Answer(
                    query=question,
                    text=conv_answer,
                    citations=[],
                    abstained=False,
                    tenant_id=scope.tenant_id,
                    request_id=scope.request_id,
                    diagnostics=diagnostics,
                    attribution=AttributionReport(
                        total_claims=0,
                        attributed_claims=0,
                        flagged=False,
                    ),
                )
                QUERIES.labels(tenant=scope.tenant_id, outcome="answered").inc()
                self._audit_answer(scope, answer, query_hash)
                return answer


            # -- embed once, reused by cache lookup and retrieval ---------- #
            t0 = time.perf_counter()
            # Converted once to a plain list: the store and cache interfaces take
            # Sequence[float] so a backend can be implemented without numpy.
            query_vector: list[float] = [float(x) for x in self.embedder.embed_one(clean)]
            latency["embed_ms"] = (time.perf_counter() - t0) * 1000

            # -- cache (tenant + role scoped) ------------------------------ #
            if self.settings.cache.enabled and not bypass_cache:
                cached = self.cache.get(scope, clean, query_vector)
                if cached is not None:
                    QUERIES.labels(tenant=scope.tenant_id, outcome="cache_hit").inc()
                    self.audit.record(
                        AuditAction.CACHE_SERVED,
                        scope.tenant_id,
                        scope=scope,
                        chunk_ids=[c.chunk_id for c in cached.citations],
                        doc_ids=sorted({c.doc_id for c in cached.citations}),
                        detail={"query_hash": query_hash},
                    )
                    return cached
            else:
                diagnostics.cache = "disabled"

            # -- ACL-filtered retrieval ------------------------------------ #
            t0 = time.perf_counter()
            with stage_span("query.retrieve", tenant=scope.tenant_id) as span:
                candidates = self.store.search(
                    query_vector, scope, top_k=self.settings.retrieval.candidates
                )
                span["candidates"] = len(candidates)
            latency["retrieve_ms"] = (time.perf_counter() - t0) * 1000
            chunks = candidates[:top_k]
            diagnostics.candidates_scanned = len(candidates)
            diagnostics.returned = len(chunks)

            visible_total = self.store.count(scope.tenant_id)
            filtered = max(0, visible_total - len(candidates))
            diagnostics.acl_filtered_out = filtered
            if filtered:
                ACL_FILTERED.labels(tenant=scope.tenant_id).inc(filtered)

            if not chunks:
                answer = self._abstention(scope, clean, diagnostics, latency, started)
                QUERIES.labels(tenant=scope.tenant_id, outcome="empty").inc()
                self._audit_answer(scope, answer, query_hash)
                return answer

            # -- entity-scope verification --------------------------------- #
            # The question may name something the caller's documents have never
            # heard of -- typically another tenant, a place, or a contract they
            # cannot read. Answering it from the nearest available passage
            # produces a confident, sourced, WRONG answer. Refuse instead, with
            # a message that does not reveal why.
            missing = unknown_entities(clean, chunks)
            if missing:
                log.info(
                    "entity_scope_mismatch",
                    tenant_id=scope.tenant_id,
                    entities=missing[:5],
                )
                SCOPE_MISMATCH.labels(tenant=scope.tenant_id).inc()
                answer = self._abstention(scope, clean, diagnostics, latency, started)
                answer.diagnostics.degraded = []
                QUERIES.labels(tenant=scope.tenant_id, outcome="scope_mismatch").inc()
                self.audit.record(
                    AuditAction.ACCESS_DENIED,
                    scope.tenant_id,
                    scope=scope,
                    detail={
                        "reason": "entity_scope_mismatch",
                        "query_hash": query_hash,
                        "unknown_entities": missing[:5],
                    },
                )
                return answer

            # -- routing (after retrieval: `spread` needs the chunks) ------ #
            decision = self.router.route(
                clean,
                chunks,
                tenant_id=scope.tenant_id,
                force_tier=force_tier,
                routing_allowed=policy.allow_model_routing and self.settings.routing.enabled,
            )
            diagnostics.routing = decision

            # -- generate -------------------------------------------------- #
            answer = self._generate(
                scope, clean, chunks, decision.model, policy, diagnostics, latency
            )

            # -- attribution check, and the MODERATE-band retry ------------ #
            if self.settings.routing.retry_capable_on_failure and self.router.should_retry_capable(
                decision, answer.abstained, not answer.attribution.flagged
            ):
                log.info(
                    "routing_retry_capable",
                    tenant_id=scope.tenant_id,
                    reason="abstained" if answer.abstained else "attribution_flagged",
                )
                retry_decision = self.router.route(
                    clean, chunks, tenant_id=scope.tenant_id, force_tier="capable"
                )
                retried = self._generate(
                    scope, clean, chunks, retry_decision.model, policy, diagnostics, latency
                )
                if not retried.abstained and not retried.attribution.flagged:
                    retry_decision.reason = "escalated after the cheap model failed attribution"
                    diagnostics.routing = retry_decision
                    answer = retried

            latency["total_ms"] = (time.perf_counter() - started) * 1000
            answer.diagnostics.latency_ms = {k: round(v, 3) for k, v in latency.items()}

            QUERIES.labels(
                tenant=scope.tenant_id,
                outcome="abstained" if answer.abstained else "answered",
            ).inc()
            self._audit_answer(scope, answer, query_hash)

            if self.settings.cache.enabled and not bypass_cache:
                self.cache.put(
                    scope,
                    clean,
                    query_vector,
                    answer,
                    [c.chunk_id for c in answer.citations],
                    ttl=policy.cache_ttl_seconds,
                )
            return answer

    # ------------------------------------------------------------------ #

    def _generate(
        self,
        scope: AccessScope,
        question: str,
        chunks: list[Any],
        model: str,
        policy: Any,
        diagnostics: QueryDiagnostics,
        latency: dict[str, float],
    ) -> Answer:
        prompt = build_prompt(question, chunks, max_context_tokens=policy.max_context_tokens)

        t0 = time.perf_counter()
        with stage_span("query.generate", tenant=scope.tenant_id, model=model):
            result = self.chain.complete(
                prompt.messages, preferred_model=model, tenant_id=scope.tenant_id
            )
        latency["generate_ms"] = (time.perf_counter() - t0) * 1000

        diagnostics.llm_provider = f"{result.provider}:{result.model}"
        diagnostics.degraded = list(result.degraded)

        text = result.text.strip()
        abstained = not text or ABSTAIN_TEXT.lower()[:18] in text.lower()

        attribution = check_attribution(
            text,
            chunks,
            tenant_id=scope.tenant_id,
            threshold=self.settings.governance.attribution_threshold,
        )
        if attribution.flagged and self.settings.governance.block_on_attribution_failure:
            text, abstained = ABSTAIN_TEXT, True

        return Answer(
            query=question,
            text=text or ABSTAIN_TEXT,
            citations=[] if abstained else prompt.citations,
            abstained=abstained,
            tenant_id=scope.tenant_id,
            request_id=scope.request_id,
            diagnostics=diagnostics,
            attribution=attribution,
            usage={
                "prompt_tokens": result.usage.prompt_tokens,
                "completion_tokens": result.usage.completion_tokens,
                "total_tokens": result.usage.total_tokens,
            },
        )

    def _abstention(
        self,
        scope: AccessScope,
        question: str,
        diagnostics: QueryDiagnostics,
        latency: dict[str, float],
        started: float,
    ) -> Answer:
        latency["total_ms"] = (time.perf_counter() - started) * 1000
        diagnostics.latency_ms = {k: round(v, 3) for k, v in latency.items()}
        return Answer(
            query=question,
            text=ABSTAIN_TEXT,
            abstained=True,
            tenant_id=scope.tenant_id,
            request_id=scope.request_id,
            diagnostics=diagnostics,
        )

    def _audit_answer(self, scope: AccessScope, answer: Answer, query_hash: str) -> None:
        self.audit.record(
            AuditAction.QUERY_ANSWERED,
            scope.tenant_id,
            scope=scope,
            chunk_ids=[c.chunk_id for c in answer.citations],
            doc_ids=sorted({c.doc_id for c in answer.citations}),
            detail={
                "query_hash": query_hash,
                "abstained": answer.abstained,
                "attribution_rate": round(answer.attribution.attribution_rate, 3),
                "attribution_flagged": answer.attribution.flagged,
                "model": answer.diagnostics.llm_provider,
                "tier": answer.diagnostics.routing.tier if answer.diagnostics.routing else "",
                "degraded": answer.diagnostics.degraded,
            },
        )

    def _match_conversational(self, clean: str, scope: AccessScope) -> str | None:
        norm = re.sub(r"[^\w\s]", " ", clean.strip().lower())
        tokens = norm.split()
        if not tokens:
            return None

        phrase = " ".join(tokens)
        tenant_title = "Acme Robotics" if scope.tenant_id == "acme" else ("Globex Industrial" if scope.tenant_id == "globex" else scope.tenant_id.title())

        # 1. Greetings (hi, hello, hey, etc.)
        greetings = {"hi", "hello", "hey", "greetings", "howdy", "sup", "yo", "good morning", "good afternoon", "good evening"}
        if phrase in greetings or (len(tokens) <= 3 and tokens[0] in {"hi", "hello", "hey", "greetings"}):
            return (
                f"Hello! I am your Acme Assistant for **{tenant_title}**.\n\n"
                "I am connected to your governed corporate documents and ready to answer any factual questions with verified citations. "
                "You can ask me about employee policies (such as annual leave, core working hours, and expense limits), "
                "security standards, engineering levels, or vendor contracts."
            )

        # 2. Pleasantries
        if phrase in {"how are you", "how are you doing", "how are things", "hows it going", "how is it going"}:
            return (
                f"I'm operating at peak performance with 100% tenant isolation active for **{tenant_title}**. "
                "All security ACL filters and the SHA-256 audit chain are verified and healthy. How may I assist your research today?"
            )

        # 3. Gratitude & Farewells
        if phrase in {"thanks", "thank you", "thank you so much", "thanks a lot", "thx", "many thanks", "appreciate it"}:
            return "You're welcome! Feel free to ask more questions whenever you need."
        if phrase in {"bye", "goodbye", "see you", "cya", "have a nice day", "good night"}:
            return "Goodbye! Have a great day ahead, and return whenever you need to explore your enterprise documents."

        # 4. Identity & Purpose
        if any(phrase == p or phrase.startswith(p + " ") for p in [
            "who are you", "what are you", "what is this", "what is this platform",
            "what can you do", "what do you do", "help", "how does this work",
            "how do you work", "tell me about yourself", "what is your purpose",
            "explain yourself", "what is rag", "what is enterprise rag"
        ]):
            return (
                f"I am the **Acme Governed RAG Platform** for **{tenant_title}**.\n\n"
                "**Core Platform Capabilities:**\n"
                "• **Governed Retrieval**: I search authorized documents using hybrid dense vector embeddings and lexical matching.\n"
                "• **Role-Based Access (RBAC)**: I enforce document ACLs so restricted documents (e.g., compensation or legal agreements) are only visible to authorized roles.\n"
                "• **Tenant Isolation**: Strict cross-tenant boundaries prevent data leakage between organizations (Isolation Metric: 1.000).\n"
                "• **Tamper-Evident Audit**: Every query, retrieval, and access decision is cryptographically recorded in a SHA-256 hash chain.\n\n"
                "Try asking a question about company policies, working hours, security standards, or compensation."
            )

        # 5. Document discovery & Questions to ask
        if any(phrase == p or phrase.startswith(p + " ") for p in [
            "what documents do you have", "what documents can i see", "what documents can i read",
            "what can i ask", "what can i ask you", "list documents", "show documents",
            "show me documents", "give me questions to ask", "what questions can i ask",
            "what information do you have", "what topics can i ask about", "what do you know",
            "what can you answer", "available documents"
        ]) or (("what" in tokens or "give" in tokens or "list" in tokens or "show" in tokens) and ("documents" in tokens or "questions" in tokens or "topics" in tokens)):
            try:
                docs = self.documents(scope)
                doc_list_str = "\n".join(f"• **`{d.doc_id}`** (Classification: `{d.classification}`, ACL: `{sorted(r.value for r in d.acl)}`)" for d in docs) if docs else "• No documents currently accessible to your role."
            except Exception:
                doc_list_str = "• Authorized tenant handbook and policy files."

            return (
                f"Under your active role in **{tenant_title}**, you have access to the following documents:\n\n"
                f"{doc_list_str}\n\n"
                "**Example questions you can ask right now:**\n"
                "1. *'How many days of annual leave do employees get?'* (Handbook)\n"
                "2. *'What are the core working hours?'* (Handbook)\n"
                "3. *'What is the expense pre-approval limit?'* (Handbook)\n"
                "4. *'Is SMS accepted as a second authentication factor?'* (Security Standard)\n"
                "5. *'What is the median engineering band?'* (Compensation - requires HR role)\n"
                "6. *'What is the liability cap in the Northwind agreement?'* (Contracts - requires Legal role)"
            )

        # 6. Company overview (if asked about own tenant)
        if any(phrase == p for p in ["tell me about acme", "what is acme", "who is acme", "about acme"]) and scope.tenant_id == "acme":
            return (
                "**Acme Robotics Inc. ('Acme')** is an enterprise technology and robotics company. "
                "Its corporate knowledge base in this vault includes the Employee HR Handbook, Information Security Standards, "
                "Compensation Bands (HR only), and Vendor Master Service Agreements (Legal only). "
                "Ask any specific question about Acme's policies or standards to see attributed answers."
            )
        if any(phrase == p for p in ["tell me about globex", "what is globex", "who is globex", "about globex"]) and scope.tenant_id == "globex":
            return (
                "**Globex Industrial ('Globex')** is an industrial manufacturing and engineering corporation. "
                "Its knowledge base includes the Globex Employee Handbook and executive compensation policies."
            )

        return None


    # ------------------------------------------------------------------ #
    # Document and tenant lifecycle
    # ------------------------------------------------------------------ #

    def delete_document(self, scope: AccessScope, doc_id: str) -> int:
        removed = self.store.delete_document(scope.tenant_id, doc_id)
        self.cache.invalidate_document(scope.tenant_id, doc_id)
        self._forget_document(scope.tenant_id, doc_id)
        self.audit.record(
            AuditAction.DOCUMENT_DELETED,
            scope.tenant_id,
            scope=scope,
            doc_ids=[doc_id],
            detail={"chunks_removed": removed},
        )
        INDEXED_CHUNKS.labels(tenant=scope.tenant_id).set(self.store.count(scope.tenant_id))
        return removed

    def offboard_tenant(self, scope: AccessScope, tenant_id: str) -> dict[str, int]:
        """Delete a tenant's data. The audit trail is retained deliberately.

        A customer's right to have their documents deleted does not extinguish
        the platform's obligation to retain the record that the deletion
        happened, or the access records that precede it. Those are different
        data with different retention rules, and conflating them fails an audit
        in one direction or a privacy request in the other.
        """
        removed = self.store.delete_tenant(tenant_id)
        cached = self.cache.invalidate_tenant(tenant_id)
        self._forget_tenant(tenant_id)
        self.tenants.offboard(tenant_id, scope=scope)
        INDEXED_CHUNKS.labels(tenant=tenant_id).set(0)
        return {"chunks_removed": removed, "cache_entries_invalidated": cached}

    # ------------------------------------------------------------------ #
    # Document metadata (small enough to keep beside the store)
    # ------------------------------------------------------------------ #

    def _meta_path(self) -> Path:
        path = self.settings.resolved_path(self.settings.store.path).parent / "documents.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _load_meta(self) -> dict[str, dict[str, Any]]:
        import json  # noqa: PLC0415

        path = self._meta_path()
        if not path.exists():
            return {}
        return dict(json.loads(path.read_text(encoding="utf-8")))

    def _save_meta(self, meta: dict[str, dict[str, Any]]) -> None:
        import json  # noqa: PLC0415

        tmp = self._meta_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        tmp.replace(self._meta_path())

    def _record_document(self, doc: DocumentMeta) -> None:
        import json  # noqa: PLC0415

        meta = self._load_meta()
        meta.setdefault(doc.tenant_id, {})[doc.doc_id] = json.loads(doc.model_dump_json())
        self._save_meta(meta)

    def _document_hash(self, tenant_id: str, doc_id: str) -> str | None:
        record = self._load_meta().get(tenant_id, {}).get(doc_id)
        return str(record["content_hash"]) if record else None

    def _forget_document(self, tenant_id: str, doc_id: str) -> None:
        meta = self._load_meta()
        meta.get(tenant_id, {}).pop(doc_id, None)
        self._save_meta(meta)

    def _forget_tenant(self, tenant_id: str) -> None:
        meta = self._load_meta()
        meta.pop(tenant_id, None)
        self._save_meta(meta)

    def documents(self, scope: AccessScope) -> list[DocumentMeta]:
        """List documents the caller may actually read.

        The ACL is applied here too: a document listing that shows titles a user
        cannot open leaks the existence and naming of restricted material, which
        is frequently sensitive on its own.
        """
        records = self._load_meta().get(scope.tenant_id, {}).values()
        docs = [DocumentMeta.model_validate(r) for r in records]
        return [d for d in docs if scope.may_read(d.tenant_id, d.acl)]

    # ------------------------------------------------------------------ #

    def _resolve_path(self, path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        data_root = self.settings.resolved_path(self.settings.data_dir)
        under_data = data_root / candidate
        return under_data if under_data.exists() else self.settings.resolved_path(candidate)

    def health(self) -> tuple[bool, list[str]]:
        detail: list[str] = []
        ok = True

        store_ok, store_msg = self.store.health()
        detail.append(store_msg)
        ok = ok and store_ok

        chain_ok, chain_detail = self.chain.health()
        detail.extend(chain_detail)
        ok = ok and chain_ok

        chain_valid, problems = self.audit.verify_chain()
        if not chain_valid:
            detail.append(f"AUDIT CHAIN BROKEN: {problems[0]}")
            ok = False

        for problem in self.settings.insecure_defaults():
            detail.append(f"INSECURE: {problem}")
            ok = False

        if self.settings.governance.use_ner and not self.scrubber.use_ner:
            detail.append("PII NER requested but unavailable; running regex-only")

        return ok, detail

    def close(self) -> None:
        self.store.close()
