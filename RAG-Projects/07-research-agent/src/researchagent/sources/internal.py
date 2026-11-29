"""Internal knowledge: RFCs, postmortems, the things that never got published.

Deliberately retrieved by a *different mechanism* from the other two. Web and
academic search are keyword systems over metadata, because that is what those
APIs are. An internal corpus is one an organisation has already embedded and
indexed in full, so this connector does dense retrieval over the whole document
and has no metadata-only stage to fall back on.

That asymmetry is the point of having three source kinds rather than one source
with a `kind` column. It shows up as behaviour: a sub-question whose wording
does not match any public paper's title still finds the internal postmortem
that discusses it, because the embedding sees the body.

The privilege comes with an obligation, and it is enforced here rather than
left to a convention: internal material is *not* public, so nothing from this
connector is ever given a resolvable external URL, and `docs/OPERATIONS.md`
section 5 covers the handling that follows from that when a report leaves the
building.
"""

from __future__ import annotations

import time

import numpy as np

from researchagent.embeddings.base import Embedder, cosine
from researchagent.embeddings.hashing import HashingEmbedder
from researchagent.models import Document, SearchHit, SourceKind, SourceRef
from researchagent.settings import Settings
from researchagent.sources.base import make_document
from researchagent.sources.web import entry_ref
from researchagent.telemetry import DOCUMENT_WORDS, SEARCH_SECONDS, SEARCHES

from researchagent.library.loader import LibraryEntry, cached_library  # isort: skip


class InternalSource:
    """Dense retrieval over the internal corpus."""

    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self._settings = settings
        self._embedder = embedder or HashingEmbedder(dim=settings.embedding_dim)
        directory = settings.resolved_path(settings.search.internal_dir or settings.search.library_dir)
        self._entries: list[LibraryEntry] = [e for e in cached_library(directory) if e.kind is SourceKind.INTERNAL]
        texts = [f"{e.title}\n{' '.join(e.topics)}\n{e.body}" for e in self._entries]
        self._matrix = self._embedder.encode(texts) if texts else np.zeros((0, self._embedder.dim), dtype=np.float32)

    @property
    def kind(self) -> SourceKind:
        return SourceKind.INTERNAL

    @property
    def name(self) -> str:
        return "internal"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        if not self._entries:
            return []
        started = time.monotonic()
        SEARCHES.labels(connector=self.name).inc()
        scores = cosine(self._embedder.encode([query]), self._matrix)[0]
        # Sorted by score then by key so ties are broken the same way twice.
        order = sorted(range(len(self._entries)), key=lambda i: (-float(scores[i]), self._entries[i].key))
        hits: list[SearchHit] = []
        for index in order[:limit]:
            score = float(scores[index])
            if score <= 0.0:
                continue
            entry = self._entries[index]
            ref = entry_ref(entry).model_copy(update={"url": f"internal://{entry.key}"})
            hits.append(SearchHit(source=ref, snippet=entry.snippet(), score=round(score, 4), query=query))
        SEARCH_SECONDS.labels(connector=self.name).observe(time.monotonic() - started)
        return hits

    def fetch(self, ref: SourceRef) -> Document | None:
        entry = next((e for e in self._entries if e.key == ref.key), None)
        if entry is None:
            return None
        document = make_document(ref, entry.body, sections=entry.sections, limit=self._settings.fetch.max_chars)
        DOCUMENT_WORDS.labels(kind=ref.kind.value).observe(document.words)
        return document
