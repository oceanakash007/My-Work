"""The open web: a committed library offline, Tavily online.

Both implementations satisfy the same two-call protocol, and the offline one is
not a stub. It ranks with BM25 over metadata, returns snippets rather than
bodies from `search`, and makes `fetch` a distinct step that returns the full
document — so the code path the online connector takes is the code path the
tests, the quickstart and the eval take.
"""

from __future__ import annotations

import time
from typing import Any

from researchagent.library.loader import LibraryEntry, cached_library
from researchagent.models import Document, SearchHit, SourceKind, SourceRef
from researchagent.settings import Settings
from researchagent.sources.base import Bm25Index, make_document
from researchagent.sources.fetch import Fetcher, FetchError
from researchagent.telemetry import DOCUMENT_WORDS, SEARCH_SECONDS, SEARCHES


def entry_ref(entry: LibraryEntry) -> SourceRef:
    """A citable reference for a library entry, before a label is allocated."""
    return SourceRef(
        source_id=entry.key,
        key=entry.key,
        kind=entry.kind,
        title=entry.title,
        url=entry.url,
        authors=entry.authors,
        venue=entry.venue,
        published=entry.published,
        doi=entry.doi,
        arxiv_id=entry.arxiv_id,
    )


class LibrarySource:
    """Offline connector over the committed corpus.

    Shared by all three source kinds: what differs between them is *which*
    entries they serve and how they rank, not how a document is read.
    """

    def __init__(self, settings: Settings, kind: SourceKind, serves: set[SourceKind] | None = None) -> None:
        self._settings = settings
        self._kind = kind
        self._serves = serves or {kind}
        directory = settings.resolved_path(settings.search.library_dir)
        self._entries = {e.key: e for e in cached_library(directory) if e.kind in self._serves}
        self._index = Bm25Index({key: e.searchable for key, e in self._entries.items()})

    @property
    def kind(self) -> SourceKind:
        return self._kind

    @property
    def name(self) -> str:
        return f"library:{self._kind.value}"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        started = time.monotonic()
        SEARCHES.labels(connector=self.name).inc()
        hits = [
            SearchHit(
                source=entry_ref(self._entries[key]),
                snippet=self._entries[key].snippet(),
                score=round(score, 4),
                query=query,
            )
            for key, score in self._index.rank(query, limit)
        ]
        SEARCH_SECONDS.labels(connector=self.name).observe(time.monotonic() - started)
        return hits

    def fetch(self, ref: SourceRef) -> Document | None:
        entry = self._entries.get(ref.key)
        if entry is None:
            return None
        document = make_document(ref, entry.body, sections=entry.sections, limit=self._settings.fetch.max_chars)
        DOCUMENT_WORDS.labels(kind=ref.kind.value).observe(document.words)
        return document


class TavilyWebSource:
    """Live web search through Tavily, reading each result properly.

    Tavily returns a `content` field per result, and the temptation is to use
    it: it is free, it is already there, and it makes the agent look like it
    works. It is a snippet. This connector throws it away except as the
    search-stage preview and fetches the page, because a report built from
    search-result previews is the failure this repository exists to avoid.
    """

    ENDPOINT = "https://api.tavily.com/search"

    def __init__(self, settings: Settings, fetcher: Fetcher, client: Any = None) -> None:
        self._settings = settings
        self._fetcher = fetcher
        key = settings.tavily_api_key
        if key is None:
            raise RuntimeError("search.web_provider=tavily requires RA_TAVILY_API_KEY")
        self._key = key.get_secret_value()
        if client is None:
            import httpx  # noqa: PLC0415 - only on the live path

            client = httpx.Client(timeout=settings.search.timeout_seconds)
        self._client = client

    @property
    def kind(self) -> SourceKind:
        return SourceKind.WEB

    @property
    def name(self) -> str:
        return "tavily"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        started = time.monotonic()
        SEARCHES.labels(connector=self.name).inc()
        response = self._client.post(
            self.ENDPOINT,
            json={"api_key": self._key, "query": query, "max_results": limit, "search_depth": "advanced"},
        )
        response.raise_for_status()
        payload = response.json()
        hits: list[SearchHit] = []
        for item in payload.get("results", [])[:limit]:
            url = str(item.get("url", ""))
            if not url:
                continue
            hits.append(
                SearchHit(
                    source=SourceRef(
                        source_id=url,
                        key=url,
                        kind=SourceKind.WEB,
                        title=str(item.get("title") or url),
                        url=url,
                        published=str(item.get("published_date") or ""),
                    ),
                    snippet=str(item.get("content", ""))[:240],
                    score=float(item.get("score", 0.0)),
                    query=query,
                )
            )
        SEARCH_SECONDS.labels(connector=self.name).observe(time.monotonic() - started)
        return hits

    def fetch(self, ref: SourceRef) -> Document | None:
        try:
            extracted = self._fetcher.fetch(ref.url, connector=self.name)
        except FetchError:
            return None
        enriched = ref.model_copy(update={"title": ref.title or extracted.title or ref.url})
        document = make_document(
            enriched,
            extracted.text,
            sections=extracted.sections,
            note=extracted.note,
            limit=self._settings.fetch.max_chars,
        )
        DOCUMENT_WORDS.labels(kind=ref.kind.value).observe(document.words)
        return document
