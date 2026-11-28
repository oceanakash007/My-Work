"""The literature: the committed library offline, arXiv online.

The arXiv connector fetches the **PDF**, not the abstract page. That is the
whole reason this source kind is separate rather than "the web with a filter":
an abstract is a claim about a paper, the paper is the evidence, and a research
agent that cites abstracts is one that cannot tell you what the experiment
actually measured. It is also the connector that exercises the PDF extraction
path end to end, which is otherwise dead code until it fails in production.
"""

from __future__ import annotations

import re
import time
from typing import Any
from xml.etree import ElementTree

from researchagent.models import Document, SearchHit, SourceKind, SourceRef
from researchagent.settings import Settings
from researchagent.sources.base import make_document
from researchagent.sources.fetch import Fetcher, FetchError
from researchagent.telemetry import DOCUMENT_WORDS, SEARCH_SECONDS, SEARCHES

ATOM = "{http://www.w3.org/2005/Atom}"
_VERSION = re.compile(r"v\d+$")


class ArxivSource:
    """arXiv's Atom API, reading the PDF of each result."""

    ENDPOINT = "http://export.arxiv.org/api/query"

    def __init__(self, settings: Settings, fetcher: Fetcher, client: Any = None) -> None:
        self._settings = settings
        self._fetcher = fetcher
        if client is None:
            import httpx  # noqa: PLC0415 - only on the live path

            client = httpx.Client(
                timeout=settings.search.timeout_seconds,
                headers={"User-Agent": settings.search.user_agent},
            )
        self._client = client

    @property
    def kind(self) -> SourceKind:
        return SourceKind.ACADEMIC

    @property
    def name(self) -> str:
        return "arxiv"

    def search(self, query: str, limit: int) -> list[SearchHit]:
        started = time.monotonic()
        SEARCHES.labels(connector=self.name).inc()
        response = self._client.get(
            self.ENDPOINT,
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": limit,
                "sortBy": "relevance",
            },
        )
        response.raise_for_status()
        hits = self._parse(response.text, query, limit)
        SEARCH_SECONDS.labels(connector=self.name).observe(time.monotonic() - started)
        return hits

    def _parse(self, xml: str, query: str, limit: int) -> list[SearchHit]:
        root = ElementTree.fromstring(xml)  # noqa: S314 - arXiv's own API response
        hits: list[SearchHit] = []
        for index, entry in enumerate(root.findall(f"{ATOM}entry")[:limit]):
            identifier = (entry.findtext(f"{ATOM}id") or "").rsplit("/", 1)[-1]
            if not identifier:
                continue
            # "2401.01234v3" and "2401.01234" are the same paper; keying on the
            # versionless id stops a re-search from citing it twice.
            arxiv_id = _VERSION.sub("", identifier)
            title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
            summary = " ".join((entry.findtext(f"{ATOM}summary") or "").split())
            authors = tuple(
                " ".join((node.findtext(f"{ATOM}name") or "").split()) for node in entry.findall(f"{ATOM}author")
            )
            published = (entry.findtext(f"{ATOM}published") or "")[:10]
            hits.append(
                SearchHit(
                    source=SourceRef(
                        source_id=arxiv_id,
                        key=f"arxiv:{arxiv_id}",
                        kind=SourceKind.ACADEMIC,
                        title=title or arxiv_id,
                        url=f"https://arxiv.org/abs/{arxiv_id}",
                        authors=authors,
                        venue="arXiv",
                        published=published,
                        arxiv_id=arxiv_id,
                    ),
                    snippet=summary[:240],
                    # The API returns relevance order and no score, so position
                    # is the only ranking signal there is. Inventing a
                    # similarity number here would be a fabricated metric.
                    score=round(1.0 / (index + 1), 4),
                    query=query,
                )
            )
        return hits

    def fetch(self, ref: SourceRef) -> Document | None:
        url = f"https://arxiv.org/pdf/{ref.arxiv_id}" if ref.arxiv_id else ref.url
        try:
            extracted = self._fetcher.fetch(url, connector=self.name)
        except FetchError:
            return None
        document = make_document(
            ref,
            extracted.text,
            sections=extracted.sections,
            note=extracted.note or "read from PDF",
            limit=self._settings.fetch.max_chars,
        )
        DOCUMENT_WORDS.labels(kind=ref.kind.value).observe(document.words)
        return document
