"""Source connectors, and the one place that decides which are in play.

`build_connectors` is the seam an operator uses: swapping the offline library
for Tavily and arXiv is two config keys, and nothing downstream of here knows
which it got. `docs/OPERATIONS.md` section 4 is the procedure for adding a
fourth kind, and it is short precisely because this is the only file that has
to change.
"""

from __future__ import annotations

from researchagent.models import SourceKind
from researchagent.settings import Settings
from researchagent.sources.academic import ArxivSource
from researchagent.sources.base import Bm25Index, SourceConnector, SourceRegistry, make_document, tidy
from researchagent.sources.fetch import Fetcher, FetchError, extract_html, extract_pdf
from researchagent.sources.internal import InternalSource
from researchagent.sources.web import LibrarySource, TavilyWebSource

__all__ = [
    "ArxivSource",
    "Bm25Index",
    "FetchError",
    "Fetcher",
    "InternalSource",
    "LibrarySource",
    "SourceConnector",
    "SourceRegistry",
    "TavilyWebSource",
    "build_connectors",
    "extract_html",
    "extract_pdf",
    "make_document",
    "tidy",
]


def build_connectors(settings: Settings, fetcher: Fetcher | None = None) -> dict[SourceKind, SourceConnector]:
    """One connector per source kind, chosen by configuration.

    Keyed by kind rather than returned as a list because the planner asks for
    evidence *by kind* ("this sub-question needs two academic sources"), and a
    list would mean the caller re-deriving that mapping at every call site.
    """
    connectors: dict[SourceKind, SourceConnector] = {}

    if settings.search.web_provider == "tavily":
        connectors[SourceKind.WEB] = TavilyWebSource(settings, fetcher or Fetcher(settings))
    else:
        # The offline web connector also serves `docs` sources: to a searcher
        # they are the same surface, and the distinction only matters when the
        # critic weighs the mix.
        connectors[SourceKind.WEB] = LibrarySource(settings, SourceKind.WEB, {SourceKind.WEB, SourceKind.DOCS})

    if settings.search.academic_provider == "arxiv":
        connectors[SourceKind.ACADEMIC] = ArxivSource(settings, fetcher or Fetcher(settings))
    else:
        connectors[SourceKind.ACADEMIC] = LibrarySource(settings, SourceKind.ACADEMIC)

    connectors[SourceKind.INTERNAL] = InternalSource(settings)
    return connectors
