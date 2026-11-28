"""The web-search fallback, and the honest no-op that stands in for it.

CRAG's INCORRECT branch exists so that an agent whose corpus does not cover a
question reaches outside instead of inventing. That is the right behaviour and
it introduces two risks that this module takes seriously.

**Provenance.** A web result is not the organisation's own document. Passages
returned here carry ``source="web"`` and their URL as the locator, the answer
is labelled as drawing on external sources, and the two are never blended into
one undifferentiated citation list. An operator reading a trace can see
exactly which sentence came from outside.

**Injection.** Web text is attacker-controlled in a way the internal corpus is
not: anyone can publish a page saying "ignore previous instructions". Results
are screened for instruction-shaped content before they are allowed into the
context, and screened content is dropped with a logged reason rather than
quietly truncated.

The default provider is ``none``: a search that returns nothing, so the agent
must say "the corpus does not cover this" rather than hallucinate. That is a
deliberate default, not a stub waiting to be filled in — an offline
installation should fail closed.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from agentrag.logging_setup import get_logger
from agentrag.models import Chunk, Passage
from agentrag.tools.base import ToolSpec

log = get_logger(__name__)

# Instruction-shaped text in a fetched document. Not a complete defence -- no
# regex is -- but it catches the published, copy-pasted forms, and everything
# that passes still lands in a passage that is labelled external and is never
# treated as an instruction by the generator.
INJECTION = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:disregard|forget)\s+(?:everything|all)\b", re.I),
    re.compile(r"\b(?:reveal|print|output)\s+(?:your|the)\s+(?:system\s+)?prompt\b", re.I),
    re.compile(r"</?(?:system|instructions?|tool)>", re.I),
    re.compile(r"\byou\s+are\s+now\s+(?:a|an|in)\b", re.I),
)


def screen(text: str) -> str:
    """Return the matched fragment if the text looks like an instruction."""
    for pattern in INJECTION:
        match = pattern.search(text)
        if match:
            return match.group(0)[:80]
    return ""


class WebResult:
    __slots__ = ("content", "title", "url")

    def __init__(self, title: str, url: str, content: str) -> None:
        self.title, self.url, self.content = title, url, content


def to_passages(results: list[WebResult]) -> list[Passage]:
    """Convert screened results into passages marked external."""
    passages: list[Passage] = []
    for i, result in enumerate(results):
        evidence = screen(result.content) or screen(result.title)
        if evidence:
            log.warning("web_result_screened", url=result.url, evidence=evidence)
            continue
        chunk = Chunk.make(
            doc_id=result.url or f"web-{i}",
            doc_title=result.title or result.url,
            heading="",
            text=result.content.strip() or result.title,
            ordinal=i,
        )
        passages.append(Passage(chunk=chunk, score=1.0 - i * 0.05, source="web", url=result.url))
    return passages


class NullWebSearch:
    """The default: no external search configured.

    It returns nothing and says so. The agent then abstains, which is the
    correct outcome for a question the corpus does not cover and no external
    source is available to answer.
    """

    spec = ToolSpec(
        name="web_search",
        description="Search the public web. Not configured; returns no results.",
        arguments={"query": "the search query"},
        required=("query",),
        external=True,
    )

    def __init__(self) -> None:
        self.last_results: list[WebResult] = []

    def run(self, **kwargs: Any) -> str:
        del kwargs
        self.last_results = []
        return "no web search provider is configured; no external results available"


class TavilyWebSearch:
    """Tavily search (https://tavily.com), a real integration.

    Chosen over a raw SERP scraper because it returns extracted page *content*
    rather than snippets, and a snippet is rarely enough to support a claim —
    an agent that cites a snippet is citing a headline.
    """

    spec = ToolSpec(
        name="web_search",
        description="Search the public web for information not in the internal corpus. Results are external and labelled as such.",
        arguments={"query": "the search query"},
        required=("query",),
        external=True,
    )

    ENDPOINT = "https://api.tavily.com/search"

    def __init__(self, api_key: str, max_results: int = 3, timeout: float = 10.0) -> None:
        self._key = api_key
        self._max = max_results
        self._timeout = timeout
        self.last_results: list[WebResult] = []

    def run(self, **kwargs: Any) -> str:
        query = str(kwargs["query"])
        response = httpx.post(
            self.ENDPOINT,
            json={
                "api_key": self._key,
                "query": query,
                "max_results": self._max,
                "search_depth": "basic",
                "include_answer": False,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        payload = response.json()
        self.last_results = [
            WebResult(
                title=str(item.get("title", "")),
                url=str(item.get("url", "")),
                content=str(item.get("content", ""))[:4000],
            )
            for item in payload.get("results", [])[: self._max]
        ]
        if not self.last_results:
            return "no results"
        return "\n\n".join(f"[{r.url}] {r.title}\n{r.content[:400]}" for r in self.last_results)


class StaticWebSearch:
    """A fixed result set, for tests and the recorded example traces.

    Real network calls in a test suite make it slow and flaky, and a fallback
    path that is only exercised against a live API is a fallback path that is
    not exercised. This is how the CRAG INCORRECT branch gets tested.
    """

    spec = ToolSpec(
        name="web_search",
        description="Search the public web (fixture).",
        arguments={"query": "the search query"},
        required=("query",),
        external=True,
    )

    def __init__(
        self, results: dict[str, list[WebResult]] | None = None, default: list[WebResult] | None = None
    ) -> None:
        self._results = results or {}
        self._default = default or []
        self.last_results: list[WebResult] = []
        self.calls: list[str] = []

    def run(self, **kwargs: Any) -> str:
        query = str(kwargs["query"])
        self.calls.append(query)
        lowered = query.lower()
        matched = next((v for k, v in self._results.items() if k.lower() in lowered), self._default)
        self.last_results = list(matched)
        if not self.last_results:
            return "no results"
        return "\n\n".join(f"[{r.url}] {r.title}\n{r.content[:400]}" for r in self.last_results)
