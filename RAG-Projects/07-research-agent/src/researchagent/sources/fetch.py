"""Turning a URL into something worth reasoning about.

This module is the difference between a research agent and a search-results
summariser. The prompt's requirement is blunt — *fetch and actually read the
full content, not the search-result snippet* — and honouring it means owning
three unglamorous problems.

**Boilerplate.** The visible text of a news page is roughly 15% article and 85%
navigation, cookie banner, related links and footer. An agent that reasons over
the raw text learns that the source's main claim is "Accept all cookies". The
extractor below is a readability implementation: it scores block containers by
paragraph density and penalises link density, then keeps the winner. Written
against `html.parser` from the standard library rather than pulled from a
dependency, because the scoring rules *are* the interesting part and a page
that extracts badly is a bug this repository should be able to fix.

**PDFs.** Much of the academic literature is only available as PDF, and a
fetcher that gives up on `application/pdf` silently drops the best sources in
the corpus. `pypdf` handles the extraction; the caps handle the 400-page thesis.

**Not being a menace.** Forty fetches in a minute is a small crawler. The
fetcher declares itself in a User-Agent, consults `robots.txt`, spaces requests
to the same host, caps the bytes it will pull, and stops hammering a host whose
last five requests failed. None of that improves the report — it is the
difference between an agent that can be pointed at the open web and one that
gets the caller's IP blocked.
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from researchagent.logging_setup import get_logger
from researchagent.resilience import (
    CircuitBreaker,
    PermanentError,
    RetryPolicy,
    TransientError,
    call_with_resilience,
)
from researchagent.settings import Settings
from researchagent.telemetry import FETCH_SECONDS, FETCHES, ROBOTS_BLOCKED

log = get_logger(__name__)

# --------------------------------------------------------------------------- #
# readability
# --------------------------------------------------------------------------- #

VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"})
# Removed before scoring: these contain real text, and all of it is chrome.
STRIP = frozenset(
    {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "iframe", "figure", "template"}
)
BLOCK = frozenset({"p", "div", "section", "article", "main", "li", "td", "blockquote", "pre", "dd", "h1", "h2", "h3"})
HEADING = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})

_POSITIVE = re.compile(r"article|body|content|entry|main|post|story|text|prose", re.I)
_NEGATIVE = re.compile(r"comment|nav|sidebar|footer|header|menu|promo|share|related|advert|banner|cookie|social", re.I)


class _Node:
    __slots__ = ("tag", "identifier", "parent", "children", "score")

    def __init__(self, tag: str, identifier: str = "", parent: _Node | None = None) -> None:
        self.tag = tag
        self.identifier = identifier
        self.parent = parent
        self.children: list[_Node | str] = []
        self.score = 0.0

    def descendants(self) -> list[_Node]:
        out: list[_Node] = []
        stack: list[_Node] = [self]
        while stack:
            node = stack.pop()
            out.append(node)
            stack.extend(child for child in node.children if isinstance(child, _Node))
        return out

    def text(self) -> str:
        parts: list[str] = []
        for child in self.children:
            if isinstance(child, str):
                parts.append(child)
            elif child.tag not in STRIP:
                inner = child.text()
                parts.append(f"\n{inner}\n" if child.tag in BLOCK or child.tag in HEADING else inner)
        return "".join(parts)

    def link_text_length(self) -> int:
        return sum(len(node.text()) for node in self.descendants() if node.tag == "a")


class _TreeBuilder(HTMLParser):
    """Enough of an HTML tree to score, and no more.

    Unclosed tags are the normal case in the wild, so an end tag pops back to
    the nearest matching open element and is ignored when there is none —
    which keeps a stray ``</div>`` from unwinding the whole document.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("[document]")
        self._stack: list[_Node] = [self.root]
        self.title = ""
        self._in_title = False

    @property
    def _current(self) -> _Node:
        return self._stack[-1]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in VOID:
            return
        mapping = {key: (value or "") for key, value in attrs}
        identifier = f"{mapping.get('class', '')} {mapping.get('id', '')}".strip()
        node = _Node(tag, identifier, self._current)
        self._current.children.append(node)
        self._stack.append(node)
        if tag == "title":
            self._in_title = True

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag == "br":
            self._current.children.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        for depth in range(len(self._stack) - 1, 0, -1):
            if self._stack[depth].tag == tag:
                del self._stack[depth:]
                return

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        self._current.children.append(data)


# `body` and `html` accumulate every paragraph in the document, so they win on
# raw score every time and the extractor returns the whole page. Every
# readability implementation excludes them; this one says why.
_NEVER_A_CANDIDATE = frozenset({"body", "html", "[document]"})


def _block_score(text: str) -> float:
    """A paragraph's contribution to whatever contains it."""
    return 1.0 + text.count(",") + min(len(text) / 100.0, 3.0)


def _container_bonus(node: _Node) -> float:
    """The container's own evidence: its tag and its class/id naming.

    Applied to the *candidate*, not to the paragraphs inside it. Scoring the
    paragraphs instead looks equivalent and is not: a navigation block's links
    carry no class of their own, so the penalty never landed and a forty-item
    menu outscored the article.
    """
    bonus = 0.0
    if _POSITIVE.search(node.identifier):
        bonus += 3.0
    if _NEGATIVE.search(node.identifier):
        bonus -= 5.0
    if node.tag in {"article", "main"}:
        bonus += 5.0
    return bonus


def _render(node: _Node) -> str:
    """Flatten the winning container into headed paragraphs."""
    parts: list[str] = []

    def walk(current: _Node) -> None:
        if current.tag in STRIP:
            return
        if current.tag in HEADING:
            heading = " ".join(current.text().split())
            if heading:
                parts.append(f"\n\n# {heading}\n")
            return
        if current.tag == "li":
            item = " ".join(current.text().split())
            if item:
                parts.append(f"\n- {item}")
            return
        for child in current.children:
            if isinstance(child, str):
                parts.append(child)
            else:
                if child.tag in BLOCK:
                    parts.append("\n\n")
                walk(child)

    walk(node)
    return unescape("".join(parts))


@dataclass(frozen=True)
class Extracted:
    title: str
    text: str
    sections: tuple[str, ...]
    note: str = ""


def extract_html(html: str) -> Extracted:
    """Readability extraction: main content, title and headings.

    The scoring is the classic one — each paragraph contributes to its parent
    and half as much to its grandparent, so the container that *holds the
    paragraphs* wins rather than the longest single paragraph — with a link
    density penalty that demotes navigation blocks, which are long, text-rich
    and almost entirely anchors.
    """
    builder = _TreeBuilder()
    try:
        builder.feed(html)
        builder.close()
    except Exception as exc:  # pragma: no cover - html.parser is forgiving
        raise PermanentError(f"unparsable HTML: {exc}") from exc

    candidates: dict[int, _Node] = {}
    for node in builder.root.descendants():
        if node.tag not in {"p", "pre", "td", "blockquote"}:
            continue
        if any(ancestor.tag in STRIP for ancestor in _ancestors(node)):
            continue
        text = " ".join(node.text().split())
        if len(text) < 25:
            continue
        score = _block_score(text)
        parent = node.parent
        if parent is not None:
            parent.score += score
            candidates[id(parent)] = parent
            grandparent = parent.parent
            if grandparent is not None:
                grandparent.score += score / 2.0
                candidates[id(grandparent)] = grandparent

    best: _Node | None = None
    best_score = 0.0
    for node in candidates.values():
        if node.tag in _NEVER_A_CANDIDATE:
            continue
        text_length = len(" ".join(node.text().split())) or 1
        density = node.link_text_length() / text_length
        adjusted = (node.score + _container_bonus(node)) * (1.0 - min(density, 0.95))
        if adjusted > best_score:
            best, best_score = node, adjusted

    note = ""
    if best is None:
        # A page with no paragraph structure at all — a documentation page
        # built from tables, say. Falling back to the whole body is worse
        # extraction but better than returning nothing, and the note says so
        # rather than letting the difference disappear.
        best = builder.root
        note = "readability found no paragraph container; fell back to the full body"

    body = _render(best)
    sections = tuple(
        " ".join(node.text().split()) for node in best.descendants() if node.tag in HEADING and node.text().strip()
    )
    return Extracted(title=" ".join(builder.title.split()), text=body, sections=sections[:40], note=note)


def _ancestors(node: _Node) -> list[_Node]:
    out: list[_Node] = []
    current = node.parent
    while current is not None:
        out.append(current)
        current = current.parent
    return out


def extract_pdf(data: bytes, max_pages: int) -> Extracted:
    """Text out of a PDF, capped at `max_pages`.

    The cap is not a performance nicety: a 400-page appendix costs more tokens
    downstream than every other source in the run combined, and the first forty
    pages of a paper contain the claims.
    """
    try:
        from pypdf import PdfReader  # noqa: PLC0415 - optional at import time, required only for PDFs
    except ImportError as exc:  # pragma: no cover - declared as a hard dependency
        raise PermanentError("PDF fetching requires pypdf") from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = reader.pages[:max_pages]
        text = "\n\n".join(page.extract_text() or "" for page in pages)
        # `reader.metadata` is None for a PDF with no info dictionary, and
        # its type is a mapping with no useful annotation, so the fallback
        # is spelled out rather than chained off `or {}`.
        metadata: Any = reader.metadata
        title = str(metadata.get("/Title", "") if metadata else "")
    except Exception as exc:
        raise PermanentError(f"unreadable PDF: {exc}") from exc

    note = f"read {len(pages)} of {len(reader.pages)} pages" if len(reader.pages) > max_pages else ""
    return Extracted(title=" ".join(title.split()), text=text, sections=(), note=note)


# --------------------------------------------------------------------------- #
# the fetcher
# --------------------------------------------------------------------------- #


class FetchError(RuntimeError):
    """A source that could not be read. Never fatal to a run."""


@dataclass
class HostPolicy:
    """Per-host politeness state: the robots ruling and the last request time."""

    allowed: bool = True
    last_request: float = 0.0
    robots: RobotFileParser | None = None


@dataclass
class Fetcher:
    """Reads a URL, honouring the caps and the host's wishes.

    `client` is injected rather than constructed so the tests drive it with a
    transport stub: a fetcher whose retry, robots and size-cap behaviour is
    only exercised against the live internet is a fetcher whose behaviour is
    not tested.
    """

    settings: Settings
    client: Any = None
    sleep: Any = time.sleep
    _hosts: dict[str, HostPolicy] = field(default_factory=dict, init=False)
    _breaker: CircuitBreaker = field(init=False)
    _consecutive_failures: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self._breaker = CircuitBreaker(
            name="fetch",
            failure_threshold=self.settings.resilience.breaker_failure_threshold,
            reset_seconds=self.settings.resilience.breaker_reset_seconds,
        )
        if self.client is None:
            import httpx  # noqa: PLC0415 - only needed when actually going to the network

            self.client = httpx.Client(
                timeout=self.settings.search.timeout_seconds,
                follow_redirects=True,
                headers={"User-Agent": self.settings.search.user_agent},
            )

    @property
    def degraded(self) -> bool:
        """True once the fetcher has given up on the network for now."""
        return self._consecutive_failures >= self.settings.fetch.max_consecutive_failures

    def close(self) -> None:
        closer = getattr(self.client, "close", None)
        if callable(closer):
            closer()

    # -- politeness -------------------------------------------------------- #

    def _policy(self, url: str) -> HostPolicy:
        host = urlparse(url).netloc
        policy = self._hosts.get(host)
        if policy is not None:
            return policy
        policy = HostPolicy()
        if self.settings.search.obey_robots:
            policy.robots = self._load_robots(url)
        self._hosts[host] = policy
        return policy

    def _load_robots(self, url: str) -> RobotFileParser | None:
        parsed = urlparse(url)
        parser = RobotFileParser()
        parser.set_url(f"{parsed.scheme}://{parsed.netloc}/robots.txt")
        try:
            response = self.client.get(f"{parsed.scheme}://{parsed.netloc}/robots.txt")
        except Exception as exc:
            # An unreachable robots.txt is not permission to crawl, but it is
            # also not a reason to abandon the host: RFC 9309 section 2.3.1.4
            # says treat 4xx as "allow all" and unreachable as "disallow all"
            # only while the failure persists. Allowing, and logging, matches
            # what every real crawler does with a single transient failure.
            log.info("robots_unreachable", host=parsed.netloc, error=str(exc)[:120])
            return None
        if getattr(response, "status_code", 200) >= 400:
            return None
        parser.parse(response.text.splitlines())
        return parser

    def _wait_for_host(self, url: str, policy: HostPolicy) -> None:
        delay = self.settings.search.per_host_delay_seconds
        if delay <= 0 or policy.last_request == 0.0:
            return
        elapsed = time.monotonic() - policy.last_request
        if elapsed < delay:
            self.sleep(delay - elapsed)
        del url

    # -- the fetch --------------------------------------------------------- #

    def fetch(self, url: str, *, connector: str = "web") -> Extracted:
        """Read `url`. Raises `FetchError` when it cannot be read."""
        if self.degraded:
            raise FetchError(
                f"fetcher is degraded after {self._consecutive_failures} consecutive failures; "
                "the run continues with the sources it already has"
            )
        policy = self._policy(url)
        agent = self.settings.search.user_agent.split("/")[0]
        if policy.robots is not None and not policy.robots.can_fetch(agent, url):
            ROBOTS_BLOCKED.labels(host=urlparse(url).netloc).inc()
            FETCHES.labels(connector=connector, outcome="robots").inc()
            raise FetchError(f"robots.txt disallows {url}")

        self._wait_for_host(url, policy)
        started = time.monotonic()
        try:
            extracted = call_with_resilience(
                lambda: self._fetch_once(url),
                service="fetch",
                policy=RetryPolicy(
                    max_attempts=self.settings.resilience.max_attempts,
                    base_delay=self.settings.resilience.base_delay_seconds,
                    max_delay=self.settings.resilience.max_delay_seconds,
                ),
                breaker=self._breaker,
                sleep=self.sleep,
            )
        except Exception as exc:
            self._consecutive_failures += 1
            FETCHES.labels(connector=connector, outcome="error").inc()
            raise FetchError(f"{url}: {exc}") from exc
        finally:
            policy.last_request = time.monotonic()
            FETCH_SECONDS.labels(connector=connector).observe(time.monotonic() - started)

        self._consecutive_failures = 0
        FETCHES.labels(connector=connector, outcome="ok").inc()
        return extracted

    def _fetch_once(self, url: str) -> Extracted:
        response = self.client.get(url)
        status = int(getattr(response, "status_code", 200))
        if status in {408, 429} or status >= 500:
            raise TransientError(f"HTTP {status}")
        if status >= 400:
            raise PermanentError(f"HTTP {status}")

        content: bytes = response.content
        if len(content) > self.settings.fetch.max_bytes:
            # Truncating a PDF's bytes produces an unreadable file, so the cap
            # is a refusal rather than a trim. The note reaches the report's
            # limitations section.
            raise PermanentError(f"response is {len(content)} bytes, over the {self.settings.fetch.max_bytes} byte cap")

        headers: Any = response.headers
        content_type = str(headers.get("content-type", "")).lower()
        if "pdf" in content_type or url.lower().endswith(".pdf"):
            if not self.settings.fetch.allow_pdf:
                raise PermanentError("PDF fetching is disabled (fetch.allow_pdf)")
            extracted = extract_pdf(content, self.settings.fetch.max_pdf_pages)
        else:
            charset = "utf-8"
            if "charset=" in content_type:
                charset = content_type.split("charset=")[-1].split(";")[0].strip() or "utf-8"
            extracted = extract_html(content.decode(charset, errors="replace"))

        if len(extracted.text.strip()) < self.settings.fetch.min_chars:
            # The characteristic failure of an extractor: it "succeeds" and
            # returns a cookie banner. Treated as a failed read, because a
            # 200-character source in the bibliography is a citation to
            # nothing.
            raise PermanentError(
                f"extracted only {len(extracted.text.strip())} characters, under the "
                f"{self.settings.fetch.min_chars} minimum — the page is probably a redirect, "
                "a paywall or a consent wall"
            )
        return extracted
