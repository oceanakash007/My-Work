"""The reading stage: readability extraction, PDFs, caps and politeness.

The tests that matter here are the ones that assert the extractor throws
*boilerplate away*. An extractor that returns the whole page passes any test
that only checks the article text is present, and then the agent reasons about
cookie banners.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import pytest

from researchagent.settings import Settings, build_settings
from researchagent.sources.fetch import Fetcher, FetchError, extract_html, extract_pdf

ARTICLE = """
<!doctype html>
<html>
<head><title>Chain completion beats recall@k &mdash; Example Journal</title></head>
<body>
  <nav><a href="/">Home</a> <a href="/about">About</a> <a href="/jobs">Jobs</a> <a href="/x">Subscribe</a></nav>
  <header><h1>Example Journal</h1><p>Sign in to read more articles this month.</p></header>
  <div id="cookie-banner"><p>We use cookies to improve your experience. Accept all cookies to continue.</p></div>
  <article class="post-content">
    <h1>Chain completion beats recall@k</h1>
    <p>Recall@k treats the gold set as a bag of documents, which is wrong for multi-hop questions where the
       second document is only useful once the first has been retrieved.</p>
    <p>On our evaluation set a chain-completion rate of 0.70 corresponds to end-to-end accuracy of roughly
       0.62, while recall@10 of 0.90 spans accuracies from 0.41 to 0.66.</p>
    <h2>What we recommend</h2>
    <p>Report both, and set the production threshold on chain completion rather than on recall.</p>
  </article>
  <aside class="related"><a href="/1">More on retrieval</a><a href="/2">More on judges</a></aside>
  <footer><p>Copyright 2024 Example Journal. All rights reserved. Terms of service and privacy policy.</p></footer>
</body>
</html>
"""


@dataclass
class FakeResponse:
    status_code: int = 200
    content: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")


@dataclass
class FakeClient:
    """A scripted transport. `calls` is what makes the politeness tests real."""

    responses: dict[str, Any] = field(default_factory=dict)
    default: Any = None
    calls: list[str] = field(default_factory=list)

    def get(self, url: str, **kwargs: Any) -> Any:
        del kwargs
        self.calls.append(url)
        value = self.responses.get(url, self.default)
        if isinstance(value, Exception):
            raise value
        if value is None:
            return FakeResponse(404, b"")
        return value

    def close(self) -> None:
        return None


def html_response(body: str = ARTICLE) -> FakeResponse:
    return FakeResponse(200, body.encode("utf-8"), {"content-type": "text/html; charset=utf-8"})


@pytest.fixture
def settings() -> Settings:
    return build_settings("test")


# -- readability -------------------------------------------------------------- #


def test_extraction_keeps_the_article() -> None:
    extracted = extract_html(ARTICLE)
    assert "chain-completion rate of 0.70" in extracted.text
    assert "Report both" in extracted.text


def test_extraction_throws_the_page_furniture_away() -> None:
    """The whole point. Without this the agent's 'source' is a cookie banner."""
    extracted = extract_html(ARTICLE)
    for boilerplate in ("Accept all cookies", "Sign in to read", "All rights reserved", "Jobs"):
        assert boilerplate not in extracted.text, boilerplate


def test_extraction_reads_the_title_and_headings() -> None:
    extracted = extract_html(ARTICLE)
    assert "Chain completion beats recall@k" in extracted.title
    assert any("What we recommend" in section for section in extracted.sections)


def test_a_navigation_heavy_page_does_not_win_on_length() -> None:
    """Link density is the signal: a nav block is long, text-rich and useless."""
    page = (
        "<html><body><div class='menu'>"
        + "".join(f"<p><a href='/{i}'>Some fairly long navigation label number {i}</a></p>" for i in range(40))
        + "</div><div class='content'><p>"
        + "The measured result is that judge scores drift with model version by about 0.08. " * 3
        + "</p></div></body></html>"
    )
    extracted = extract_html(page)
    assert "judge scores drift" in extracted.text
    assert "navigation label number 7" not in extracted.text


def test_a_page_with_no_paragraphs_falls_back_and_says_so() -> None:
    extracted = extract_html("<html><body><table><tr><td>one</td><td>two</td></tr></table></body></html>")
    assert "fell back" in extracted.note


# -- PDFs ---------------------------------------------------------------------- #


def _pdf(pages: int = 3) -> bytes:
    pypdf = pytest.importorskip("pypdf")
    writer = pypdf.PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_extraction_reports_truncation(settings: Settings) -> None:
    extracted = extract_pdf(_pdf(5), max_pages=2)
    assert "read 2 of 5 pages" in extracted.note
    del settings


def test_an_unreadable_pdf_is_a_permanent_error() -> None:
    from researchagent.resilience import PermanentError

    with pytest.raises(PermanentError):
        extract_pdf(b"not a pdf at all", max_pages=4)


# -- the fetcher ---------------------------------------------------------------- #


def test_a_fetch_returns_the_extracted_article(settings: Settings) -> None:
    fetcher = Fetcher(settings, client=FakeClient(default=html_response()))
    extracted = fetcher.fetch("https://example.org/a")
    assert "chain-completion rate of 0.70" in extracted.text


def test_robots_txt_is_obeyed(settings: Settings) -> None:
    robots = FakeResponse(200, b"User-agent: *\nDisallow: /private\n", {"content-type": "text/plain"})
    client = FakeClient(
        responses={"https://example.org/robots.txt": robots},
        default=html_response(),
    )
    fetcher = Fetcher(settings, client=client)
    with pytest.raises(FetchError, match="robots"):
        fetcher.fetch("https://example.org/private/paper")
    assert "https://example.org/private/paper" not in client.calls, "the page was fetched despite the disallow"


def test_an_unreachable_robots_txt_does_not_abandon_the_host(settings: Settings) -> None:
    client = FakeClient(
        responses={"https://example.org/robots.txt": ConnectionError("dns")},
        default=html_response(),
    )
    fetcher = Fetcher(settings, client=client)
    assert fetcher.fetch("https://example.org/a").text


def test_an_oversized_response_is_refused_rather_than_truncated(settings: Settings) -> None:
    """Truncating a PDF's bytes produces an unreadable file, so the cap refuses."""
    small = settings.model_copy(update={"fetch": settings.fetch.model_copy(update={"max_bytes": 1000})})
    fetcher = Fetcher(small, client=FakeClient(default=FakeResponse(200, b"x" * 5000, {"content-type": "text/html"})))
    with pytest.raises(FetchError, match="byte cap"):
        fetcher.fetch("https://example.org/big")


def test_a_consent_wall_counts_as_a_failed_read(settings: Settings) -> None:
    """The characteristic extractor failure: it 'succeeds' and returns nothing."""
    thin = html_response(
        "<html><body><div><p>Accept cookies to continue reading this article now.</p></div></body></html>"
    )
    fetcher = Fetcher(settings, client=FakeClient(default=thin))
    with pytest.raises(FetchError, match="characters"):
        fetcher.fetch("https://example.org/paywalled")


def test_a_server_error_is_retried_and_a_client_error_is_not(settings: Settings) -> None:
    calls = {"n": 0}

    class Flaky(FakeClient):
        def get(self, url: str, **kwargs: Any) -> Any:
            if url.endswith("robots.txt"):
                return FakeResponse(404, b"")
            calls["n"] += 1
            if calls["n"] < 3:
                return FakeResponse(503, b"")
            return html_response()

    fetcher = Fetcher(settings, client=Flaky(), sleep=lambda _: None)
    assert fetcher.fetch("https://example.org/flaky").text
    assert calls["n"] == 3

    gone = FakeClient(default=FakeResponse(404, b""))
    fetcher = Fetcher(settings, client=gone, sleep=lambda _: None)
    with pytest.raises(FetchError):
        fetcher.fetch("https://example.org/missing")
    # One robots.txt probe plus exactly one attempt: a 404 is not retried.
    assert len([c for c in gone.calls if not c.endswith("robots.txt")]) == 1


def test_repeated_failures_degrade_the_fetcher_rather_than_the_run(settings: Settings) -> None:
    """A research agent that stops because five sources are paywalled is useless."""
    fetcher = Fetcher(settings, client=FakeClient(default=FakeResponse(404, b"")), sleep=lambda _: None)
    for index in range(settings.fetch.max_consecutive_failures):
        with pytest.raises(FetchError):
            fetcher.fetch(f"https://example.org/missing-{index}")
    assert fetcher.degraded
    with pytest.raises(FetchError, match="degraded"):
        fetcher.fetch("https://example.org/anything")


def test_per_host_delay_is_applied_between_requests() -> None:
    slept: list[float] = []
    settings = build_settings("test").model_copy(deep=True)
    settings.search.per_host_delay_seconds = 2.0
    fetcher = Fetcher(settings, client=FakeClient(default=html_response()), sleep=slept.append)
    fetcher.fetch("https://example.org/a")
    fetcher.fetch("https://example.org/b")
    assert slept and slept[0] > 0, "the second request to the same host did not wait"
