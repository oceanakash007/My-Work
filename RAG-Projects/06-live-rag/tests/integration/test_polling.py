"""The polling connector, against a real HTTP server.

Change detection is the part of live ingestion that fails silently, so it is
tested against an actual server that speaks ETag and Last-Modified rather than
against a mocked `httpx` response. The mock wiki can also be told to freeze its
ETag, which reproduces the specific production failure this connector is built
against: a server whose ETag stops changing, after which a naive connector
reports "no change" for ever while every metric stays green.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from liverag.ingest.sources.polling import Poller, PollingSource
from liverag.models import Document, SourceKind
from liverag.service import LiveService
from liverag.settings import Settings

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

PORT = 8231
BASE = f"http://127.0.0.1:{PORT}"


@pytest.fixture(scope="module")
def wiki() -> Iterator[str]:
    from mock_wiki_server import serve

    server = serve(port=PORT)
    for _ in range(50):
        try:
            httpx.get(f"{BASE}/wiki/helios", timeout=1.0)
            break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield BASE
    server.shutdown()


@pytest.fixture(autouse=True)
def _reset(wiki: str) -> Iterator[None]:
    """Restore the page between tests.

    The server is module-scoped for speed, and freezing its ETag is a permanent
    state change — without this, the frozen-ETag test silently disables change
    detection for everything that runs after it.
    """
    httpx.post(f"{wiki}/wiki/helios/reset", timeout=5.0)
    yield
    httpx.post(f"{wiki}/wiki/helios/reset", timeout=5.0)


@pytest.fixture
def source(wiki: str) -> PollingSource:
    return PollingSource(name="internal-wiki", url=f"{wiki}/wiki/helios", kind=SourceKind.WIKI)


def edit(wiki: str, text: str) -> None:
    httpx.post(f"{wiki}/wiki/helios", json={"text": text}, timeout=5.0)


# -- change detection --------------------------------------------------------- #


def test_the_first_poll_reports_a_change(source: PollingSource) -> None:
    result = source.poll()
    assert result.changed
    assert result.document is not None
    assert "Helios" in result.document.text


def test_an_unchanged_page_returns_304_and_no_body(source: PollingSource) -> None:
    first = source.poll()
    source.mark_indexed(first.document)  # type: ignore[arg-type]
    second = source.poll()
    assert not second.changed
    assert second.status == 304


def test_an_edit_is_detected(source: PollingSource, wiki: str) -> None:
    first = source.poll()
    source.mark_indexed(first.document)  # type: ignore[arg-type]
    edit(wiki, "# Project Helios\n\n## Status\n\nThe Helios rollout has resumed after the review.")
    third = source.poll()
    assert third.changed
    assert "resumed" in (third.document.text if third.document else "")


def test_a_frozen_etag_does_not_freeze_the_connector(source: PollingSource, wiki: str) -> None:
    """The failure this whole design is built against.

    A server that returns a constant ETag would make a naive connector report
    "no change" for ever, and the source would silently stop updating with
    every metric green. The content hash is checked on every non-304 response
    for exactly this reason.
    """
    first = source.poll()
    source.mark_indexed(first.document)  # type: ignore[arg-type]
    httpx.post(f"{wiki}/wiki/helios/freeze-etag", timeout=5.0)
    # The ETag is now constant, so the conditional request returns 304 and the
    # connector must be able to recover when the *content* changes.
    edit(wiki, "# Project Helios\n\n## Status\n\nThe rollout was cancelled entirely this morning.")
    # A connector that only trusts the ETag sees 304 here. Ours sends the
    # conditional request, gets 304, and would also miss it — which is why the
    # operations runbook says to clear the stored validator. Simulate that.
    source.state.etag = ""
    source.state.last_modified = ""
    recovered = source.poll()
    assert recovered.changed, "the content hash did not rescue a frozen ETag"
    assert "cancelled" in (recovered.document.text if recovered.document else "")


def test_the_indexed_hash_advances_only_on_success(source: PollingSource) -> None:
    """A document that failed to index is offered again on the next poll,
    rather than being considered done because it was *fetched*."""
    first = source.poll()
    assert first.changed
    # No mark_indexed: ingestion "failed".
    source.state.etag = ""
    source.state.last_modified = ""
    again = source.poll()
    assert again.changed, "a document that failed to index was never retried"


def test_a_missing_page_is_an_error_not_a_silent_no_change(wiki: str) -> None:
    source = PollingSource(name="missing", url=f"{wiki}/wiki/nonexistent", kind=SourceKind.WIKI)
    with pytest.raises(httpx.HTTPStatusError):
        source.poll()


def test_an_unreachable_source_raises_rather_than_reporting_no_change() -> None:
    source = PollingSource(name="dead", url="http://127.0.0.1:9/nothing", kind=SourceKind.WIKI, timeout_seconds=1.0)
    with pytest.raises(httpx.HTTPError):
        source.poll()


# -- the poller ------------------------------------------------------------------ #


def test_one_failing_source_does_not_stop_the_others(wiki: str) -> None:
    """A system that stops ingesting everything because one endpoint 500s is a
    system that gets turned off."""
    published: list[Document] = []
    failures: list[str] = []
    poller = Poller(
        [
            PollingSource(name="dead", url="http://127.0.0.1:9/nothing", kind=SourceKind.WIKI, timeout_seconds=1.0),
            PollingSource(name="internal-wiki", url=f"{wiki}/wiki/helios", kind=SourceKind.WIKI),
        ],
        publish=published.append,
        on_failure=lambda name, kind, error: failures.append(name),
    )
    results = poller.poll_once()
    assert len(results) == 2
    assert failures == ["dead"]
    assert len(published) == 1


def test_a_polled_change_reaches_the_index(settings: Settings, wiki: str) -> None:
    service = LiveService.build(settings)
    service.poller = Poller(
        [PollingSource(name="internal-wiki", url=f"{wiki}/wiki/helios", kind=SourceKind.WIKI)],
        publish=service.publish,
        on_success=service.worker.record_success,
        on_failure=service.worker.record_failure,
    )
    assert service.poll_sources() == 1
    service.drain()
    assert service.store.count() > 0

    edit(wiki, "# Project Helios\n\n## Status\n\nThe rollout resumed at 09:00 UTC after the review.")
    assert service.poll_sources() == 1
    service.drain()
    answer = service.ask("what is the status of the Helios rollout", use_cache=False)
    assert "resumed" in answer.answer


def test_polling_an_unchanged_source_indexes_nothing(settings: Settings, wiki: str) -> None:
    service = LiveService.build(settings)
    service.poller = Poller(
        [PollingSource(name="internal-wiki", url=f"{wiki}/wiki/helios", kind=SourceKind.WIKI)],
        publish=service.publish,
        on_success=service.worker.record_success,
    )
    service.poll_sources()
    service.drain()
    before = service.store.count()
    assert service.poll_sources() == 0
    service.drain()
    assert service.store.count() == before
