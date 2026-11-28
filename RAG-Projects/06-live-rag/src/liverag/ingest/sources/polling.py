"""The pull side: a polling connector with real change detection.

Polling is the boring half of live ingestion and it is where the subtle
freshness bugs live. Three layers of change detection, in order of cost, and
each one exists because the layer above it can be wrong:

1. **`ETag` / `If-None-Match`.** Cheapest: the server answers `304` and sends
   no body. Trusted when present — but *only* as a negative signal. A server
   that returns a weak ETag (`W/"abc"`), or regenerates it on every request
   because the page embeds a timestamp, will report "changed" constantly; the
   content hash below catches that.
2. **`Last-Modified` / `If-Modified-Since`.** One-second granularity, so two
   edits in the same second are indistinguishable. Used as a hint, never as
   proof: a source that edits twice quickly is exactly the source we care
   about.
3. **Content hash.** Authoritative. Computed on whitespace-normalised text so a
   re-wrapped paragraph is not a change, and compared against what we last
   *indexed* rather than what we last *fetched* — those differ after a failed
   ingestion, and conflating them makes a document that failed to index never
   retry.

The known failure this design is built against: **a bad ETag comparison that
silently stops detecting changes**. If the connector trusted the ETag alone and
the server started returning a constant one, every poll would report "no
change" and the source would freeze at whatever it said that day, with every
metric green. The content hash is checked on every non-304 response for exactly
that reason, and a mismatch between "ETag says unchanged" and "hash says
changed" is logged as `etag_unreliable` — a specific, searchable signal rather
than a mystery.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from liverag.logging_setup import get_logger
from liverag.models import Document, SourceKind, content_hash, now
from liverag.telemetry import POLL_RESULTS

log = get_logger(__name__)


@dataclass
class PollState:
    """What we remember between polls of one source."""

    etag: str = ""
    last_modified: str = ""
    # The hash of what was last successfully *indexed*, not last fetched. After
    # a failed ingestion the two differ, and using the fetch hash would mean the
    # failed document is never retried because "nothing changed".
    indexed_hash: str = ""
    last_status: int = 0
    consecutive_unchanged: int = 0


@dataclass
class PollResult:
    changed: bool
    document: Document | None = None
    status: int = 0
    reason: str = ""
    elapsed_ms: float = 0.0


@dataclass
class PollingSource:
    """One polled endpoint returning a JSON document."""

    name: str
    url: str
    kind: SourceKind = SourceKind.WIKI
    interval_seconds: float = 5.0
    timeout_seconds: float = 10.0
    state: PollState = field(default_factory=PollState)
    client: httpx.Client | None = None

    def _headers(self) -> dict[str, str]:
        """Conditional headers, with ETag taking precedence — never both.

        RFC 9110 §13.1.3 says a server MUST ignore `If-Modified-Since` when
        `If-None-Match` is present, and plenty of servers do not. Sending both
        therefore hands the decision to whichever rule that particular server
        implements, and the wrong one costs us an edit: `Last-Modified` has
        one-second granularity, so an edit made within the same second as the
        previous fetch looks unmodified and the server answers 304.

        Measured against the mock wiki, which checks the ETag first and then
        falls through to the date — exactly the shape that swallowed a change
        in this repository's own test suite. Sending only the strongest
        validator we hold removes the ambiguity.
        """
        headers: dict[str, str] = {"accept": "application/json"}
        if self.state.etag:
            headers["if-none-match"] = self.state.etag
        elif self.state.last_modified:
            headers["if-modified-since"] = self.state.last_modified
        return headers

    def poll(self) -> PollResult:
        started = time.perf_counter()
        client = self.client or httpx.Client(timeout=self.timeout_seconds)
        owned = self.client is None
        try:
            response = client.get(self.url, headers=self._headers())
        except httpx.HTTPError:
            POLL_RESULTS.labels(source=self.name, outcome="error").inc()
            raise
        finally:
            if owned:
                client.close()
        elapsed = (time.perf_counter() - started) * 1000
        self.state.last_status = response.status_code

        if response.status_code == 304:
            self.state.consecutive_unchanged += 1
            POLL_RESULTS.labels(source=self.name, outcome="not_modified").inc()
            return PollResult(changed=False, status=304, reason="304 Not Modified", elapsed_ms=elapsed)
        if response.status_code >= 400:
            POLL_RESULTS.labels(source=self.name, outcome="error").inc()
            raise httpx.HTTPStatusError(
                f"{self.name} returned {response.status_code}", request=response.request, response=response
            )

        payload = response.json()
        document = self._document(payload)
        fetched_hash = content_hash(document.text)

        etag = response.headers.get("etag", "")
        if etag and etag == self.state.etag and fetched_hash != self.state.indexed_hash:
            # The server said "same ETag" and the body disagrees. Trusting the
            # ETag here is how a source silently freezes; the hash wins and the
            # discrepancy gets a name an operator can grep for.
            log.warning("etag_unreliable", source=self.name, etag=etag[:64])
            POLL_RESULTS.labels(source=self.name, outcome="etag_unreliable").inc()

        self.state.etag = etag
        self.state.last_modified = response.headers.get("last-modified", "")

        if fetched_hash == self.state.indexed_hash:
            self.state.consecutive_unchanged += 1
            POLL_RESULTS.labels(source=self.name, outcome="unchanged").inc()
            return PollResult(
                changed=False, status=response.status_code, reason="content hash unchanged", elapsed_ms=elapsed
            )

        self.state.consecutive_unchanged = 0
        POLL_RESULTS.labels(source=self.name, outcome="changed").inc()
        return PollResult(
            changed=True, document=document, status=response.status_code, reason="content changed", elapsed_ms=elapsed
        )

    def mark_indexed(self, document: Document) -> None:
        """Called once the document is durably queryable.

        Separate from `poll` on purpose: the hash advances only when indexing
        succeeded, so a document that failed to index is offered again on the
        next poll instead of being considered done.
        """
        self.state.indexed_hash = content_hash(document.text)

    def _document(self, payload: Any) -> Document:
        if not isinstance(payload, dict):
            raise ValueError(f"{self.name} returned {type(payload).__name__}, expected an object")
        text = str(payload.get("text") or payload.get("body") or "").strip()
        if not text:
            raise ValueError(f"{self.name} returned no text")
        published = _parse_time(payload.get("published_at") or payload.get("updated_at")) or now()
        return Document(
            doc_id=str(payload.get("id") or payload.get("doc_id") or f"{self.name}-root"),
            source=self.name,
            kind=self.kind,
            title=str(payload.get("title") or ""),
            text=text,
            url=str(payload.get("url") or self.url),
            published_at=published,
            observed_at=now(),
            # The revision is what change detection compares. Prefer the
            # server's ETag; fall back to the content hash so a source with no
            # caching headers still works.
            revision=self.state.etag or content_hash(text),
            entities=tuple(str(e) for e in (payload.get("entities") or [])),
        )


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(float(value), tz=UTC)
    text = str(value)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


class Poller:
    """Runs a set of polling sources, publishing changes to the bus.

    A failing source is isolated: its exception is recorded against *that*
    source and the loop continues. One wiki being down must not stop the news
    connector, and a system that stops ingesting everything because one
    endpoint 500s is a system that will be turned off.
    """

    def __init__(
        self,
        sources: list[PollingSource],
        # The return value is ignored, so it is typed `object` rather than
        # `None`: `LiveService.publish` returns the bus message id, and a
        # `-> None` annotation would force every caller to wrap it.
        publish: Callable[[Document], object],
        on_success: Callable[[str, SourceKind, int], None] | None = None,
        on_failure: Callable[[str, SourceKind, str], None] | None = None,
    ) -> None:
        self._sources = sources
        self._publish = publish
        self._on_success = on_success
        self._on_failure = on_failure

    @property
    def sources(self) -> list[PollingSource]:
        return list(self._sources)

    def poll_once(self) -> list[PollResult]:
        results: list[PollResult] = []
        for source in self._sources:
            try:
                result = source.poll()
            except Exception as exc:
                if self._on_failure:
                    self._on_failure(source.name, source.kind, f"{type(exc).__name__}: {exc}")
                results.append(PollResult(changed=False, reason=f"{type(exc).__name__}: {exc}"[:200]))
                continue
            if result.changed and result.document is not None:
                self._publish(result.document)
                source.mark_indexed(result.document)
            if self._on_success:
                self._on_success(source.name, source.kind, 1 if result.changed else 0)
            results.append(result)
        return results

    def run_forever(self, interval: float, stop: Callable[[], bool] | None = None) -> None:  # pragma: no cover
        while not (stop and stop()):
            self.poll_once()
            time.sleep(interval)
