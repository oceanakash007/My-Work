"""The push side: a webhook receiver.

A webhook is an unauthenticated write into your search index unless you make it
otherwise, so three things happen before an event reaches the bus.

**HMAC over the raw body, compared in constant time.** Not a bearer token: a
webhook secret is shared with a third party who will log their requests, and a
signature proves the *body* was not altered in transit as well as proving the
sender. The comparison uses `hmac.compare_digest` because a byte-by-byte string
comparison leaks the correct prefix through timing.

**A timestamp inside the signed payload, with a skew window.** Without it, a
captured request is replayable for ever — and in this system a replayed event
is not just a duplicate, it is a *freshness* lie: the same content re-asserted
as if it were new.

**A size limit before parsing.** The body is read into memory to compute the
HMAC, so the limit is enforced on the bytes rather than on the parsed object.

The handler's own job ends at "durably queued". It does not embed and it does
not index, because a webhook sender's delivery timeout is typically a few
seconds and embedding latency is not something we control.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import UTC, datetime, timedelta
from typing import Any

from liverag.models import Document, SourceKind, content_hash, now, stable_id

SIGNATURE_HEADER = "x-liverag-signature"
TIMESTAMP_HEADER = "x-liverag-timestamp"


class WebhookError(ValueError):
    """Rejected before any work was done."""


def sign(secret: str, timestamp: str, body: bytes) -> str:
    """`v1=<hex>` over `timestamp.body`.

    The timestamp is inside the signed material rather than merely sent
    alongside it; signing only the body lets an attacker replay a valid body
    with a fresh timestamp header.
    """
    mac = hmac.new(secret.encode("utf-8"), f"{timestamp}.".encode() + body, hashlib.sha256)
    return f"v1={mac.hexdigest()}"


def verify(secret: str, timestamp: str, body: bytes, signature: str, max_skew_seconds: float) -> None:
    if not secret:
        raise WebhookError("webhook secret is not configured; refusing unsigned events")
    if not signature or not timestamp:
        raise WebhookError("missing signature or timestamp header")
    try:
        sent_at = datetime.fromtimestamp(float(timestamp), tz=UTC)
    except (TypeError, ValueError) as exc:
        raise WebhookError("malformed timestamp header") from exc
    if abs((now() - sent_at).total_seconds()) > max_skew_seconds:
        raise WebhookError("timestamp outside the accepted window")
    if not hmac.compare_digest(sign(secret, timestamp, body), signature):
        raise WebhookError("signature mismatch")


def to_document(payload: dict[str, Any], default_source: str = "webhook") -> Document:
    """Build a Document from a delivery, defending against two specific lies.

    * **A missing `published_at` defaults to now.** Treating it as epoch zero
      would make every unlabelled event maximally stale and invisible.
    * **A `published_at` in the future is clamped.** Otherwise a publisher with
      a wrong clock — or a hostile one — pins itself to the top of every
      ranking for as long as its claimed timestamp stays ahead. Clamped with a
      small tolerance so ordinary clock skew is not punished.
    """
    text = str(payload.get("text") or payload.get("body") or "").strip()
    if not text:
        raise WebhookError("event has no text")
    kind = SourceKind(str(payload.get("kind", SourceKind.NEWS.value)))
    source = str(payload.get("source") or default_source)
    published = _timestamp(payload.get("published_at"))
    title = str(payload.get("title") or "").strip()
    doc_id = str(payload.get("id") or payload.get("doc_id") or "").strip()
    if not doc_id:
        # Content-addressed so a redelivery of the same item updates rather
        # than duplicating. Includes the title, since two alerts can share a
        # body and mean different things.
        doc_id = stable_id("d", source, content_hash(f"{title}\n{text}"))
    entities = tuple(str(e) for e in (payload.get("entities") or []) if str(e).strip())
    metadata = {str(k): str(v) for k, v in (payload.get("metadata") or {}).items()}
    return Document(
        doc_id=doc_id,
        source=source,
        kind=kind,
        title=title,
        text=text,
        url=str(payload.get("url") or ""),
        published_at=published,
        observed_at=now(),
        revision=str(payload.get("revision") or ""),
        entities=entities,
        metadata=metadata,
    )


FUTURE_TOLERANCE = timedelta(minutes=2)


def _timestamp(value: Any) -> datetime:
    if value is None:
        return now()
    if isinstance(value, int | float):
        parsed = datetime.fromtimestamp(float(value), tz=UTC)
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError as exc:
            raise WebhookError(f"unparseable published_at: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    ceiling = now() + FUTURE_TOLERANCE
    return min(parsed, ceiling)
