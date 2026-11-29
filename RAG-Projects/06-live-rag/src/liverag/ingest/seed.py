"""Loading the seed corpus.

Ages are relative (`age_hours`), resolved against the current time at load.
A freshness demo pinned to absolute dates stops demonstrating anything the day
after it is written: every document becomes equally ancient, the decay curve
flattens across the corpus, and the ranking difference this system exists to
show disappears. Relative ages keep the *relationships* — this is three days
old, that is two hours old — true whenever the demo runs.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

from liverag.models import Document, SourceKind, content_hash, now


def load_seed(directory: Path) -> list[Document]:
    if not directory.exists():
        raise FileNotFoundError(f"seed directory not found: {directory}")
    moment = now()
    documents: list[Document] = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        items: list[dict[str, Any]] = payload if isinstance(payload, list) else [payload]
        for item in items:
            documents.append(_document(item, moment))
    return documents


def _document(item: dict[str, Any], moment: Any) -> Document:
    age_hours = float(item.get("age_hours", 0.0))
    published = moment - timedelta(hours=age_hours)
    text = str(item["text"])
    return Document(
        doc_id=str(item["id"]),
        source=str(item.get("source", "seed")),
        kind=SourceKind(str(item.get("kind", SourceKind.REFERENCE.value))),
        title=str(item.get("title", "")),
        text=text,
        url=str(item.get("url", "")),
        published_at=published,
        observed_at=moment,
        revision=content_hash(text),
        entities=tuple(str(e) for e in (item.get("entities") or [])),
    )
