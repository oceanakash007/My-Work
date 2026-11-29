#!/usr/bin/env python3
"""Publish signed events to the webhook, like a real news/alerts feed would.

Signs with the same HMAC scheme the receiver verifies, so the demo exercises
the real authentication path rather than a bypass. If the signature were
optional for the demo, the demo would not be testing the thing it appears to
test — and the first time anyone ran it against a deployment with a secret set,
it would fail.

    python scripts/mock_publisher.py --breaking          # the Helios reversal
    python scripts/mock_publisher.py --text "..."        # anything
    python scripts/mock_publisher.py --stream 10 --every 1  # a running feed
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from liverag.ingest.sources.webhook import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign

BREAKING = {
    "id": "news-helios-resume",
    "source": "newsfeed",
    "kind": "news",
    "title": "Helios rollout resumes",
    "entities": ["Helios"],
    "text": (
        "The Helios billing migration has resumed after the reconciliation review completed. "
        "The Platform team confirmed cohorts two and three will be enabled this week."
    ),
}


def publish(url: str, secret: str, payload: dict[str, object], timeout: float = 10.0) -> httpx.Response:
    body = json.dumps(payload).encode()
    timestamp = f"{datetime.now(UTC).timestamp():.0f}"
    headers = {
        "content-type": "application/json",
        TIMESTAMP_HEADER: timestamp,
        SIGNATURE_HEADER: sign(secret, timestamp, body),
    }
    return httpx.post(url, content=body, headers=headers, timeout=timeout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("LIVE_WEBHOOK_URL", "http://127.0.0.1:8000/webhook"))
    parser.add_argument("--secret", default=os.environ.get("LIVE_AUTH__WEBHOOK_SECRET", ""))
    parser.add_argument("--breaking", action="store_true", help="publish the Helios reversal")
    parser.add_argument("--text", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--kind", default="news")
    parser.add_argument("--source", default="newsfeed")
    parser.add_argument("--id", dest="doc_id", default="")
    parser.add_argument("--stream", type=int, default=0, help="publish N synthetic events")
    parser.add_argument("--every", type=float, default=1.0)
    args = parser.parse_args()

    if not args.secret:
        print("error: no webhook secret. Set LIVE_AUTH__WEBHOOK_SECRET or pass --secret.", file=sys.stderr)
        print("The receiver refuses unsigned events by design; see docs/ARCHITECTURE.md.", file=sys.stderr)
        return 2

    if args.stream:
        for i in range(args.stream):
            payload = {
                "id": f"synthetic-{i}",
                "source": args.source,
                "kind": args.kind,
                "title": f"Synthetic event {i}",
                "text": f"Synthetic event {i} was emitted at {datetime.now(UTC).isoformat()} for load testing.",
            }
            response = publish(args.url, args.secret, payload)
            print(f"{i}: {response.status_code} {response.text[:120]}")
            if i + 1 < args.stream:
                time.sleep(args.every)
        return 0

    payload = (
        dict(BREAKING)
        if args.breaking
        else {
            "text": args.text or "A new event with no body is not much of an event.",
            "title": args.title,
            "kind": args.kind,
            "source": args.source,
        }
    )
    if args.doc_id:
        payload["id"] = args.doc_id
    response = publish(args.url, args.secret, payload)
    print(response.status_code, response.text[:300])
    return 0 if response.status_code < 400 else 1


if __name__ == "__main__":
    raise SystemExit(main())
