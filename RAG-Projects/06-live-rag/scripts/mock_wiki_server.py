#!/usr/bin/env python3
"""A mock internal wiki: a polling source that can be edited at runtime.

It exists so the polling connector's change detection can be demonstrated and
tested for real — ETag, Last-Modified, 304, and a content edit — without any
external service. Three endpoints:

    GET  /wiki/<page>     the page; honours If-None-Match and If-Modified-Since
    POST /wiki/<page>     replace the body (this is the "someone edited it")
    POST /wiki/<page>/freeze-etag   keep returning the SAME ETag after edits
    POST /wiki/<page>/reset         restore the original body and unfreeze

The last one is not a joke. A server that returns a stale or constant ETag is
the failure mode that silently freezes a polling connector, and the only way to
be sure the content-hash fallback catches it is to reproduce it on demand. It
is what `tests/integration/test_polling.py` uses.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import threading
from datetime import UTC, datetime
from email.utils import format_datetime, parsedate_to_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
PAGES: dict[str, dict[str, object]] = {
    "helios": {
        "id": "wiki-helios",
        "title": "Project Helios — status",
        "text": (
            "# Project Helios\n\nHelios is the customer-facing migration to the new billing platform.\n\n"
            "## Status\n\nThe Helios rollout is paused pending a review of the reconciliation errors found in "
            "the first cohort. No further cohorts will be enabled until the review completes.\n\n"
            "## Owner\n\nThe programme is owned by the Platform team. Questions go to #helios in Slack."
        ),
        "entities": ["Helios"],
        "updated_at": datetime.now(UTC).isoformat(),
        "frozen_etag": None,
    }
}


ORIGINAL = {name: dict(page) for name, page in PAGES.items()}


def etag_of(page: dict[str, object]) -> str:
    frozen = page.get("frozen_etag")
    if frozen:
        return str(frozen)
    return '"' + hashlib.sha256(str(page["text"]).encode()).hexdigest()[:16] + '"'


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        return  # quiet by default; the demo's output is the point

    def _page(self) -> tuple[str, dict[str, object]] | None:
        parts = [p for p in self.path.split("/") if p]
        if len(parts) < 2 or parts[0] != "wiki":
            return None
        name = parts[1]
        with LOCK:
            page = PAGES.get(name)
        return (name, page) if page else None

    def do_GET(self) -> None:
        found = self._page()
        if not found:
            self.send_error(404, "no such page")
            return
        _name, page = found
        etag = etag_of(page)
        last_modified = datetime.fromisoformat(str(page["updated_at"]))

        if_none_match = self.headers.get("if-none-match")
        if if_none_match == etag:
            self.send_response(304)
            self.send_header("etag", etag)
            self.send_header("content-length", "0")
            self.end_headers()
            return
        # RFC 9110 13.1.3: If-Modified-Since MUST be ignored when If-None-Match
        # is present. Plenty of real servers get this wrong, which is why the
        # connector sends only one validator; this one gets it right so the
        # tests exercise the connector rather than a server bug.
        since = None if if_none_match else self.headers.get("if-modified-since")
        if since:
            try:
                if parsedate_to_datetime(since) >= last_modified.replace(microsecond=0):
                    self.send_response(304)
                    self.send_header("etag", etag)
                    self.send_header("content-length", "0")
                    self.end_headers()
                    return
            except (TypeError, ValueError):
                pass

        body = json.dumps(
            {k: v for k, v in page.items() if k != "frozen_etag"} | {"published_at": page["updated_at"]}
        ).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("etag", etag)
        self.send_header("last-modified", format_datetime(last_modified, usegmt=True))
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        parts = [p for p in self.path.split("/") if p]
        if len(parts) < 2 or parts[0] != "wiki":
            self.send_error(404, "no such page")
            return
        name = parts[1]
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length) if length else b"{}"

        with LOCK:
            page = PAGES.setdefault(name, {"id": f"wiki-{name}", "title": name, "text": "", "entities": []})
            if len(parts) == 3 and parts[2] == "freeze-etag":
                page["frozen_etag"] = etag_of(page)
                message = {"frozen_etag": page["frozen_etag"]}
            elif len(parts) == 3 and parts[2] == "reset":
                # Test isolation. Freezing the ETag is a permanent state change
                # and a module-scoped server would carry it into every test
                # that ran afterwards — which is how one test silently disabled
                # change detection for the three below it.
                page.update(dict(ORIGINAL[name]) if name in ORIGINAL else {})
                page["frozen_etag"] = None
                page["updated_at"] = datetime.now(UTC).isoformat()
                message = {"reset": name}
            else:
                payload = json.loads(raw or b"{}")
                page.update({k: v for k, v in payload.items() if k in {"text", "title", "entities", "id"}})
                page["updated_at"] = datetime.now(UTC).isoformat()
                message = {"updated": name, "etag": etag_of(page)}

        body = json.dumps(message).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(host: str = "127.0.0.1", port: int = 8181) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8181)
    args = parser.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"mock wiki on http://{args.host}:{args.port}/wiki/helios")
    with contextlib.suppress(KeyboardInterrupt):
        httpd.serve_forever()
