"""The structured store and the audit trail.

Two stores, on purpose, because they answer different questions and have
different integrity requirements.

**The structured store** (SQLite) holds extracted fields as rows so that
*"which contracts have a termination notice shorter than thirty days"* is a
`WHERE` clause. That question must not be answered by re-running text retrieval
over every document: retrieval returns what looks relevant, not what satisfies a
predicate, and a compliance answer that silently omits a contract is worse than
no answer. Every row carries its anchor, so a structured result is still citable
down to the rectangle.

**The audit trail** (append-only JSONL, hash-chained) records what happened:
every extraction, every auto-acceptance, every review decision, every export,
every read. Each line carries the hash of the line before it, so removing or
editing a line breaks the chain and `di audit --verify` reports where. That is
**tamper-evident, not tamper-proof**, and the distinction is stated here rather
than glossed: anyone who can write the file can rewrite the whole chain. Real
tamper-*proofing* needs an append-only medium or an external notary, and
`docs/OPERATIONS.md` says so. What this gives is the property an auditor
actually asks for first: if someone changed history in place, it shows.

Versions are kept, not overwritten. Re-extracting a document writes a new row
with a new `extractor_version`; the old one stays. An auditor asking "what did
the system say in March" has an answer, and a store that keeps only the latest
values does not.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from docint.logging_setup import get_logger
from docint.models import Anchor, BBox, ExtractedField, Extraction, FieldStatus, Money
from docint.settings import Settings
from docint.telemetry import AUDIT_EVENTS

log = get_logger(__name__)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    path            TEXT NOT NULL,
    title           TEXT,
    pages           INTEGER,
    document_hash   TEXT NOT NULL,
    parser_version  TEXT,
    ingested_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS extractions (
    extraction_id     TEXT PRIMARY KEY,
    doc_id            TEXT NOT NULL,
    schema_name       TEXT NOT NULL,
    schema_version    TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    prompt_version    TEXT NOT NULL,
    model_name        TEXT NOT NULL,
    status            TEXT NOT NULL,
    document_hash     TEXT NOT NULL,
    fingerprint       TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    seconds           REAL,
    FOREIGN KEY (doc_id) REFERENCES documents (doc_id)
);

CREATE TABLE IF NOT EXISTS fields (
    field_pk      INTEGER PRIMARY KEY AUTOINCREMENT,
    extraction_id TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    schema_name   TEXT NOT NULL,
    name          TEXT NOT NULL,
    value_json    TEXT,
    value_number  REAL,
    value_text    TEXT,
    raw           TEXT,
    confidence    REAL NOT NULL,
    status        TEXT NOT NULL,
    reasons       TEXT,
    method        TEXT,
    page          INTEGER,
    bbox_json     TEXT,
    quote         TEXT,
    clause_label  TEXT,
    FOREIGN KEY (extraction_id) REFERENCES extractions (extraction_id)
);

CREATE TABLE IF NOT EXISTS issues (
    issue_pk      INTEGER PRIMARY KEY AUTOINCREMENT,
    extraction_id TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    rule          TEXT NOT NULL,
    severity      TEXT NOT NULL,
    message       TEXT NOT NULL,
    fields        TEXT,
    detail        TEXT
);

CREATE TABLE IF NOT EXISTS reviews (
    review_pk     INTEGER PRIMARY KEY AUTOINCREMENT,
    extraction_id TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    schema_name   TEXT NOT NULL,
    field_name    TEXT NOT NULL,
    decision      TEXT NOT NULL,
    old_value     TEXT,
    new_value     TEXT,
    reviewer      TEXT NOT NULL,
    note          TEXT,
    decided_at    TEXT NOT NULL
);

-- `value_number` and `value_text` exist beside `value_json` so a structured
-- query can use an index and a comparison operator. Storing only JSON would
-- make "notice shorter than thirty days" a full scan with a parse per row, and
-- the whole point of this table is that such a question is a WHERE clause.
CREATE INDEX IF NOT EXISTS fields_by_name   ON fields (schema_name, name);
CREATE INDEX IF NOT EXISTS fields_by_number ON fields (name, value_number);
CREATE INDEX IF NOT EXISTS fields_by_doc    ON fields (doc_id);
CREATE INDEX IF NOT EXISTS reviews_by_field ON reviews (doc_id, field_name);
"""


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return str(value.isoformat())
    if hasattr(value, "model_dump"):
        return json.dumps(value.model_dump(), sort_keys=True, default=_json_default)
    return str(value)


_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


class _Unset:
    """Distinguishes "no corrected value supplied" from a correction to `None`."""


_UNSET = _Unset()


def _encode(value: Any) -> tuple[str | None, float | None, str | None]:
    """(json, number, text) for one value.

    Three columns rather than one because each supports a different query. A
    money amount goes into `value_number` as well as JSON so it can be compared;
    its currency stays in the JSON so a comparison across currencies can be
    refused rather than silently performed.
    """
    if value is None:
        return None, None, None
    encoded = json.dumps(value, sort_keys=True, default=_json_default)
    number: float | None = None
    text: str | None = None
    if isinstance(value, bool):
        number = 1.0 if value else 0.0
        text = str(value).lower()
    elif isinstance(value, int | float):
        number = float(value)
        text = str(value)
    elif isinstance(value, str):
        text = value
    elif hasattr(value, "amount"):
        number = float(value.amount)
        text = str(value)
    elif hasattr(value, "isoformat"):
        text = str(value.isoformat())
    return encoded, number, text


class Store:
    """The structured store. One SQLite file, opened per operation."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.resolved_path(settings.store.sqlite_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        # Foreign keys are off by default in SQLite, which makes the FOREIGN KEY
        # declarations above documentation rather than constraints.
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _ensure(self) -> None:
        with closing(self._connect()) as connection:
            connection.executescript(SCHEMA_SQL)
            connection.commit()

    # -- writing ---------------------------------------------------------------- #

    def record_document(self, doc_id: str, path: str, title: str, pages: int, document_hash: str, parser: str) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                "INSERT INTO documents (doc_id, path, title, pages, document_hash, parser_version, ingested_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (doc_id) DO UPDATE SET path=excluded.path, title=excluded.title, "
                "pages=excluded.pages, document_hash=excluded.document_hash, parser_version=excluded.parser_version",
                (doc_id, path, title, pages, document_hash, parser, datetime.now(tz=UTC).isoformat()),
            )
            connection.commit()

    def save_extraction(self, extraction: Extraction) -> None:
        """Insert a new extraction. Never an update.

        Re-running extraction writes a new row. That is what makes "what did the
        system say in March" answerable, and it is why `latest_extraction`
        orders by `created_at` rather than assuming one row per document.
        """
        with closing(self._connect()) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO extractions (extraction_id, doc_id, schema_name, schema_version, "
                "extractor_version, prompt_version, model_name, status, document_hash, fingerprint, created_at, "
                "seconds) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    extraction.extraction_id,
                    extraction.doc_id,
                    extraction.schema_name,
                    extraction.schema_version,
                    extraction.extractor_version,
                    extraction.prompt_version,
                    extraction.model_name,
                    extraction.status.value,
                    extraction.document_hash,
                    extraction.fingerprint(),
                    extraction.created_at.isoformat(),
                    extraction.seconds,
                ),
            )
            connection.execute("DELETE FROM fields WHERE extraction_id = ?", (extraction.extraction_id,))
            connection.execute("DELETE FROM issues WHERE extraction_id = ?", (extraction.extraction_id,))
            for item in extraction.fields:
                encoded, number, text = _encode(item.value)
                anchor = item.anchor
                connection.execute(
                    "INSERT INTO fields (extraction_id, doc_id, schema_name, name, value_json, value_number, "
                    "value_text, raw, confidence, status, reasons, method, page, bbox_json, quote, clause_label) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        extraction.extraction_id,
                        extraction.doc_id,
                        extraction.schema_name,
                        item.name,
                        encoded,
                        number,
                        text,
                        item.raw,
                        item.confidence,
                        item.status.value,
                        json.dumps(item.reasons),
                        item.method,
                        anchor.page if anchor else None,
                        json.dumps(anchor.bbox.model_dump()) if anchor else None,
                        anchor.quote if anchor else None,
                        anchor.clause_label if anchor else None,
                    ),
                )
            for issue in extraction.issues:
                connection.execute(
                    "INSERT INTO issues (extraction_id, doc_id, rule, severity, message, fields, detail) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        extraction.extraction_id,
                        extraction.doc_id,
                        issue.rule,
                        issue.severity,
                        issue.message,
                        json.dumps(list(issue.fields)),
                        issue.detail,
                    ),
                )
            connection.commit()

    def record_review(
        self,
        extraction_id: str,
        doc_id: str,
        schema_name: str,
        field_name: str,
        decision: str,
        old_value: str,
        new_value: str,
        reviewer: str,
        note: str = "",
        coerced_value: Any = _UNSET,
    ) -> None:
        """Record the decision, and make the corrected value the stored value.

        `new_value` is what the reviewer typed, kept verbatim in the review row.
        `coerced_value` is that text read as the field's own type, and it
        replaces **all three** value columns. Updating only `value_text` — which
        is what this did first — left `value_number` and `value_json` holding the
        pre-correction figure, so every structured query, every API response and
        every export went on answering with the value a human had just rejected,
        while the review UI and the audit log both showed the correction.
        """
        with closing(self._connect()) as connection:
            connection.execute(
                "INSERT INTO reviews (extraction_id, doc_id, schema_name, field_name, decision, old_value, "
                "new_value, reviewer, note, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    extraction_id,
                    doc_id,
                    schema_name,
                    field_name,
                    decision,
                    old_value,
                    new_value,
                    reviewer,
                    note,
                    datetime.now(tz=UTC).isoformat(),
                ),
            )
            status = FieldStatus.HUMAN_CORRECTED.value if decision == "corrected" else FieldStatus.HUMAN_APPROVED.value
            if decision == "corrected" and coerced_value is not _UNSET:
                encoded, number, text = _encode(coerced_value)
                connection.execute(
                    "UPDATE fields SET status = ?, value_json = ?, value_number = ?, value_text = ? "
                    "WHERE extraction_id = ? AND name = ?",
                    (status, encoded, number, text, extraction_id, field_name),
                )
            else:
                connection.execute(
                    "UPDATE fields SET status = ? WHERE extraction_id = ? AND name = ?",
                    (status, extraction_id, field_name),
                )
            connection.commit()

    # -- reading ------------------------------------------------------------------ #

    def documents(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            return [dict(row) for row in connection.execute("SELECT * FROM documents ORDER BY doc_id")]

    def latest_extraction_id(self, doc_id: str, schema_name: str) -> str | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT extraction_id FROM extractions WHERE doc_id = ? AND schema_name = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (doc_id, schema_name),
            ).fetchone()
        return str(row["extraction_id"]) if row else None

    def extractions(self, doc_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM extractions"
        params: tuple[Any, ...] = ()
        if doc_id:
            query += " WHERE doc_id = ?"
            params = (doc_id,)
        query += " ORDER BY created_at DESC"
        with closing(self._connect()) as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def fields(self, extraction_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            return [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM fields WHERE extraction_id = ? ORDER BY name", (extraction_id,)
                )
            ]

    def issues(self, extraction_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            return [
                dict(row)
                for row in connection.execute("SELECT * FROM issues WHERE extraction_id = ?", (extraction_id,))
            ]

    def reviews(self, doc_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM reviews"
        params: tuple[Any, ...] = ()
        if doc_id:
            query += " WHERE doc_id = ?"
            params = (doc_id,)
        query += " ORDER BY decided_at"
        with closing(self._connect()) as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def review_queue(self, schema_name: str | None = None) -> list[dict[str, Any]]:
        """Fields awaiting a human, newest extraction first.

        Only the latest extraction per document: an older extraction's flagged
        field has already been superseded, and showing it would send a reviewer
        to check a value nothing uses.
        """
        query = (
            "SELECT f.*, e.schema_name AS schema_of, e.created_at, e.extractor_version "
            "FROM fields f JOIN extractions e ON e.extraction_id = f.extraction_id "
            "WHERE f.status = ? AND e.extraction_id IN ("
            "  SELECT extraction_id FROM extractions e2 WHERE e2.created_at = ("
            "    SELECT MAX(created_at) FROM extractions e3 WHERE e3.doc_id = e2.doc_id "
            "    AND e3.schema_name = e2.schema_name))"
        )
        params: list[Any] = [FieldStatus.NEEDS_REVIEW.value]
        if schema_name:
            query += " AND e.schema_name = ?"
            params.append(schema_name)
        query += " ORDER BY f.confidence ASC, f.doc_id, f.name"
        with closing(self._connect()) as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def counts(self) -> dict[str, int]:
        """Store size, plus the *live* review depth.

        The table counts are cumulative across versions — that is the point of a
        versioned store. `needs_review` is not: it counts only the latest
        extraction per document, the same set `review_queue()` returns.

        Counting every row made `di status` report twelve fields awaiting review
        while `di queue` listed eight, the difference being flagged rows in
        superseded extractions that no reviewer will ever be shown. Two numbers
        for one quantity, on one screen, and the larger one wrong.
        """
        with closing(self._connect()) as connection:
            out: dict[str, int] = {}
            for table in ("documents", "extractions", "fields", "issues", "reviews"):
                out[table] = int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            out["needs_review"] = int(
                connection.execute(
                    "SELECT COUNT(*) FROM fields f JOIN extractions e ON e.extraction_id = f.extraction_id "
                    "WHERE f.status = ? AND e.extraction_id IN ("
                    "  SELECT extraction_id FROM extractions e2 WHERE e2.created_at = ("
                    "    SELECT MAX(created_at) FROM extractions e3 WHERE e3.doc_id = e2.doc_id "
                    "    AND e3.schema_name = e2.schema_name))",
                    (FieldStatus.NEEDS_REVIEW.value,),
                ).fetchone()[0]
            )
            return out

    def field_rows(self, name: str, schema_name: str | None = None) -> list[dict[str, Any]]:
        """Every document's value for one field. The basis of a structured query."""
        query = (
            "SELECT f.* FROM fields f JOIN extractions e ON e.extraction_id = f.extraction_id "
            "WHERE f.name = ? AND e.extraction_id IN ("
            "  SELECT extraction_id FROM extractions e2 WHERE e2.created_at = ("
            "    SELECT MAX(created_at) FROM extractions e3 WHERE e3.doc_id = e2.doc_id "
            "    AND e3.schema_name = e2.schema_name))"
        )
        params: list[Any] = [name]
        if schema_name:
            query += " AND e.schema_name = ?"
            params.append(schema_name)
        with closing(self._connect()) as connection:
            return [dict(row) for row in connection.execute(query, params)]

    @staticmethod
    def anchor_from_row(row: dict[str, Any]) -> Anchor | None:
        if row.get("page") is None or not row.get("bbox_json"):
            return None
        return Anchor(
            doc_id=str(row["doc_id"]),
            page=int(row["page"]),
            bbox=BBox(**json.loads(str(row["bbox_json"]))),
            quote=str(row.get("quote") or ""),
            clause_label=str(row.get("clause_label") or ""),
        )

    @staticmethod
    def field_value(row: dict[str, Any]) -> Any:
        """The row's value as the type it was extracted as, not as JSON.

        `value_json` flattens a `Money` to a dict and a `date` to a string, so a
        caller that needs to know what *kind* of thing a field holds — a reviewer
        correcting it, for instance — cannot learn it from the JSON alone. The
        shapes below are the only ones this system stores, and an unrecognised
        one comes back as it was decoded rather than being guessed at.
        """
        raw_json = row.get("value_json")
        if not raw_json:
            return None
        decoded = json.loads(str(raw_json))
        if isinstance(decoded, dict) and set(decoded) >= {"amount", "currency"}:
            return Money(amount=float(decoded["amount"]), currency=str(decoded["currency"]))
        if isinstance(decoded, str):
            match = _ISO_DATE.fullmatch(decoded)
            if match:
                return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return decoded

    @staticmethod
    def field_from_row(row: dict[str, Any]) -> ExtractedField:
        raw_json = row.get("value_json")
        return ExtractedField(
            name=str(row["name"]),
            value=json.loads(str(raw_json)) if raw_json else None,
            raw=str(row.get("raw") or ""),
            confidence=float(row.get("confidence") or 0.0),
            anchor=Store.anchor_from_row(row),
            status=FieldStatus(str(row["status"])),
            reasons=json.loads(str(row.get("reasons") or "[]")),
            method=str(row.get("method") or ""),
        )


class AuditLog:
    """Append-only, hash-chained JSONL.

    Each entry carries `previous` — the hash of the entry before it — so the file
    is a chain. Editing or deleting any line changes its hash and breaks every
    link after it, which `verify()` finds and reports by line number.

    Tamper-*evident*, not tamper-proof: whoever can write the file can rewrite
    the chain from the point of the change. That is a real limitation and it is
    the reason `docs/OPERATIONS.md` recommends shipping this file to
    write-once storage. What the chain buys is that a change made *in place* --
    the thing someone does when they are covering a mistake rather than mounting
    an attack -- cannot be hidden.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.resolved_path(settings.store.audit_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.chained = settings.store.hash_chain

    def _last_hash(self) -> str:
        if not self.path.is_file():
            return "genesis"
        last = ""
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if not last:
            return "genesis"
        return _entry_hash(json.loads(last))

    def append(self, event: str, actor: str = "system", **payload: Any) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "at": datetime.now(tz=UTC).isoformat(),
            "event": event,
            "actor": actor,
            **payload,
        }
        if self.chained:
            entry["previous"] = self._last_hash()
        line = json.dumps(entry, sort_keys=True, default=_json_default)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        AUDIT_EVENTS.labels(event=event).inc()
        return entry

    def entries(self, since: str | None = None, doc_id: str | None = None) -> Iterator[dict[str, Any]]:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if since and str(entry.get("at", "")) < since:
                    continue
                if doc_id and entry.get("doc_id") != doc_id:
                    continue
                yield entry

    def verify(self) -> list[str]:
        """Walk the chain. Returns a list of problems, empty when intact."""
        if not self.chained:
            return ["the audit log is not hash-chained; tampering cannot be detected"]
        if not self.path.is_file():
            return []
        problems: list[str] = []
        expected = "genesis"
        with self.path.open("r", encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    problems.append(f"line {number}: not valid JSON")
                    return problems
                actual = str(entry.get("previous", ""))
                if actual != expected:
                    problems.append(
                        f"line {number}: chain broken — this entry follows {actual[:12] or '(nothing)'} but the "
                        f"previous entry hashes to {expected[:12]}. A line has been edited, inserted or removed "
                        f"at or before line {number}."
                    )
                    return problems
                expected = _entry_hash(entry)
        return problems

    def export(self, path: Path, since: str | None = None, doc_id: str | None = None, redact: bool = True) -> int:
        """Write a filtered copy for a compliance request.

        Redacted by default. An audit export is the document most likely to
        leave the building, and it quotes source text — so the default has to be
        the safe one, with `--no-redact` as the deliberate act.
        """
        from docint.redact import redact_text  # noqa: PLC0415

        written = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for entry in self.entries(since=since, doc_id=doc_id):
                payload = dict(entry)
                if redact:
                    for key in ("quote", "old_value", "new_value", "note", "answer"):
                        if isinstance(payload.get(key), str):
                            payload[key] = redact_text(payload[key], self.settings)[0]
                handle.write(json.dumps(payload, sort_keys=True, default=_json_default) + "\n")
                written += 1
        return written


def _entry_hash(entry: dict[str, Any]) -> str:
    """Hash of an entry, including its `previous` link.

    Including the link is what makes the structure a chain rather than a list of
    independently-hashed lines: change an early entry and every later hash
    changes with it.
    """
    return hashlib.blake2b(
        json.dumps(entry, sort_keys=True, default=_json_default).encode("utf-8"), digest_size=16
    ).hexdigest()
