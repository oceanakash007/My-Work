"""A read-only structured-data lookup over SQLite.

The agent is given a schema and writes a query. That is useful and it is also
the shape of every SQL injection ever written, except that here the untrusted
author is the model rather than an end user. The defences, in order of how
much they actually buy:

1. **The connection is opened read-only** (`file:...?mode=ro`, `immutable=1`)
   and SQLite itself refuses writes. This is the one that holds when the
   others are bypassed, because it is enforced below the parser.
2. **One statement only.** `sqlite3` executes a single statement per `execute`
   and raises on a second, which closes the classic `; DROP TABLE` tail. The
   check is made explicit anyway so the error message is the real reason.
3. **SELECT / WITH only**, checked on the first keyword after comments are
   stripped — comment-leading is how a naive prefix check is defeated.
4. **A row cap and a statement timeout**, because `SELECT * FROM big CROSS
   JOIN big` is a denial of service that is perfectly valid read-only SQL.
   The interrupt is what stops it; the cap is what stops the result from
   filling the model's context.

PRAGMA is refused explicitly: several pragmas write, and `PRAGMA
writable_schema=ON` is a documented path from "read-only-ish" to arbitrary
schema corruption on some builds.
"""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path
from typing import Any

from agentrag.logging_setup import get_logger
from agentrag.tools.base import ToolSpec

log = get_logger(__name__)

_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_FORBIDDEN = re.compile(
    r"\b(?:insert|update|delete|drop|alter|create|replace|truncate|attach|detach|vacuum|reindex|pragma)\b",
    re.I,
)


class SqlError(ValueError):
    pass


def _strip(sql: str) -> str:
    return _COMMENT.sub(" ", sql).strip().rstrip(";").strip()


def validate(sql: str) -> str:
    cleaned = _strip(sql)
    if not cleaned:
        raise SqlError("empty query")
    if ";" in cleaned:
        raise SqlError("only a single statement is allowed")
    first = cleaned.split(None, 1)[0].lower()
    if first not in {"select", "with"}:
        raise SqlError(f"only SELECT queries are allowed, got {first.upper()!r}")
    match = _FORBIDDEN.search(cleaned)
    if match:
        raise SqlError(f"{match.group(0).upper()} is not allowed in a read-only query")
    return cleaned


class SqlLookup:
    """Query the warehouse. Read-only, single statement, bounded rows."""

    def __init__(self, path: Path, row_limit: int = 200, statement_seconds: float = 3.0) -> None:
        self._path = path
        self._row_limit = row_limit
        self._statement_seconds = statement_seconds
        self._schema_cache: str | None = None

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="sql",
            description=(f"Run a read-only SQL SELECT against the internal warehouse. Schema:\n{self.schema()}"),
            arguments={
                "query": "a single SELECT statement, with ? placeholders for any literal values",
                "params": "values for the ? placeholders, in order",
            },
            required=("query",),
        )

    def _connect(self) -> sqlite3.Connection:
        if not self._path.exists():
            raise SqlError(f"no warehouse at {self._path}")
        # immutable=1 tells SQLite the file will not change, which lets it skip
        # locking entirely -- correct here and it also removes the write path.
        uri = f"file:{self._path}?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=self._statement_seconds)

    def schema(self) -> str:
        if self._schema_cache is not None:
            return self._schema_cache
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
        except (sqlite3.Error, SqlError) as exc:
            return f"(schema unavailable: {exc})"
        lines = []
        for name, sql in rows:
            columns = re.sub(r"\s+", " ", (sql or "")).strip()
            lines.append(f"  {name}: {columns}")
        self._schema_cache = "\n".join(lines) or "  (no tables)"
        return self._schema_cache

    def run(self, **kwargs: Any) -> str:
        cleaned = validate(str(kwargs["query"]))
        # Literals are bound, never interpolated. The caller here is the agent
        # rather than an end user, but "the caller is trusted" is the premise
        # every injection bug is built on -- and a value lifted out of a user's
        # question ("how many people work in Engineering?") is user input
        # however indirectly it arrived.
        raw = kwargs.get("params") or ()
        params = tuple(str(p) for p in raw) if isinstance(raw, list | tuple) else (str(raw),)
        if cleaned.count("?") != len(params):
            raise SqlError(f"query has {cleaned.count('?')} placeholder(s) but {len(params)} parameter(s) were given")
        connection = self._connect()
        # A wall-clock interrupt on the statement. sqlite3's own `timeout`
        # covers lock acquisition, not execution: a runaway CROSS JOIN holds
        # no locks and would run to the tool timeout otherwise.
        timer = threading.Timer(self._statement_seconds, connection.interrupt)
        timer.start()
        try:
            connection.row_factory = sqlite3.Row
            cursor = connection.execute(cleaned, params)
            rows = cursor.fetchmany(self._row_limit + 1)
            columns = [d[0] for d in cursor.description or []]
        except sqlite3.OperationalError as exc:
            raise SqlError(f"{exc}") from exc
        finally:
            timer.cancel()
            connection.close()

        truncated = len(rows) > self._row_limit
        rows = rows[: self._row_limit]
        if not rows:
            return "0 rows"
        header = " | ".join(columns)
        body = "\n".join(" | ".join("" if r[c] is None else str(r[c]) for c in columns) for r in rows)
        note = f"\n({self._row_limit} row limit reached; result truncated)" if truncated else ""
        return f"{header}\n{body}\n{len(rows)} row(s){note}"
