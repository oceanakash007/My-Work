"""Checkpoint retention.

LangGraph's savers persist a checkpoint after every node and expire nothing.
That is the right default for a library — it cannot know what your data
retention policy is — and it is a production incident waiting to happen: a
service running for a month accumulates a row per node per turn per
conversation, forever, and the first symptom is the SQLite file filling the
disk or the Postgres table making every write slow.

So retention is ours to implement. `prune` deletes threads whose most recent
checkpoint is older than `memory.ttl_hours`, by thread rather than by row: half
a conversation is worse than none, because the graph will resume from a state
whose history has holes in it.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from lcagent.logging_setup import get_logger
from lcagent.settings import Settings
from lcagent.telemetry import CHECKPOINTS

log = get_logger(__name__)


@dataclass
class PruneReport:
    threads_examined: int = 0
    threads_deleted: int = 0
    rows_deleted: int = 0
    bytes_before: int = 0
    bytes_after: int = 0
    dry_run: bool = False

    def dump(self) -> dict[str, object]:
        return {
            "threads_examined": self.threads_examined,
            "threads_deleted": self.threads_deleted,
            "rows_deleted": self.rows_deleted,
            "bytes_before": self.bytes_before,
            "bytes_after": self.bytes_after,
            "dry_run": self.dry_run,
        }


def _tables(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return [row[0] for row in rows]


def checkpoint_stats(settings: Settings) -> dict[str, object]:
    path = settings.resolved_path(settings.memory.sqlite_path)
    if settings.memory.checkpointer != "sqlite" or not path.is_file():
        return {"checkpointer": settings.memory.checkpointer, "threads": 0, "rows": 0, "bytes": 0}
    with sqlite3.connect(path) as connection:
        if "checkpoints" not in _tables(connection):
            return {"checkpointer": "sqlite", "threads": 0, "rows": 0, "bytes": path.stat().st_size}
        rows = connection.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        threads = connection.execute("SELECT COUNT(DISTINCT thread_id) FROM checkpoints").fetchone()[0]
    CHECKPOINTS.set(rows)
    return {"checkpointer": "sqlite", "threads": threads, "rows": rows, "bytes": path.stat().st_size}


def prune(settings: Settings, dry_run: bool = False, ttl_hours: int | None = None) -> PruneReport:
    """Delete whole threads whose last activity is older than the TTL."""
    report = PruneReport(dry_run=dry_run)
    if settings.memory.checkpointer != "sqlite":
        log.warning("prune_skipped", checkpointer=settings.memory.checkpointer)
        return report

    path = settings.resolved_path(settings.memory.sqlite_path)
    if not path.is_file():
        return report
    report.bytes_before = path.stat().st_size
    cutoff = time.time() - (ttl_hours or settings.memory.ttl_hours) * 3600

    with sqlite3.connect(path) as connection:
        tables = _tables(connection)
        if "checkpoints" not in tables:
            return report

        # The saver's schema has no timestamp column, so recency comes from the
        # checkpoint id, which is a UUIDv6-style monotonic id: lexically
        # ordered by time. `MAX(checkpoint_id)` per thread is therefore its
        # last activity, and the mapping from id to wall clock is what
        # `_checkpoint_time` does.
        rows = connection.execute("SELECT thread_id, MAX(checkpoint_id) FROM checkpoints GROUP BY thread_id").fetchall()
        report.threads_examined = len(rows)
        stale = [thread for thread, latest in rows if _checkpoint_time(latest) < cutoff]

        if not stale:
            report.bytes_after = report.bytes_before
            return report
        if dry_run:
            report.threads_deleted = len(stale)
            report.bytes_after = report.bytes_before
            log.info("prune_dry_run", threads=len(stale))
            return report

        placeholders = ",".join("?" for _ in stale)
        for table in ("checkpoints", "writes", "checkpoint_blobs", "checkpoint_writes"):
            if table not in tables:
                continue
            cursor = connection.execute(f"DELETE FROM {table} WHERE thread_id IN ({placeholders})", stale)  # noqa: S608
            report.rows_deleted += cursor.rowcount if cursor.rowcount > 0 else 0
        report.threads_deleted = len(stale)
        connection.commit()

    # VACUUM outside the transaction, and only when something was deleted:
    # SQLite does not return freed pages to the filesystem without it, so the
    # file keeps its high-water mark and the disk alert never clears.
    with sqlite3.connect(path) as connection:
        connection.execute("VACUUM")
    report.bytes_after = path.stat().st_size
    log.info("pruned", **report.dump())
    return report


def _checkpoint_time(checkpoint_id: str) -> float:
    """Wall-clock seconds for a checkpoint id, or 0 when it cannot be read.

    Returning 0 for an unparseable id means "very old", which would delete it.
    That is the wrong default for data, so the caller's cutoff comparison is
    against a *parsed* timestamp only — `_parse` returns `time.time()` (i.e.
    "just now", never pruned) when the format is not what we expect. An id
    format we do not understand is a reason to keep data, not to delete it.
    """
    return _parse(checkpoint_id)


def _parse(checkpoint_id: str) -> float:
    try:
        from uuid import UUID  # noqa: PLC0415

        parsed = UUID(str(checkpoint_id))
    except (ValueError, AttributeError, TypeError):
        return time.time()
    if parsed.version != 6:
        return time.time()
    # UUIDv6: 60-bit timestamp in 100ns intervals since 1582-10-15.
    timestamp = (parsed.int >> 64) & 0x0FFF_FFFF_FFFF_FFFF
    gregorian_offset = 0x01B2_1DD2_1381_4000
    return (timestamp - gregorian_offset) / 1e7


def prune_path(settings: Settings) -> Path:
    return settings.resolved_path(settings.memory.sqlite_path)
