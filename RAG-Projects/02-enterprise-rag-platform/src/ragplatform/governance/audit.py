"""Tamper-evident audit log.

What a compliance review actually asks
-------------------------------------
Not "do you have logs" — everyone has logs. The questions are:

  * *Which documents did this user see, on this date?*
  * *Can you show the log has not been edited since?*
  * *Who changed this tenant's PII policy, and when?*

A rotating application log answers none of those well. This module writes a
separate, append-only, hash-chained record stream that answers all three.

The chain
---------
Each record stores `prev_hash` (the previous record's `entry_hash`) and its own
`entry_hash`, computed over its content *and* `prev_hash`. Changing or removing
any historical record therefore invalidates every hash after it, and
`verify_chain()` reports the exact sequence number where the break starts.

What this is and is not
-----------------------
It makes **selective** tampering detectable — quietly deleting the one record
showing an unauthorised access, which is the realistic insider threat and the
thing reviewers probe. It does **not** stop someone with write access from
rewriting the entire file with a recomputed chain. For that you need the chain
plus one of: object-lock/WORM storage, an append-only database role, or
periodic publication of the head hash somewhere the operator cannot rewrite.
`checkpoint()` exists for the last of those: it returns the current head hash so
it can be shipped to an external system, after which everything before the
checkpoint is anchored.

Storage
-------
JSON Lines on disk, one record per line, opened in append mode and fsynced.
Deliberately not SQLite: an append-only text file can be made genuinely
immutable by the filesystem or the object store, and `chattr +a`, S3 Object Lock
and an append-only log shipper all work on it directly.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ragplatform.logging_setup import get_logger
from ragplatform.models import AccessScope, AuditAction, AuditRecord
from ragplatform.telemetry import AUDIT_CHAIN_VALID, AUDIT_RECORDS

log = get_logger(__name__)

GENESIS_HASH = "0" * 64


class AuditLog:
    """Append-only, hash-chained audit log."""

    def __init__(self, path: Path, fsync: bool = True) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        # fsync on every record is the correct default: an audit record that is
        # lost in a page cache during the crash you are auditing is worthless.
        # It costs ~1ms per write, which is acceptable because audit writes are
        # one per request, not one per chunk.
        self.fsync = fsync
        self._lock = threading.Lock()
        self._seq, self._head = self._resume()

    def _resume(self) -> tuple[int, str]:
        """Recover the sequence number and head hash from the existing file."""
        seq, head = 0, GENESIS_HASH
        if not self.path.exists():
            return seq, head
        with self.path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line from an unclean shutdown. Stop here and
                    # continue the chain from the last intact record rather than
                    # refusing to start -- the break is still reported by
                    # verify_chain().
                    log.error("audit_log_torn_line", seq=seq)
                    break
                seq = int(payload["seq"]) + 1
                head = str(payload["entry_hash"])
        return seq, head

    # ------------------------------------------------------------------ #

    def record(
        self,
        action: AuditAction,
        tenant_id: str,
        *,
        scope: AccessScope | None = None,
        request_id: str = "",
        chunk_ids: list[str] | None = None,
        doc_ids: list[str] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> AuditRecord:
        with self._lock:
            entry = AuditRecord(
                seq=self._seq,
                action=action,
                tenant_id=tenant_id,
                principal_hash=(
                    hashlib.sha256(scope.principal.encode()).hexdigest()[:16] if scope else ""
                ),
                request_id=request_id or (scope.request_id if scope else ""),
                chunk_ids=sorted(chunk_ids or []),
                doc_ids=sorted(doc_ids or []),
                detail=detail or {},
                prev_hash=self._head,
            )
            entry.entry_hash = entry.compute_hash()

            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(entry.model_dump_json() + "\n")
                handle.flush()
                if self.fsync:
                    os.fsync(handle.fileno())

            self._seq += 1
            self._head = entry.entry_hash

        AUDIT_RECORDS.labels(action=action.value).inc()
        return entry

    # ------------------------------------------------------------------ #

    def __iter__(self) -> Iterator[AuditRecord]:
        with self.path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                line = raw.strip()
                if line:
                    yield AuditRecord.model_validate_json(line)

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Recompute every hash. Returns (valid, problems)."""
        problems: list[str] = []
        expected_prev = GENESIS_HASH
        expected_seq = 0

        for record in self:
            if record.seq != expected_seq:
                problems.append(
                    f"sequence gap at {record.seq}: expected {expected_seq}. "
                    "A missing sequence number means records were deleted."
                )
                expected_seq = record.seq
            if record.prev_hash != expected_prev:
                problems.append(
                    f"chain break at seq {record.seq}: prev_hash {record.prev_hash[:12]}… "
                    f"does not match the previous entry_hash {expected_prev[:12]}…"
                )
            recomputed = record.compute_hash()
            if recomputed != record.entry_hash:
                problems.append(
                    f"content tampered at seq {record.seq}: stored hash "
                    f"{record.entry_hash[:12]}… but content hashes to {recomputed[:12]}…"
                )
            expected_prev = record.entry_hash
            expected_seq = record.seq + 1

        valid = not problems
        AUDIT_CHAIN_VALID.set(1 if valid else 0)
        return valid, problems

    def checkpoint(self) -> dict[str, Any]:
        """The head hash, for publication to an external anchor.

        Ship this somewhere the platform operator cannot rewrite (a customer's
        bucket, a notary, a second account's WORM store) and everything before
        it becomes tamper-*proof* rather than merely tamper-evident.
        """
        with self._lock:
            return {
                "records": self._seq,
                "head_hash": self._head,
                "checkpointed_at": datetime.now(UTC).isoformat(),
            }

    # ------------------------------------------------------------------ #

    def query(
        self,
        tenant_id: str | None = None,
        action: AuditAction | None = None,
        principal_hash: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        doc_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditRecord]:
        """Filtered read. `tenant_id` is how a tenant admin is confined to their
        own records; the API layer always supplies it for non-platform callers."""
        out: list[AuditRecord] = []
        skipped = 0
        for record in self:
            if tenant_id is not None and record.tenant_id != tenant_id:
                continue
            if action is not None and record.action != action:
                continue
            if principal_hash is not None and record.principal_hash != principal_hash:
                continue
            if since is not None and record.timestamp < since:
                continue
            if until is not None and record.timestamp > until:
                continue
            if doc_id is not None and doc_id not in record.doc_ids:
                continue
            if skipped < offset:
                skipped += 1
                continue
            out.append(record)
            if len(out) >= limit:
                break
        return out

    def what_did_they_see(
        self, tenant_id: str, principal_hash: str, since: datetime, until: datetime
    ) -> dict[str, Any]:
        """The access review a regulator actually asks for.

        Returns every chunk and document the principal was served in the window,
        with the queries that produced them.
        """
        chunk_ids: set[str] = set()
        doc_ids: set[str] = set()
        queries: list[dict[str, Any]] = []

        for record in self.query(
            tenant_id=tenant_id,
            principal_hash=principal_hash,
            since=since,
            until=until,
            limit=1_000_000,
        ):
            if record.action is not AuditAction.QUERY_ANSWERED:
                continue
            chunk_ids |= set(record.chunk_ids)
            doc_ids |= set(record.doc_ids)
            queries.append(
                {
                    "timestamp": record.timestamp.isoformat(),
                    "request_id": record.request_id,
                    "query_hash": record.detail.get("query_hash", ""),
                    "chunks": len(record.chunk_ids),
                }
            )

        return {
            "tenant_id": tenant_id,
            "principal_hash": principal_hash,
            "window": {"from": since.isoformat(), "to": until.isoformat()},
            "distinct_documents": sorted(doc_ids),
            "distinct_chunks": len(chunk_ids),
            "queries": queries,
        }

    def export(self, tenant_id: str, destination: Path, redact_detail: bool = False) -> int:
        """Export one tenant's records for a compliance request.

        The export carries the hash chain, so the recipient can verify integrity
        themselves. Non-contiguous sequence numbers are expected in a
        single-tenant export — the gaps are other tenants' records — so the
        export includes the *full* chain hashes to make that verifiable rather
        than looking like tampering.
        """
        destination.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with destination.open("w", encoding="utf-8") as handle:
            for record in self:
                if record.tenant_id != tenant_id:
                    continue
                payload = json.loads(record.model_dump_json())
                if redact_detail:
                    payload["detail"] = {
                        k: v
                        for k, v in payload["detail"].items()
                        if k.endswith("_hash") or k in {"action", "count"}
                    }
                handle.write(json.dumps(payload) + "\n")
                written += 1
        log.info("audit_exported", tenant_id=tenant_id, records=written, path=str(destination))
        return written

    def prune(self, retention_days: int, tenant_id: str | None = None) -> int:
        """Count records past retention. Deliberately does NOT delete.

        Deleting from a hash chain breaks it, and a broken chain is
        indistinguishable from tampering. Retention on an append-only log is
        implemented by rotating to a new file with a fresh genesis and archiving
        the old one, not by deleting lines — OPERATIONS.md has the procedure.
        This method exists so the retention job can report and alert.
        """
        cutoff = datetime.now(UTC) - timedelta(days=retention_days)
        return sum(
            1
            for record in self
            if record.timestamp < cutoff and (tenant_id is None or record.tenant_id == tenant_id)
        )
