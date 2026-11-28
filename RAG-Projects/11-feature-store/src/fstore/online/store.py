"""The online store: the latest knowable value per entity, and how old it is.

SQLite, keyed by (view, entity key). A production deployment puts Redis or
DynamoDB here; the interface is the four methods below and the semantics are what
matter:

* **One row per (view, key).** The online store answers "now", so it keeps no
  history. History is the offline source's job, and duplicating it here is how the
  two drift.
* **Every row carries both timestamps.** `event_time` so freshness can be
  computed, `created_time` so a materialisation can refuse to overwrite a value
  with an *older* statement — which happens whenever a backfill runs after a
  nightly job.
* **Age is measured against `event_time`, not against the write.** A value
  rewritten unchanged at 03:00 is not fresher than it was; a store that measured
  freshness by write time would report a stalled pipeline as healthy for as long
  as it kept rewriting the same number.

The breaker and the retry are here rather than in the serving layer because the
thing that fails is this store, and a caller that has to remember to wrap it is a
caller that will forget.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from fstore.logging_setup import get_logger
from fstore.models import Freshness, ServedValue, ValueType
from fstore.settings import Settings
from fstore.telemetry import BREAKER, MATERIALISED, ONLINE_AGE

log = get_logger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS online_values (
    view          TEXT    NOT NULL,
    entity_key    TEXT    NOT NULL,
    feature       TEXT    NOT NULL,
    value_json    TEXT,
    event_time    TEXT    NOT NULL,
    created_time  TEXT    NOT NULL,
    written_at    TEXT    NOT NULL,
    view_version  TEXT    NOT NULL,
    PRIMARY KEY (view, entity_key, feature)
);

-- Serving reads every feature of a view for one key, so that is the index.
CREATE INDEX IF NOT EXISTS online_by_key ON online_values (view, entity_key);

-- `written_at` is recorded but never used for freshness. It answers "when did the
-- materialisation last touch this", which is an operational question, and it is
-- deliberately not the answer to "how old is this value" -- a pipeline rewriting
-- the same number every night would otherwise look permanently healthy.
CREATE TABLE IF NOT EXISTS materialisations (
    view          TEXT NOT NULL,
    as_of         TEXT NOT NULL,
    rows          INTEGER NOT NULL,
    skipped_older INTEGER NOT NULL DEFAULT 0,
    view_version  TEXT NOT NULL,
    finished_at   TEXT NOT NULL
);
"""


class OnlineStoreUnavailableError(RuntimeError):
    """The online store could not be reached, or its breaker is open."""


@dataclass
class Breaker:
    """Stop hammering a store that is down; probe it occasionally.

    Deliberately not a library. Three lines of state — a failure count, a
    threshold, a reset window — is the whole idea, and a dependency for it buys
    configuration surface rather than reliability.
    """

    threshold: int
    reset_seconds: float
    failures: int = 0
    opened_at: float | None = field(default=None)

    @property
    def open(self) -> bool:
        if self.opened_at is None:
            return False
        # Half-open once the window has passed: let one call through. If it fails,
        # `record_failure` puts the breaker straight back to open rather than
        # starting the count again, so a store that is still down is probed once per
        # window instead of once per `threshold` calls.
        return time.monotonic() - self.opened_at < self.reset_seconds

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold or self.opened_at is not None:
            self.opened_at = time.monotonic()
            BREAKER.set(1)

    def record_success(self) -> None:
        self.failures = 0
        if self.opened_at is not None:
            self.opened_at = None
            BREAKER.set(0)
            log.info("online_breaker_closed")


def _encode(value: Any) -> str:
    import json  # noqa: PLC0415

    return json.dumps(value)


def _decode(blob: str | None) -> Any:
    import json  # noqa: PLC0415

    return None if blob is None else json.loads(blob)


class OnlineStore:
    """Latest-value storage with freshness, retries and a breaker."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.path = settings.resolved_path(settings.online.sqlite_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.breaker = Breaker(
            threshold=settings.online.breaker_failures,
            reset_seconds=settings.online.breaker_reset_seconds,
        )
        self._fail_next = 0
        """Injected failures, for the resilience tests. A test that cannot make
        the store fail cannot check what happens when it does, and monkeypatching
        sqlite3 from a test tests sqlite3."""
        with closing(self._connect()) as connection:
            connection.executescript(SCHEMA)
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5.0)
        connection.row_factory = sqlite3.Row
        return connection

    def fail_next(self, count: int) -> None:
        self._fail_next = count

    def _guarded(self, operation: str, work: Any) -> Any:
        """Retry with backoff, then trip the breaker. One place, every call.

        The retry is bounded and the backoff is small: an online feature read
        happens inside a request that has a latency budget, and a store that
        retries for a second has turned a fast failure into a slow one.
        """
        if self.breaker.open:
            raise OnlineStoreUnavailableError(f"{operation}: online store breaker is open")
        attempts = self.settings.online.retry_attempts
        delay = self.settings.online.retry_base_seconds
        last: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                if self._fail_next > 0:
                    self._fail_next -= 1
                    raise sqlite3.OperationalError("injected failure")
                result = work()
            except sqlite3.Error as exc:
                last = exc
                log.warning("online_store_error", operation=operation, attempt=attempt, error=str(exc)[:120])
                if attempt < attempts:
                    time.sleep(delay)
                    delay *= 2
                continue
            else:
                self.breaker.record_success()
                return result
        self.breaker.record_failure()
        raise OnlineStoreUnavailableError(f"{operation} failed after {attempts} attempt(s): {last}")

    # -- writing ------------------------------------------------------------------ #

    def write(
        self,
        view: str,
        view_version: str,
        rows: list[dict[str, Any]],
        *,
        as_of: datetime,
    ) -> dict[str, int]:
        """Upsert the latest values, refusing to move a value *backwards*.

        The `WHERE excluded.created_time >= online_values.created_time` clause is
        the load-bearing part. A backfill for last Tuesday, run after tonight's
        job, carries an older `created_time`; without the guard it would overwrite
        tonight's value and serving would silently regress by a week. With it, the
        backfill writes only where nothing newer exists, and the count of skipped
        rows is recorded so a surprisingly large number is visible.
        """

        def work() -> dict[str, int]:
            written = skipped = 0
            now = datetime.now(tz=UTC).isoformat()
            with closing(self._connect()) as connection:
                for row in rows:
                    cursor = connection.execute(
                        "INSERT INTO online_values "
                        "(view, entity_key, feature, value_json, event_time, created_time, written_at, "
                        " view_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                        "ON CONFLICT (view, entity_key, feature) DO UPDATE SET "
                        "  value_json = excluded.value_json, "
                        "  event_time = excluded.event_time, "
                        "  created_time = excluded.created_time, "
                        "  written_at = excluded.written_at, "
                        "  view_version = excluded.view_version "
                        "WHERE excluded.created_time >= online_values.created_time",
                        (
                            view,
                            str(row["entity_key"]),
                            str(row["feature"]),
                            _encode(row["value"]),
                            _isoformat(row["event_time"]),
                            _isoformat(row["created_time"]),
                            now,
                            view_version,
                        ),
                    )
                    if cursor.rowcount:
                        written += 1
                    else:
                        skipped += 1
                connection.execute(
                    "INSERT INTO materialisations (view, as_of, rows, skipped_older, view_version, "
                    "finished_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (view, _isoformat(as_of), written, skipped, view_version, now),
                )
                connection.commit()
            MATERIALISED.labels(view=view).inc(written)
            if skipped:
                log.info(
                    "materialise_skipped_older",
                    view=view,
                    skipped=skipped,
                    detail="a row carried an older created_time than the stored value; "
                    "usually a backfill running after a nightly job",
                )
            return {"written": written, "skipped_older": skipped}

        return dict(self._guarded("write", work))

    # -- reading ------------------------------------------------------------------ #

    def read(
        self,
        view: str,
        keys: list[str],
        features: list[str],
        *,
        as_of: datetime,
        stale_after: timedelta,
        dtypes: dict[str, ValueType] | None = None,
    ) -> dict[str, dict[str, ServedValue]]:
        """Values for several keys at once, each labelled with its freshness.

        Batched because a serving request scores a basket, and one query per
        (key, feature) is how a 3ms feature lookup becomes 300ms.
        """

        def work() -> dict[str, dict[str, ServedValue]]:
            out: dict[str, dict[str, ServedValue]] = {key: {} for key in keys}
            if not keys or not features:
                return out
            key_marks = ",".join("?" for _ in keys)
            feature_marks = ",".join("?" for _ in features)
            with closing(self._connect()) as connection:
                cursor = connection.execute(
                    f"SELECT entity_key, feature, value_json, event_time, created_time "  # noqa: S608
                    f"FROM online_values WHERE view = ? AND entity_key IN ({key_marks}) "
                    f"AND feature IN ({feature_marks})",
                    (view, *keys, *features),
                )
                for row in cursor:
                    event_time = datetime.fromisoformat(str(row["event_time"]))
                    created_time = datetime.fromisoformat(str(row["created_time"]))
                    age = (as_of - event_time).total_seconds()
                    value = _decode(row["value_json"])
                    dtype = (dtypes or {}).get(str(row["feature"]))
                    out[str(row["entity_key"])][str(row["feature"])] = ServedValue(
                        reference=f"{view}:{row['feature']}",
                        value=value if dtype is None else dtype.coerce(value),
                        event_time=event_time,
                        created_time=created_time,
                        freshness=Freshness.FRESH if age <= stale_after.total_seconds() else Freshness.STALE,
                        age_seconds=round(age, 3),
                    )
            return out

        return dict(self._guarded("read", work))

    def oldest(self, view: str) -> datetime | None:
        def work() -> datetime | None:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT MIN(event_time) AS oldest FROM online_values WHERE view = ?", (view,)
                ).fetchone()
            if row is None or row["oldest"] is None:
                return None
            return datetime.fromisoformat(str(row["oldest"]))

        value: datetime | None = self._guarded("oldest", work)
        if value is not None:
            ONLINE_AGE.labels(view=view).set((datetime.now(tz=UTC) - value).total_seconds())
        return value

    def stats(self) -> dict[str, Any]:
        def work() -> dict[str, Any]:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT view, COUNT(*) AS values_stored, COUNT(DISTINCT entity_key) AS keys, "
                    "MIN(event_time) AS oldest, MAX(event_time) AS newest, "
                    "MAX(view_version) AS view_version FROM online_values GROUP BY view"
                ).fetchall()
                runs = connection.execute(
                    "SELECT view, COUNT(*) AS runs, MAX(finished_at) AS last_run, "
                    "SUM(skipped_older) AS skipped_older FROM materialisations GROUP BY view"
                ).fetchall()
            merged: dict[str, Any] = {}
            for row in rows:
                merged[str(row["view"])] = {
                    "values_stored": int(row["values_stored"]),
                    "keys": int(row["keys"]),
                    "oldest_event_time": row["oldest"],
                    "newest_event_time": row["newest"],
                    "view_version": row["view_version"],
                }
            for row in runs:
                merged.setdefault(str(row["view"]), {})["materialisations"] = int(row["runs"])
                merged[str(row["view"])]["last_materialised"] = row["last_run"]
                merged[str(row["view"])]["skipped_older_total"] = int(row["skipped_older"] or 0)
            return merged

        return dict(self._guarded("stats", work))

    def clear_view(self, view: str) -> None:
        """Drop one view's rows. For re-materialising at an *earlier* instant.

        Needed because `write` refuses to move a value backwards: a materialisation
        carrying an older `created_time` than the stored one is skipped, which is
        exactly right for production (a backfill must not undo tonight's job) and
        exactly wrong for asking "what would serving have held at 03:00?". Without
        this, a skew check at an earlier instant compares an offline answer for
        03:00 against an online answer for midday and reports every key as skewed.

        Not a production operation. It exists for the evaluation harness and for
        rebuilding a view whose definition changed, and both of those say so.
        """

        def work() -> None:
            with closing(self._connect()) as connection:
                connection.execute("DELETE FROM online_values WHERE view = ?", (view,))
                connection.commit()

        self._guarded("clear_view", work)

    def clear(self) -> None:
        def work() -> None:
            with closing(self._connect()) as connection:
                connection.execute("DELETE FROM online_values")
                connection.execute("DELETE FROM materialisations")
                connection.commit()

        self._guarded("clear", work)


def _isoformat(value: Any) -> str:
    """Timestamps are stored as ISO-8601 with an offset, always.

    SQLite has no timestamp type, so the format is the contract. A naive string
    here would compare wrongly against an aware one on read, which is the same
    bug this repository's join is built to avoid -- and it would be invisible until
    a deployment in a non-UTC timezone.
    """
    import pandas as pd  # noqa: PLC0415

    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC").to_pydatetime().isoformat()
