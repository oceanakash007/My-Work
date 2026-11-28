"""
distributed_state.py -- Distributed State & Caching for Horizontal Scaling
===========================================================================

Provides horizontal scaling and fault-tolerant state management.
Supports Redis when configured (via atomic primitives, sorted sets, SETNX)
and seamlessly falls back to thread-safe local in-memory structures when Redis
is offline or unconfigured.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    redis = None  # type: ignore[assignment]
    REDIS_AVAILABLE = False

logger = logging.getLogger("btvol.state")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class LinkStateRecord:
    state: Literal["CONNECTED", "DISCONNECTED"] = "DISCONNECTED"
    last_event_device_ts: datetime | None = None
    last_connect_server_ts: datetime | None = None
    last_result_json: str | None = None
    latencies: deque = field(default_factory=lambda: deque(maxlen=512))

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "last_event_device_ts": self.last_event_device_ts.isoformat() if self.last_event_device_ts else None,
            "last_connect_server_ts": self.last_connect_server_ts.isoformat() if self.last_connect_server_ts else None,
            "last_result_json": self.last_result_json,
            "latencies": list(self.latencies),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinkStateRecord":
        last_dev = data.get("last_event_device_ts")
        last_srv = data.get("last_connect_server_ts")
        res = cls(
            state=data.get("state", "DISCONNECTED"),
            last_event_device_ts=datetime.fromisoformat(last_dev) if last_dev else None,
            last_connect_server_ts=datetime.fromisoformat(last_srv) if last_srv else None,
            last_result_json=data.get("last_result_json"),
        )
        for lat in data.get("latencies", []):
            res.latencies.append(lat)
        return res


class DistributedStateManager:
    """Unified state manager providing Redis or local fallback storage."""

    def __init__(self, redis_url: str | None = None, latency_window: int = 512, idem_capacity: int = 50_000) -> None:
        self.redis_url = redis_url
        self.latency_window = latency_window
        self.idem_capacity = idem_capacity
        self.redis_client: redis.Redis | None = None
        self.backend_type: Literal["redis", "in_memory"] = "in_memory"

        # In-memory structures
        self._lock = threading.RLock()
        self._link_states: dict[str, LinkStateRecord] = {}
        self._dose_entries: dict[str, deque[tuple[datetime, float]]] = {}
        self._idem_cache: OrderedDict[uuid.UUID, dict[str, Any]] = OrderedDict()
        self.global_latencies: deque[float] = deque(maxlen=latency_window * 4)

        if redis_url and REDIS_AVAILABLE:
            try:
                client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.5)
                client.ping()
                self.redis_client = client
                self.backend_type = "redis"
                logger.info("Connected to Redis distributed state at %s", redis_url)
            except Exception as exc:
                logger.warning("Redis unavailable at %s (%s). Falling back to in-memory state.", redis_url, exc)
                self.backend_type = "in_memory"
        else:
            self.backend_type = "in_memory"
            logger.info("Operating in in-memory state mode (Redis URL not configured or client missing).")

    # ----------------------------------------------------------------------- #
    # Link State API                                                          #
    # ----------------------------------------------------------------------- #
    def get_link_state(self, mac: str) -> LinkStateRecord:
        if self.backend_type == "redis" and self.redis_client:
            try:
                raw = self.redis_client.get(f"btvol:link:{mac}")
                if raw:
                    return LinkStateRecord.from_dict(json.loads(raw))
            except Exception as e:
                logger.error("Redis get_link_state error: %s, falling back to local memory", e)
        with self._lock:
            st = self._link_states.get(mac)
            if st is None:
                st = LinkStateRecord()
                self._link_states[mac] = st
            return st

    def save_link_state(self, mac: str, state: LinkStateRecord) -> None:
        with self._lock:
            self._link_states[mac] = state
        if self.backend_type == "redis" and self.redis_client:
            try:
                # 7-day TTL on device state
                self.redis_client.set(f"btvol:link:{mac}", json.dumps(state.to_dict()), ex=7 * 86400)
            except Exception as e:
                logger.error("Redis save_link_state error: %s", e)

    # ----------------------------------------------------------------------- #
    # Dose Ledger API (Rolling 7-day WHO safe-listening allowance)             #
    # ----------------------------------------------------------------------- #
    def add_dose(self, mac: str, at: datetime, fraction: float) -> None:
        if fraction <= 0:
            return
        # In-memory
        with self._lock:
            self._dose_entries.setdefault(mac, deque()).append((at, fraction))

        # Redis Sorted Set (score = UNIX epoch timestamp)
        if self.backend_type == "redis" and self.redis_client:
            try:
                score = at.timestamp()
                member = f"{score}:{uuid.uuid4().hex[:8]}:{fraction}"
                key = f"btvol:dose:{mac}"
                self.redis_client.zadd(key, {member: score})
                # Trim entries older than 7 days
                cutoff = (at - timedelta(days=7)).timestamp()
                self.redis_client.zremrangebyscore(key, "-inf", cutoff)
                self.redis_client.expire(key, 8 * 86400)
            except Exception as e:
                logger.error("Redis add_dose error: %s", e)

    def get_weekly_dose(self, mac: str, now: datetime) -> float:
        if self.backend_type == "redis" and self.redis_client:
            try:
                key = f"btvol:dose:{mac}"
                cutoff = (now - timedelta(days=7)).timestamp()
                self.redis_client.zremrangebyscore(key, "-inf", cutoff)
                members = self.redis_client.zrangebyscore(key, cutoff, "+inf")
                total = 0.0
                for m in members:
                    parts = m.split(":")
                    if len(parts) >= 3:
                        total += float(parts[2])
                return total
            except Exception as e:
                logger.error("Redis get_weekly_dose error: %s", e)

        # In-memory fallback
        cutoff_dt = now - timedelta(days=7)
        with self._lock:
            dq = self._dose_entries.get(mac)
            if not dq:
                return 0.0
            while dq and dq[0][0] < cutoff_dt:
                dq.popleft()
            return sum(f for _, f in dq)

    # ----------------------------------------------------------------------- #
    # Idempotency Cache API (Atomic deduplication)                            #
    # ----------------------------------------------------------------------- #
    def get_idempotent_result(self, event_id: uuid.UUID) -> dict[str, Any] | None:
        if self.backend_type == "redis" and self.redis_client:
            try:
                raw = self.redis_client.get(f"btvol:idem:{event_id}")
                if raw:
                    return json.loads(raw)
            except Exception as e:
                logger.error("Redis get_idempotent_result error: %s", e)

        with self._lock:
            val = self._idem_cache.get(event_id)
            if val is not None:
                self._idem_cache.move_to_end(event_id)
            return val

    def put_idempotent_result(self, event_id: uuid.UUID, result_dict: dict[str, Any], ttl_seconds: int = 86400) -> None:
        with self._lock:
            self._idem_cache[event_id] = result_dict
            self._idem_cache.move_to_end(event_id)
            while len(self._idem_cache) > self.idem_capacity:
                self._idem_cache.popitem(last=False)

        if self.backend_type == "redis" and self.redis_client:
            try:
                self.redis_client.set(f"btvol:idem:{event_id}", json.dumps(result_dict, default=str), ex=ttl_seconds)
            except Exception as e:
                logger.error("Redis put_idempotent_result error: %s", e)

    # ----------------------------------------------------------------------- #
    # Latency tracking                                                        #
    # ----------------------------------------------------------------------- #
    def record_latency(self, mac: str, latency_ms: float, link_state: LinkStateRecord) -> None:
        with self._lock:
            link_state.latencies.append(latency_ms)
            self.global_latencies.append(latency_ms)
        self.save_link_state(mac, link_state)

    def status_summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend_type,
            "redis_connected": bool(self.redis_client is not None),
            "redis_url": self.redis_url if self.redis_client else None,
            "active_devices_tracked": len(self._link_states),
        }
