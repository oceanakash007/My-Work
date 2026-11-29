"""Structured JSON logging via structlog, with request-id propagation.

Every log line emitted anywhere in the process carries the request id of the
query that caused it, which is what makes OPERATIONS.md's debugging workflow
("grep the logs for this request id and read the pipeline top to bottom") work.
"""

from __future__ import annotations

import logging
import sys
import uuid
from contextvars import ContextVar
from typing import Any

import structlog

_request_id: ContextVar[str] = ContextVar("request_id", default="-")

_CONFIGURED = False


def new_request_id() -> str:
    return uuid.uuid4().hex[:16]


def set_request_id(value: str | None = None) -> str:
    rid = value or new_request_id()
    _request_id.set(rid)
    return rid


def get_request_id() -> str:
    return _request_id.get()


def _inject_request_id(_logger: Any, _name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    event_dict["request_id"] = _request_id.get()
    return event_dict


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )
    # Uvicorn installs its own handlers; route them through structlog's format.
    for noisy in ("uvicorn.access", "uvicorn.error", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        _inject_request_id,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    processors.append(
        structlog.processors.JSONRenderer() if json_output else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> Any:
    """Return a lazy structlog proxy.

    Deliberately does NOT call configure_logging(). Modules call this at import
    time; auto-configuring here would lock in the default level before the
    entry point has read the config, and `rag eval --quiet` would still print
    INFO lines. structlog binds the real logger on first *use*, so configuring
    later in main() is picked up correctly.
    """
    return structlog.get_logger(name)
