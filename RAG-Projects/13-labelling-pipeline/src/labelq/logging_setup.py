"""Structured logging. One call at startup, one getter everywhere else.

JSON in staging and production, human-readable locally. Configured idempotently because the CLI,
the API and the eval harness all construct a service and the second configuration call would
otherwise replace the first one's processors mid-run.

**Logs go to stderr, and that is load-bearing.** `lq batch --json` writes a payload to stdout for a
consumer to parse; a log line on the same stream makes the output invalid JSON. This was a real
defect here -- `annotators_excluded_by_hand` landed in front of the payload and `json.loads` failed
on "Extra data" -- and it was invisible for as long as every manual check piped stderr and stdout
together. stdout is the answer, stderr is the commentary.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_configured = False


def configure_logging(level: str = "INFO", as_json: bool = False) -> None:
    global _configured  # noqa: PLW0603 - one process-wide configuration, by design
    if _configured:
        return
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=getattr(logging, level.upper(), 20))
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    processors.append(
        structlog.processors.JSONRenderer() if as_json else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper(), 20)),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)  # type: ignore[no-any-return]
