"""structlog configuration, applied once.

JSON in anything that is not a developer's terminal, because a log line that a
collector cannot parse is a log line nobody will ever query. Human-readable
locally, because a developer reading JSON by eye is a developer not reading it.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_CONFIGURED = False

# structlog's out-of-the-box logger writes to stdout. A command that has not
# called `configure_logging` yet -- `lca prune`, which never builds the service
# -- would therefore print a warning line into the middle of its own JSON. This
# sets the floor at import time; `configure_logging` replaces it with the
# configured level and renderer.
structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    global _CONFIGURED  # noqa: PLW0603
    if _CONFIGURED:
        return
    # stderr, not stdout. Logs share a stream with `lca ask --json` otherwise,
    # and a single structlog line in front of the payload makes the output
    # unparseable -- which is exactly how this was found: `lca prune --json |
    # jq` failed on "Extra data" while the human-readable output looked fine.
    # Diagnostics on stderr, results on stdout, is the rule that keeps a CLI
    # pipeable.
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=getattr(logging, level.upper(), logging.INFO))
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    processors.append(
        structlog.processors.JSONRenderer(sort_keys=True) if json_output else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper(), logging.INFO)),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
