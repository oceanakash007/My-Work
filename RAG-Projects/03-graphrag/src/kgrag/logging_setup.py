"""Structured logging.

One rule, learned by breaking it: ``configure_logging`` is never called at
import time. A module-level ``get_logger()`` that configures on first import
locks in the log level before the CLI has parsed ``--quiet``, and the flag then
silently does nothing. Configuration happens once, explicitly, from the process
entry point.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

_CONFIGURED = False


def configure_logging(level: str = "INFO", json_output: bool = True) -> None:
    global _CONFIGURED

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=getattr(logging, level.upper(), logging.INFO),
        force=True,
    )

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]
    processors.append(
        structlog.processors.JSONRenderer()
        if json_output
        else structlog.dev.ConsoleRenderer(colors=False)
    )

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _CONFIGURED = True


def is_configured() -> bool:
    return _CONFIGURED


def get_logger(name: str = "kgrag") -> structlog.stdlib.BoundLogger:
    """Return a logger WITHOUT configuring as a side effect.

    structlog's default configuration is perfectly usable, so an unconfigured
    process still logs; it just logs in structlog's default format until the
    entry point calls ``configure_logging``.
    """
    logger: structlog.stdlib.BoundLogger = structlog.get_logger(name)
    return logger
