"""Structured logging setup using stdlib logging + structlog formatting."""

from __future__ import annotations

import logging
import os
import sys

import structlog


def setup_logging(level: str | None = None) -> None:
    """Configure stdlib logging + structlog. Idempotent."""
    if getattr(setup_logging, "_configured", False):
        return

    level_name = (level or os.getenv("SEGRAG_LOG_LEVEL") or "INFO").upper()
    log_level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty()),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    setup_logging._configured = True  # type: ignore[attr-defined]


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Return a structlog-bound logger."""
    setup_logging()
    return structlog.get_logger(name)
