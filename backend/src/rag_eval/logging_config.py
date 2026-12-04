"""Structured logging.

Instead of free text like  `print("embedded 120 chunks in 3.2s")`  we log *events with fields*:

    log.info("chunks_embedded", count=120, seconds=3.2, run_id="r-42")

- In development this prints as readable, coloured text.
- In production it prints as one JSON object per line, which log systems
  (Datadog, CloudWatch, Grafana Loki...) can search and filter:  run_id="r-42" AND level="error".

(The file is named `logging_config.py`, not `logging.py`, so it never gets confused
with Python's built-in `logging` module.)
"""

import logging
import sys
from typing import Any

import structlog


def configure_logging(level: str = "INFO", *, json_logs: bool = False) -> None:
    """Configure structlog once, at application startup."""
    processors: list[Any] = [
        # Pulls in context bound with structlog.contextvars.bind_contextvars(run_id=...)
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]
    if json_logs:
        processors += [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping()[level.upper()]
        ),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> Any:
    """Return a logger. Usage: `log = get_logger(__name__)`."""
    return structlog.get_logger(name)
