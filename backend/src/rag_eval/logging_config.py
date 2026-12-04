"""
Logging setup.

WHAT THIS FILE DOES
-------------------
It sets up "structured logging". Instead of printing plain sentences like:

    print("embedded 120 chunks in 3.2 seconds")

we log an EVENT NAME plus named FIELDS:

    log.info("chunks_embedded", count=120, seconds=3.2)

WHY
---
- On your laptop (dev) the log is shown as easy-to-read coloured text.
- In production (prod) each log line is printed as JSON, for example:
      {"event": "chunks_embedded", "count": 120, "seconds": 3.2, "level": "info"}
  Log tools can then search it, e.g. "show me every error for run_id = r-42".

(This file is called `logging_config.py`, not `logging.py`, so it is never
 confused with Python's own built-in `logging` module.)

HOW TO USE IT
-------------
    from rag_eval.logging_config import configure_logging, get_logger

    configure_logging("INFO")       # once, when the program starts
    log = get_logger(__name__)      # in any file
    log.info("something_happened", detail=42)
"""

import logging
import sys
from typing import Any

import structlog


def configure_logging(level: str = "INFO", json_logs: bool = False) -> None:
    """
    Set up logging once, when the program starts.

    level:     the minimum importance to show: "DEBUG" < "INFO" < "WARNING" < "ERROR".
               With "INFO", debug messages are hidden.
    json_logs: True = print JSON lines (production), False = readable text (development).
    """
    # "Processors" are steps that every log message goes through, in order.
    # Each step adds or changes something in the message.
    steps: list[Any] = [
        structlog.contextvars.merge_contextvars,  # add fields bound earlier (e.g. run_id)
        structlog.processors.add_log_level,  # add "level": "info"
        structlog.processors.TimeStamper(fmt="iso", utc=True),  # add "timestamp"
        structlog.processors.StackInfoRenderer(),  # add stack info if asked for
    ]

    # The final step decides how the message is printed.
    if json_logs:
        steps.append(structlog.processors.format_exc_info)  # turn errors into text
        steps.append(structlog.processors.JSONRenderer())  # print as JSON
    else:
        steps.append(structlog.dev.ConsoleRenderer())  # print as coloured text

    # Turn the level name ("INFO") into the number Python uses internally (20).
    level_number = logging.getLevelNamesMapping()[level.upper()]

    structlog.configure(
        processors=steps,
        wrapper_class=structlog.make_filtering_bound_logger(level_number),  # hide low levels
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),  # print to the screen
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> Any:
    """Get a logger to write log messages with. Usually called as get_logger(__name__)."""
    return structlog.get_logger(name)
