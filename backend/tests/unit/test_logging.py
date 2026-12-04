"""
Tests for logging_config.py

In production, every log line must be valid JSON that contains our fields,
so that log tools can search it.

`capsys` is a pytest helper that captures what the code prints to the screen.
"""

import json

import pytest
import structlog

from rag_eval.logging_config import configure_logging, get_logger


def test_json_logs_are_parseable_and_carry_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_logs=True)
    structlog.contextvars.bind_contextvars(run_id="run-123")
    try:
        get_logger("test").info("chunks_embedded", count=120)
    finally:
        structlog.contextvars.clear_contextvars()

    record = json.loads(capsys.readouterr().out.strip())

    assert record["event"] == "chunks_embedded"
    assert record["count"] == 120
    assert record["run_id"] == "run-123"  # context bound once, attached automatically
    assert record["level"] == "info"
    assert "timestamp" in record


def test_level_filtering_drops_debug(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_logs=True)

    get_logger("test").debug("noisy_detail")

    assert capsys.readouterr().out == ""
