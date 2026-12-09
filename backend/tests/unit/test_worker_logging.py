"""The worker adds the run id to every log line written during a run."""

import asyncio
from typing import Any

import pytest
import structlog

from rag_eval.worker import tasks


def test_every_log_line_of_a_run_carries_its_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(run_id: str) -> None:
        # Some other file logging in the middle of a run, WITHOUT passing run_id.
        structlog.get_logger("rag_eval.somewhere_else").info("chunk_retrieved")

    monkeypatch.setattr(tasks, "run_evaluation_now", fake_run)

    with structlog.testing.capture_logs(
        processors=[structlog.contextvars.merge_contextvars]
    ) as logs:
        asyncio.run(tasks.run_evaluation({}, "run-123"))

    events: list[dict[str, Any]] = logs
    assert [event["event"] for event in events] == [
        "run_started",
        "chunk_retrieved",
        "run_finished",
    ]
    for event in events:
        assert event["run_id"] == "run-123"
