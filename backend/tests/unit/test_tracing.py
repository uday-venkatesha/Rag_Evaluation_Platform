"""Tests for passing our LangSmith settings on to the langsmith library."""

import os

import pytest
from pydantic import SecretStr

from rag_eval.config import Settings
from rag_eval.tracing import configure_tracing


@pytest.fixture(autouse=True)
def restore_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # configure_tracing() changes environment variables. Registering them with
    # monkeypatch makes pytest put the original values back after each test.
    for name in ["LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"]:
        monkeypatch.delenv(name, raising=False)


def test_tracing_off_by_default() -> None:
    settings = Settings(openai_api_key=SecretStr("sk-test"))
    assert configure_tracing(settings) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_tracing_on_passes_key_and_project() -> None:
    settings = Settings(
        openai_api_key=SecretStr("sk-test"),
        langsmith_tracing=True,
        langsmith_api_key=SecretStr("lsv2-test"),
        langsmith_project="my-project",
    )
    assert configure_tracing(settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2-test"
    assert os.environ["LANGSMITH_PROJECT"] == "my-project"
