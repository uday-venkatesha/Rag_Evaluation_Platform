"""
Tests for config.py

We check the things production needs from settings:
  - they load from environment variables and from the .env file,
  - a missing or wrong setting stops the app with a CLEAR message,
  - the API key is never shown when printed.

The fake key below is not real, so tests can never spend money.
"""

from pathlib import Path

import pytest

from rag_eval.config import ConfigError, get_settings

FAKE_KEY = "sk-test-not-a-real-key"


def test_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    # `monkeypatch.setenv` sets an environment variable just for this test.
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_MODEL", "some-other-model")

    settings = get_settings()

    assert settings.openai_api_key.get_secret_value() == FAKE_KEY
    assert settings.llm_model == "some-other-model"  # env overrides the default
    assert settings.embedding_model == "text-embedding-3-small"  # default kept


def test_loads_from_dotenv_file(tmp_path: Path) -> None:
    # Write a small .env file into the test's temporary folder.
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={FAKE_KEY}\nAPP_ENV=test\n")

    settings = get_settings()

    assert settings.app_env == "test"


def test_missing_required_key_fails_with_clear_message() -> None:
    # No OPENAI_API_KEY is set, so loading must fail.
    # `pytest.raises` checks that the code inside DOES raise this error.
    with pytest.raises(ConfigError) as exc_info:
        get_settings()

    message = str(exc_info.value)
    assert "OPENAI_API_KEY" in message
    assert ".env.example" in message


def test_invalid_value_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("APP_ENV", "staging")  # not one of dev/test/prod

    with pytest.raises(ConfigError, match="APP_ENV"):
        get_settings()


def test_tracing_without_langsmith_key_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")

    with pytest.raises(ConfigError, match="LANGSMITH_API_KEY"):
        get_settings()


def test_secret_never_appears_in_repr_or_str(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)

    settings = get_settings()

    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings.openai_api_key)
