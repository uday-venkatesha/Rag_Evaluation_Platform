"""Config behaves the way production needs it to: loads from env, fails loudly, hides secrets."""

from pathlib import Path

import pytest

from rag_eval.config import ConfigError, get_settings

FAKE_KEY = "sk-test-not-a-real-key"


def test_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("LLM_MODEL", "some-other-model")

    settings = get_settings()

    assert settings.openai_api_key.get_secret_value() == FAKE_KEY
    assert settings.llm_model == "some-other-model"  # env overrides the default
    assert settings.embedding_model == "text-embedding-3-small"  # default kept


def test_loads_from_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={FAKE_KEY}\nAPP_ENV=test\n")

    settings = get_settings()

    assert settings.app_env == "test"


def test_missing_required_key_fails_with_clear_message() -> None:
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
