"""Application configuration.

Every setting comes from environment variables (or a `.env` file during development).
Nothing secret is ever written in code. This follows the "12-factor app" rule:
*config lives in the environment, not in the code*, so the same code runs on your
laptop, in CI and in production with different settings.

Usage:
    from rag_eval.config import get_settings
    settings = get_settings()
    settings.openai_api_key.get_secret_value()   # only where you really need the raw key
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(RuntimeError):
    """Raised when the configuration is missing or invalid, with a human-friendly message."""


class Settings(BaseSettings):
    """All runtime settings. Field `openai_api_key` is read from env var `OPENAI_API_KEY`, etc."""

    model_config = SettingsConfigDict(
        # Look for .env in the current folder, then the repo root (when running from backend/).
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",  # unrelated variables in .env are fine
    )

    # --- Environment ---------------------------------------------------------
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- OpenAI (required) ---------------------------------------------------
    # SecretStr hides the value in logs, reprs and error messages ("**********").
    openai_api_key: SecretStr
    # Model names are config, not code: we can swap them per experiment.
    # (Defaults are re-checked against OpenAI's current lineup in Phases 5, 7 and 8.)
    llm_model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"

    # --- LangSmith (optional until Phase 7) ----------------------------------
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "rag-eval-dashboard"

    # --- Infrastructure (used from Phase 4) ----------------------------------
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag_eval"
    redis_url: str = "redis://localhost:6379/0"

    @model_validator(mode="after")
    def _langsmith_key_required_when_tracing(self) -> "Settings":
        # Cross-field rule: tracing on means a key is needed. Fail at startup, not mid-run.
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true")
        return self


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them (cached).

    Fails fast with a readable message instead of a crash deep inside the app.
    """
    try:
        return Settings()  # values come from env / .env, not from arguments
    except ValidationError as exc:
        problems = "\n".join(
            f"  - {'.'.join(str(p) for p in err['loc']).upper() or 'SETTINGS'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ConfigError(
            "Invalid configuration. Copy .env.example to .env and fill it in.\n" + problems
        ) from None
