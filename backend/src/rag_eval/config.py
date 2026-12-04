"""
Application settings (configuration).

WHAT THIS FILE DOES
-------------------
It reads all settings (API keys, model names, database address...) from
environment variables or from the `.env` file, and checks that they are valid.

WHY
---
- Secrets (like the OpenAI key) must NEVER be written inside the code.
- The same code can run on your laptop, in testing and in production,
  just by changing the `.env` file. The code itself stays the same.
- If a setting is missing or wrong, the app stops immediately with a clear message,
  instead of failing in a confusing way 20 minutes into a long job.

HOW TO USE IT
-------------
    from rag_eval.config import get_settings

    settings = get_settings()
    print(settings.llm_model)                         # "gpt-4o-mini"
    key = settings.openai_api_key.get_secret_value()  # the real key (use carefully!)
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Raised when settings are missing or invalid."""


class Settings(BaseSettings):
    """
    All the settings our app needs.

    Each line below is one setting. The library `pydantic-settings` fills it in
    automatically from an environment variable with the same name in CAPITALS.
    Example: `openai_api_key` is read from `OPENAI_API_KEY`.

    A setting WITH a value after `=` is optional (that value is the default).
    A setting WITHOUT a value is required: the app will not start without it.
    """

    # Where to find the .env file: in the current folder, or one folder up.
    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        extra="ignore",  # ignore any extra variables in .env that we don't use
    )

    # ---- General --------------------------------------------------------------
    # `Literal[...]` means only these exact values are allowed.
    app_env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ---- OpenAI ---------------------------------------------------------------
    # Required (no default). `SecretStr` hides the value when printed: "**********".
    openai_api_key: SecretStr
    llm_model: str = "gpt-4o-mini"  # the model that writes answers
    judge_model: str = "gpt-4o-mini"  # the model that grades answers (Ragas)
    embedding_model: str = "text-embedding-3-small"  # turns text into numbers for search

    # ---- LangSmith (tracing, used from Phase 7) ------------------------------
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None  # `| None` means it may be empty
    langsmith_project: str = "rag-eval-dashboard"

    # ---- Database and queue (used from Phase 4) ------------------------------
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag_eval"
    redis_url: str = "redis://localhost:6379/0"

    @model_validator(mode="after")
    def check_langsmith_key(self) -> "Settings":
        """
        A rule that involves TWO settings: if tracing is turned on,
        then a LangSmith key must also be given.
        This runs automatically after all settings are loaded.
        """
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError("LANGSMITH_API_KEY is required when LANGSMITH_TRACING=true")
        return self


# `@lru_cache` remembers the result: the settings are loaded only ONCE,
# and every later call returns the same object (fast, and always consistent).
@lru_cache
def get_settings() -> Settings:
    """Load the settings, or stop with a clear, readable error message."""
    try:
        return Settings()
    except ValidationError as error:
        # Pydantic's raw error is long and technical.
        # We turn it into a short list such as:  "- OPENAI_API_KEY: Field required"
        lines = []
        for problem in error.errors():
            # problem["loc"] says WHICH setting failed, e.g. ("openai_api_key",)
            setting_name = ".".join(str(part) for part in problem["loc"]).upper()
            if setting_name == "":
                setting_name = "SETTINGS"  # a rule involving several settings
            lines.append(f"  - {setting_name}: {problem['msg']}")

        message = "Invalid configuration. Copy .env.example to .env and fill it in.\n"
        message += "\n".join(lines)

        # `from None` hides the long technical error, so only our clear message is shown.
        raise ConfigError(message) from None
