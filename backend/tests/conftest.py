"""Shared test fixtures.

Tests must never depend on (or leak) your real `.env` or real API keys.
This autouse fixture runs before *every* test and gives it a clean, isolated environment.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_eval.config import Settings, get_settings

# Every env var our Settings class could read, derived from the class itself.
_SETTING_ENV_VARS = [name.upper() for name in Settings.model_fields]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    # Run inside an empty temp folder so no real .env file can be found.
    monkeypatch.chdir(tmp_path)
    for var in _SETTING_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
