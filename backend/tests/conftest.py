"""
Shared setup for ALL tests. pytest finds this file automatically.

WHY THIS EXISTS
---------------
Tests must never use your real `.env` file or your real API keys.
Otherwise a test could pass on your laptop but fail on someone else's,
or accidentally spend money by calling OpenAI.

So before EVERY test, the fixture below:
  1. moves into an empty temporary folder (so no .env file can be found),
  2. removes all our settings from the environment variables,
  3. clears the cached settings (so each test loads them fresh).
"""

import pytest

from rag_eval.config import Settings, get_settings


# `autouse=True` means: run this automatically before every test.
# `monkeypatch` is a pytest helper that makes temporary changes and undoes them after the test.
# `tmp_path` is a pytest helper that gives a brand-new empty folder for each test.
@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    # 1. Work inside an empty folder.
    monkeypatch.chdir(tmp_path)

    # 2. Remove every setting from the environment, e.g. OPENAI_API_KEY, LLM_MODEL...
    for setting_name in Settings.model_fields:
        monkeypatch.delenv(setting_name.upper(), raising=False)

    # 3. Forget any settings loaded by a previous test.
    get_settings.cache_clear()

    yield  # <- the test runs here

    # After the test: clean up again.
    get_settings.cache_clear()
