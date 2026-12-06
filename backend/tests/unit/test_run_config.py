"""Tests for experiment config files."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.evaluation.run_config import RunConfig, load_run_config

CONFIGS_DIR = Path(__file__).parents[3] / "configs"  # the repo's configs/ folder


def test_a_minimal_config_gets_the_defaults() -> None:
    config = RunConfig(name="smoke")
    assert config.chunk_size == 200
    assert config.llm_model == "gpt-4o-mini"
    assert config.sample is None  # all questions


def test_a_typo_in_a_setting_is_an_error() -> None:
    # "chunk_sise" instead of "chunk_size" must NOT be silently ignored.
    with pytest.raises(ValidationError, match="chunk_sise"):
        RunConfig(name="oops", chunk_sise=500)  # type: ignore[call-arg]


def test_impossible_values_are_refused() -> None:
    with pytest.raises(ValidationError):
        RunConfig(name="bad", sample=0)
    with pytest.raises(ValidationError):
        RunConfig(name="")


def test_a_yaml_file_is_loaded(tmp_path: Path) -> None:
    path = tmp_path / "test.yaml"
    path.write_text("name: test\nchunk_size: 500\nsample: 10\n")

    config = load_run_config(path)

    assert config.name == "test"
    assert config.chunk_size == 500
    assert config.sample == 10


def test_the_repo_configs_differ_in_one_setting_only() -> None:
    # "Change one thing at a time": chunks-500 must differ from baseline only in
    # its chunking (size + overlap go together), plus its name and description.
    baseline = load_run_config(CONFIGS_DIR / "baseline.yaml").model_dump()
    chunks_500 = load_run_config(CONFIGS_DIR / "chunks-500.yaml").model_dump()

    different = set()
    for setting in baseline:
        if baseline[setting] != chunks_500[setting]:
            different.add(setting)

    assert different == {"name", "description", "chunk_size", "chunk_overlap"}
