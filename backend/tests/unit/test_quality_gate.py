"""Tests for the quality gate's checks (no run, no OpenAI: just the comparisons)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval.evaluation.quality_gate import Thresholds, check_quality, load_thresholds

REPO_GATE_DIR = Path(__file__).parents[3] / "configs" / "quality-gate"

THRESHOLDS = Thresholds(
    minimum={"recall@5": 0.85, "faithfulness": 0.75}, maximum={"refusal_rate": 0.35}
)


def failed(checks: list) -> list[str]:
    return [check.metric for check in checks if not check.passed]


def test_good_scores_pass() -> None:
    metrics = {"recall@5": 0.95, "faithfulness": 0.88, "refusal_rate": 0.20}
    assert failed(check_quality(metrics, THRESHOLDS)) == []


def test_exactly_on_the_limit_passes() -> None:
    metrics = {"recall@5": 0.85, "faithfulness": 0.75, "refusal_rate": 0.35}
    assert failed(check_quality(metrics, THRESHOLDS)) == []


def test_a_drop_below_a_minimum_fails() -> None:
    metrics = {"recall@5": 0.95, "faithfulness": 0.61, "refusal_rate": 0.20}
    assert failed(check_quality(metrics, THRESHOLDS)) == ["faithfulness"]


def test_too_many_refusals_fail() -> None:
    metrics = {"recall@5": 0.95, "faithfulness": 0.88, "refusal_rate": 0.50}
    assert failed(check_quality(metrics, THRESHOLDS)) == ["refusal_rate"]


def test_a_missing_score_fails() -> None:
    # e.g. the judge crashed on every answer: no faithfulness at all is NOT a pass.
    metrics = {"recall@5": 0.95, "faithfulness": None, "refusal_rate": 0.20}
    assert failed(check_quality(metrics, THRESHOLDS)) == ["faithfulness"]
    assert failed(check_quality({}, THRESHOLDS)) == ["recall@5", "faithfulness", "refusal_rate"]


def test_a_typo_in_the_thresholds_file_is_an_error() -> None:
    with pytest.raises(ValidationError):
        Thresholds(minimun={"recall@5": 0.85})  # type: ignore[call-arg]


def test_the_repo_thresholds_load_and_the_baseline_passes_them() -> None:
    thresholds = load_thresholds(REPO_GATE_DIR / "thresholds.yaml")
    # What the baseline scored on the gate's 20 questions (see thresholds.yaml).
    baseline = {
        "recall@5": 0.95,
        "mrr": 0.80,
        "faithfulness": 0.875,
        "answer_relevancy": 0.764,
        "refusal_rate": 0.20,
        "contains_gold_answer": 0.80,
    }
    assert failed(check_quality(baseline, thresholds)) == []


def test_the_gate_run_is_the_baseline_on_20_questions() -> None:
    from rag_eval.evaluation.run_config import RunConfig, load_run_config

    gate = load_run_config(REPO_GATE_DIR / "run.yaml")
    defaults = RunConfig(name="baseline")
    assert gate.sample == 20
    assert gate.chunk_size == defaults.chunk_size
    assert gate.llm_model == defaults.llm_model
