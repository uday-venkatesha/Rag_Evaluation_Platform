"""
The quality gate: "unit tests for AI quality". (Phase 12)

    make gate                 # run 20 questions, then check the limits (~$0.015)
    make gate RUN=3f2a        # only check an existing run (free)

WHAT IS IT?
-----------
Normal tests check that the code WORKS. They can't tell you that a "harmless"
change (a new prompt, another chunk size, a library update) made the answers
WORSE. The quality gate does: it runs a small evaluation and compares the
numbers with fixed limits:

    recall@5      0.950   >= 0.850   ✅
    faithfulness  0.610   >= 0.750   ❌   <- the gate FAILS

If any limit is missed, the program exits with code 1. In CI (GitHub Actions),
a non-zero exit code turns the check red, so a quality drop can't slip in
unnoticed.

THE LIMITS
----------
They live in configs/quality-gate/thresholds.yaml, next to the run they check.
They are set a bit BELOW what the baseline normally scores on these 20
questions: LLM scores wobble a little from run to run (see Phase 8), and the
gate should fail on a real drop, not on noise.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from rag_eval.config import get_settings
from rag_eval.db.models import EvalRun
from rag_eval.db.session import session_scope
from rag_eval.evaluation.run_config import load_run_config
from rag_eval.evaluation.runner import create_run, find_run, run_and_report
from rag_eval.logging_config import configure_logging
from rag_eval.tracing import configure_tracing, flush_traces

GATE_DIR = Path("../configs/quality-gate")  # run from backend/


class Thresholds(BaseModel):
    """The limits. minimum: the score must be AT LEAST this. maximum: AT MOST this."""

    model_config = ConfigDict(extra="forbid")  # a typo like "minimun" is an error

    minimum: dict[str, float] = {}
    maximum: dict[str, float] = {}


class Check(BaseModel):
    """The result of one limit."""

    metric: str
    value: float | None  # None = the run has no such score: that fails too
    limit: float
    rule: str  # ">=" or "<="
    passed: bool


def load_thresholds(path: Path) -> Thresholds:
    with path.open(encoding="utf-8") as file:
        return Thresholds(**yaml.safe_load(file))


def check_quality(metrics: dict[str, Any], thresholds: Thresholds) -> list[Check]:
    """Compare a run's averages with the limits. One Check per limit."""
    checks = []
    for metric, limit in thresholds.minimum.items():
        value = metrics.get(metric)
        passed = value is not None and value >= limit
        checks.append(Check(metric=metric, value=value, limit=limit, rule=">=", passed=passed))
    for metric, limit in thresholds.maximum.items():
        value = metrics.get(metric)
        passed = value is not None and value <= limit
        checks.append(Check(metric=metric, value=value, limit=limit, rule="<=", passed=passed))
    return checks


def report(run: EvalRun, checks: list[Check]) -> str:
    """The result as a small Markdown table (readable in a terminal AND on GitHub)."""
    lines = [
        f"### Quality gate: run `{run.id[:8]}` ({run.name})",
        "",
        "| Metric | Score | Limit | |",
        "|---|---|---|---|",
    ]
    for check in checks:
        value = f"{check.value:.3f}" if check.value is not None else "missing"
        mark = "✅" if check.passed else "❌"
        lines.append(f"| {check.metric} | {value} | {check.rule} {check.limit:.3f} | {mark} |")
    failed = sum(1 for check in checks if not check.passed)
    lines.append("")
    if run.status != "completed":
        lines.append(f"**FAILED:** the run is `{run.status}`, not completed. {run.error or ''}")
    elif failed:
        lines.append(f"**FAILED:** {failed} of {len(checks)} limits missed.")
    else:
        lines.append(f"**PASSED:** all {len(checks)} limits met.")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the evaluation quality gate.")
    parser.add_argument("--run", help="check this existing run (id or id prefix) instead")
    parser.add_argument("--config", type=Path, default=GATE_DIR / "run.yaml")
    parser.add_argument("--thresholds", type=Path, default=GATE_DIR / "thresholds.yaml")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")
    thresholds = load_thresholds(args.thresholds)

    with session_scope() as session:
        if args.run:
            run = find_run(session, args.run)
        else:
            tracing_on = configure_tracing(settings)
            run = create_run(session, load_run_config(args.config))
            try:
                run_and_report(session, run.id, settings)
            except Exception as error:
                print(f"The gate's run crashed: {error!r}")  # run.status is now "failed"
            finally:
                if tracing_on:
                    flush_traces()

        checks = check_quality(run.aggregate_metrics or {}, thresholds)
        text = report(run, checks)
        passed = run.status == "completed" and all(check.passed for check in checks)

    print("\n" + text)
    # On GitHub Actions, also show the table on the workflow's summary page.
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as file:
            file.write(text + "\n")

    # Exit code 0 = success, 1 = failure. That's what makes CI green or red.
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
