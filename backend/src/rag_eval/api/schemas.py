"""
The shapes of the API's answers ("response schemas"). (Phase 10)

WHY WRITE THESE DOWN?
---------------------
The dashboard (Phase 11) relies on EXACT field names: if the API suddenly sent
"faith" instead of "faithfulness", the page would break. These classes are the
CONTRACT between the API and its users:
    - FastAPI checks every answer against them before sending it,
    - FastAPI turns them into the interactive documentation at /docs,
    - and the dashboard can be built from that documentation.

Requests are checked too: POST /runs receives a RunConfig (from Phase 9), so a
typo like "chunk_sise" is refused with a clear 422 error before anything runs.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel

from rag_eval.evaluation.run_config import RunConfig


class Health(BaseModel):
    status: str  # "ok" or "degraded"
    database: bool  # can we reach Postgres?
    queue: bool  # can we reach Redis?


class Tracing(BaseModel):
    enabled: bool  # is LangSmith tracing on?
    # A link with "{trace_id}" to fill in, e.g. ".../r/{trace_id}?poll=true".
    trace_url_template: str | None


class Progress(BaseModel):
    answered: int  # questions with a saved result so far
    total: int  # questions in this run


class RunSummary(BaseModel):
    """One run in the list of runs."""

    id: str
    name: str | None
    status: str  # queued / running / completed / failed
    dataset_name: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    cost_usd: float | None
    metrics: dict[str, Any] | None  # the averages (None until completed)
    error: str | None


class RunDetail(RunSummary):
    """One run with everything: also its full config and its progress."""

    config: RunConfig
    progress: Progress


class Context(BaseModel):
    doc_id: str
    chunk_index: int
    text: str
    is_correct_document: bool  # is this chunk from a document in the answer key?


class QuestionResult(BaseModel):
    """One question of a run: what was asked, found, answered and scored."""

    query_id: str
    question: str
    gold_answers: list[str]  # the correct answers, from SQuAD
    answer: str | None
    correct_doc_ids: list[str]  # from the answer key
    retrieved_doc_ids: list[str]  # what the search found, best first
    contexts: list[Context]  # the chunks the LLM read
    metrics: dict[str, Any]
    latency_ms: float | None
    cost_usd: float | None
    trace_id: str | None  # the LangSmith trace, if tracing was on
    error: str | None


class MetricComparison(BaseModel):
    name: str
    a: float | None
    b: float | None
    delta: float | None  # b - a


class BetterWorse(BaseModel):
    better: int  # questions where run B scored higher than run A
    worse: int


class ChangedQuestion(BaseModel):
    query_id: str
    differences: dict[str, dict[str, Any]]  # {"mrr": {"a": 1.0, "b": 0.5}, ...}


class Comparison(BaseModel):
    run_a: str
    run_b: str
    metrics: list[MetricComparison]
    per_question: dict[str, BetterWorse]
    changed: list[ChangedQuestion]
    questions_in_both: int


class DatasetInfo(BaseModel):
    name: str
    documents: int
    questions: int


class ConfigPreset(BaseModel):
    """A ready-made config from the configs/ folder, for the "new run" form."""

    file: str  # e.g. "baseline.yaml"
    config: RunConfig
