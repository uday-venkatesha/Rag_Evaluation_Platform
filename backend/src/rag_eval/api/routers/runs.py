"""
Endpoints for evaluation runs. (Phase 10)

    POST /runs                      start a run (answers at once: "queued")
    GET  /runs                      all runs, newest first
    GET  /runs/compare?a=..&b=..    compare two runs
    GET  /runs/{run_id}             one run: status, progress, config, averages
    GET  /runs/{run_id}/questions   one run, question by question

HTTP STATUS CODES USED HERE
---------------------------
    200 OK                    here's what you asked for
    202 Accepted              "got it, it will be done later" (the run is queued)
    400 Bad Request           your request makes no sense (e.g. chunks not ingested)
    404 Not Found             no run with that id
    422 Unprocessable         the request body is invalid (FastAPI does this for us)
    503 Service Unavailable   we can't queue the job right now (Redis down)
"""

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_eval.api.deps import get_datasets_dir, get_db, get_queue, load_dataset_cached
from rag_eval.api.schemas import (
    Comparison,
    Context,
    Progress,
    QuestionResult,
    RunDetail,
    RunSummary,
)
from rag_eval.config import get_settings
from rag_eval.db.models import EvalResult, EvalRun
from rag_eval.evaluation.run_config import RunConfig
from rag_eval.evaluation.runner import compare_runs, create_run, results_of, select_questions
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.ingest import collection_name
from rag_eval.rag.retriever import CollectionNotReadyError, VectorRetriever
from rag_eval.worker.queue import JobQueue

router = APIRouter(prefix="/runs", tags=["runs"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_run_or_404(session: Session, run_id: str) -> EvalRun:
    run = session.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No run with id {run_id!r}")
    return run


def to_summary(run: EvalRun) -> RunSummary:
    return RunSummary(
        id=run.id,
        name=run.name,
        status=run.status,
        dataset_name=run.dataset_name,
        created_at=run.created_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        cost_usd=run.cost_usd,
        metrics=run.aggregate_metrics,
        error=run.error,
    )


def to_detail(session: Session, run: EvalRun, datasets_dir: Path) -> RunDetail:
    config = RunConfig(**run.config)
    answered = session.scalar(
        select(func.count()).select_from(EvalResult).where(EvalResult.run_id == run.id)
    )
    dataset = load_dataset_cached(datasets_dir / config.dataset)
    total = len(select_questions(dataset, config))
    summary = to_summary(run)
    return RunDetail(
        **summary.model_dump(),
        config=config,
        progress=Progress(answered=answered or 0, total=total),
    )


def check_run_can_start(session: Session, config: RunConfig, datasets_dir: Path) -> None:
    """
    Refuse a run that is sure to fail, BEFORE queueing it ("fail fast").
    Otherwise the user would wait for the worker, only to see "failed" later.
    """
    if not (datasets_dir / config.dataset).is_dir():
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"Dataset {config.dataset!r} not found. Build it with `make dataset`.",
        )
    name = collection_name(
        config.dataset, config.chunk_size, config.chunk_overlap, config.embedding_model
    )
    # The retriever checks the collection when it is created (no OpenAI call is made).
    embedder = Embedder(get_settings().openai_api_key.get_secret_value(), config.embedding_model)
    try:
        VectorRetriever(session, name, embedder)
    except CollectionNotReadyError as error:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(error)) from error


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunDetail)
async def start_run(
    config: RunConfig,  # FastAPI reads and checks this from the request body (JSON)
    session: Session = Depends(get_db),
    queue: JobQueue = Depends(get_queue),
    datasets_dir: Path = Depends(get_datasets_dir),
) -> RunDetail:
    """
    Start an evaluation run. Answers immediately with status "queued";
    the worker does the actual work. Poll GET /runs/{id} to follow it.
    """
    # (`async def` because talking to the queue is async. The database calls
    #  below are quick, so doing them here is fine.)
    check_run_can_start(session, config, datasets_dir)
    run = create_run(session, config)  # saved as "queued"
    try:
        await queue.enqueue_run(run.id)
    except Exception as error:
        # The run exists but no worker will ever see it: mark it failed, honestly.
        run.status = "failed"
        run.error = f"Could not queue the run: {error!r}"
        session.commit()
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The job queue (Redis) is not reachable."
        ) from error
    return to_detail(session, run, datasets_dir)


@router.get("", response_model=list[RunSummary])
def list_runs(limit: int = 100, session: Session = Depends(get_db)) -> list[RunSummary]:
    """All runs, newest first."""
    query = select(EvalRun).order_by(EvalRun.created_at.desc()).limit(limit)
    runs = []
    for run in session.scalars(query):
        runs.append(to_summary(run))
    return runs


# NOTE: this route must come BEFORE "/{run_id}". Otherwise "compare" would be
# read as a run id, and this endpoint could never be reached.
@router.get("/compare", response_model=Comparison)
def compare(a: str, b: str, session: Session = Depends(get_db)) -> Comparison:
    """Compare run B with run A: averages, and better/worse question by question."""
    run_a = get_run_or_404(session, a)
    run_b = get_run_or_404(session, b)
    return Comparison(**compare_runs(session, run_a, run_b))


@router.get("/{run_id}", response_model=RunDetail)
def get_run(
    run_id: str,
    session: Session = Depends(get_db),
    datasets_dir: Path = Depends(get_datasets_dir),
) -> RunDetail:
    """One run: its status, progress, full config and averages."""
    return to_detail(session, get_run_or_404(session, run_id), datasets_dir)


@router.get("/{run_id}/questions", response_model=list[QuestionResult])
def get_run_questions(
    run_id: str,
    session: Session = Depends(get_db),
    datasets_dir: Path = Depends(get_datasets_dir),
) -> list[QuestionResult]:
    """Every question of a run: question, gold answer, answer, chunks, scores."""
    run = get_run_or_404(session, run_id)
    dataset = load_dataset_cached(datasets_dir / run.dataset_name)
    question_text = {query.query_id: query.text for query in dataset.queries}
    gold = {reference.query_id: reference.answers for reference in dataset.references}
    correct = dataset.qrels_as_dict()

    questions = []
    for result in results_of(session, run.id):
        correct_doc_ids = sorted(correct.get(result.query_id, {}))
        contexts = []
        for context in result.contexts or []:
            contexts.append(
                Context(**context, is_correct_document=context["doc_id"] in correct_doc_ids)
            )
        questions.append(
            QuestionResult(
                query_id=result.query_id,
                question=question_text.get(result.query_id, "?"),
                gold_answers=gold.get(result.query_id, []),
                answer=result.answer,
                correct_doc_ids=correct_doc_ids,
                retrieved_doc_ids=result.retrieved_doc_ids,
                contexts=contexts,
                metrics=result.metrics,
                latency_ms=result.latency_ms,
                cost_usd=result.cost_usd,
                trace_id=result.trace_id,
                error=result.error,
            )
        )
    return questions
