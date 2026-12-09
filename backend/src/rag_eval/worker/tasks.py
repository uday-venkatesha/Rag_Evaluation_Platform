"""
The worker: a separate program that takes run tickets from Redis and does them. (Phase 10)

    make worker      # start it (keep it running in its own terminal)

It waits for tickets (see worker/queue.py). For each ticket "run evaluation X",
it calls the SAME runner as `make eval` (Phase 9): answer, judge, score, finish.
The run's status in Postgres moves queued -> running -> completed / failed, and
the API reads that status to show progress.

IF THE WORKER STOPS IN THE MIDDLE OF A RUN
------------------------------------------
arq puts the unfinished job back on the queue, and the next worker picks it up.
Because the runner saves every answer as it goes (Phase 9, "resume"), the run
continues where it stopped: no question is paid for twice.

WHY asyncio.to_thread?
----------------------
arq is "async" (one program juggling many waits at once). Our runner is normal
code, and it starts its OWN async engine for the judge (asyncio.run in
score_many). An async engine can't be started inside another one, so we run
the runner in a separate thread, where it has its own space.
"""

import asyncio
from typing import Any, ClassVar

import structlog
from arq.connections import RedisSettings

from rag_eval.config import get_settings
from rag_eval.db.session import session_scope
from rag_eval.evaluation.runner import run_and_report
from rag_eval.logging_config import configure_logging, get_logger
from rag_eval.tracing import configure_tracing, flush_traces

log = get_logger(__name__)


def run_evaluation_now(run_id: str) -> None:
    """Do one run, from start to finish (normal, non-async code)."""
    settings = get_settings()
    with session_scope() as session:
        run_and_report(session, run_id, settings)
    if settings.langsmith_tracing:
        flush_traces()


async def run_evaluation(ctx: dict[str, Any], run_id: str) -> str:
    """The job arq calls for each ticket. Its name must match RUN_EVALUATION_JOB."""
    # "Correlation id": every log line written during this run, from ANY file
    # (embedder, generator, judge...), automatically gets "run_id" added.
    # Later you can ask your log tool: "show me everything about run 47434c8c".
    # (asyncio.to_thread copies these bound fields into the thread too.)
    with structlog.contextvars.bound_contextvars(run_id=run_id):
        log.info("run_started")
        try:
            await asyncio.to_thread(run_evaluation_now, run_id)
        except Exception:
            log.exception("run_failed")
            raise
        log.info("run_finished")
    return run_id


async def startup(ctx: dict[str, Any]) -> None:
    """Runs once when the worker starts."""
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")
    configure_tracing(settings)
    log.info("worker_started")


class WorkerSettings:
    """arq reads its settings from this class:  arq rag_eval.worker.tasks.WorkerSettings"""

    functions: ClassVar[list[Any]] = [run_evaluation]
    on_startup = startup
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)

    # ONE run at a time. Each run already sends 8 judge requests at once;
    # two runs in parallel would double that and hit OpenAI's rate limit.
    max_jobs = 1

    # A full run takes minutes. Stop a job that runs longer than 2 hours: it's stuck.
    job_timeout = 2 * 60 * 60
