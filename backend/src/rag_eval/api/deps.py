"""
"Dependencies": the things API endpoints need, handed to them by FastAPI. (Phase 10)

WHAT IS DEPENDENCY INJECTION?
-----------------------------
An endpoint doesn't create its own database session or queue connection. It
ASKS for them:

    @router.get("/runs")
    def list_runs(session: Session = Depends(get_db)):
        ...

FastAPI calls get_db(), passes the result in, and cleans up afterwards.

Why bother? Because tests can swap in replacements:

    app.dependency_overrides[get_queue] = lambda: FakeQueue()

and then the same endpoint runs against a fake queue, with no Redis needed.
That's the same idea as the `client=` parameter on our Embedder and Generator.
"""

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from fastapi import Request
from sqlalchemy.orm import Session

from rag_eval.config import get_settings
from rag_eval.data.dataset_files import load_dataset
from rag_eval.data.schemas import EvalDataset
from rag_eval.db.session import session_scope
from rag_eval.tracing import trace_url_template
from rag_eval.worker.queue import JobQueue

# Paths relative to backend/, where the API is started from.
# (Phase 12 will make these settings, for the Docker containers.)
DATASETS_DIR = Path("../data/datasets")
CONFIGS_DIR = Path("../configs")


def get_db() -> Iterator[Session]:
    """A database session for one request: saved at the end, undone on error."""
    with session_scope() as session:
        yield session


def get_queue(request: Request) -> JobQueue:
    """The job queue, created once when the API starts (see main.py)."""
    queue: JobQueue = request.app.state.queue
    return queue


def get_datasets_dir() -> Path:
    return DATASETS_DIR


def get_configs_dir() -> Path:
    return CONFIGS_DIR


@lru_cache(maxsize=8)
def load_dataset_cached(dataset_dir: Path) -> EvalDataset:
    """Datasets never change once built, so we read each one from disk only once."""
    return load_dataset(dataset_dir)


@lru_cache(maxsize=1)
def get_trace_url_template() -> str | None:
    """The LangSmith trace link template (looked up once, then remembered)."""
    return trace_url_template(get_settings())
