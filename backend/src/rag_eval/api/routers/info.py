"""
Small endpoints: health check, datasets and ready-made configs. (Phase 10)

    GET /health     are the database and the queue reachable?
    GET /datasets   which evaluation datasets exist
    GET /configs    the ready-made configs in configs/ (for the "new run" form)
    GET /tracing    how to link to a LangSmith trace (for the dashboard)

WHY A HEALTH ENDPOINT?
----------------------
In production, something (Docker, a load balancer, a monitoring tool) asks
"/health" every few seconds. If the answer isn't 200, it raises an alarm or
restarts the service. It must check the things the API really depends on,
not just say "I'm alive".
"""

from pathlib import Path

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from rag_eval.api.deps import (
    get_configs_dir,
    get_datasets_dir,
    get_db,
    get_queue,
    get_trace_url_template,
    load_dataset_cached,
)
from rag_eval.api.schemas import ConfigPreset, DatasetInfo, Health, Tracing
from rag_eval.evaluation.run_config import load_run_config
from rag_eval.worker.queue import JobQueue

router = APIRouter(tags=["info"])


@router.get("/health", response_model=Health)
async def health(
    response: Response,
    session: Session = Depends(get_db),
    queue: JobQueue = Depends(get_queue),
) -> Health:
    """200 if Postgres and Redis both answer, 503 if not."""
    try:
        session.execute(text("SELECT 1"))
        database_ok = True
    except Exception:
        database_ok = False
    queue_ok = await queue.is_healthy()

    if database_ok and queue_ok:
        return Health(status="ok", database=True, queue=True)
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Health(status="degraded", database=database_ok, queue=queue_ok)


@router.get("/datasets", response_model=list[DatasetInfo])
def list_datasets(datasets_dir: Path = Depends(get_datasets_dir)) -> list[DatasetInfo]:
    """Every dataset folder, with its number of documents and questions."""
    datasets = []
    if datasets_dir.is_dir():
        for folder in sorted(datasets_dir.iterdir()):
            if (folder / "manifest.json").exists():
                dataset = load_dataset_cached(folder)
                datasets.append(
                    DatasetInfo(
                        name=dataset.name,
                        documents=len(dataset.documents),
                        questions=len(dataset.queries),
                    )
                )
    return datasets


@router.get("/configs", response_model=list[ConfigPreset])
def list_configs(configs_dir: Path = Depends(get_configs_dir)) -> list[ConfigPreset]:
    """The ready-made experiment configs (configs/*.yaml)."""
    presets = []
    for path in sorted(configs_dir.glob("*.yaml")):
        presets.append(ConfigPreset(file=path.name, config=load_run_config(path)))
    return presets


@router.get("/tracing", response_model=Tracing)
def tracing(template: str | None = Depends(get_trace_url_template)) -> Tracing:
    """Is tracing on, and how to build a link to one question's trace."""
    return Tracing(enabled=template is not None, trace_url_template=template)
