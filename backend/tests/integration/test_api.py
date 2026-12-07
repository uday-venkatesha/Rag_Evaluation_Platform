"""
Integration tests for the web API: real database, FAKE job queue, tiny dataset.

FastAPI's TestClient sends HTTP requests to the app without starting a server.
We swap three dependencies (see api/deps.py) for test versions:
    get_db            -> the rolled-back test session (nothing is kept)
    get_queue         -> FakeQueue (remembers run ids; no Redis needed)
    get_datasets_dir  -> a temporary folder with the 3-question test dataset
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from rag_eval.api.deps import (
    get_configs_dir,
    get_datasets_dir,
    get_db,
    get_queue,
    get_trace_url_template,
)
from rag_eval.api.main import app
from rag_eval.data.dataset_files import save_dataset
from rag_eval.db.models import Collection
from rag_eval.evaluation.runner import execute_run
from rag_eval.rag.ingest import collection_name
from tests.integration.test_runner import DATASET, FakeJudge, FakePipeline

REPO_CONFIGS = Path(__file__).parents[3] / "configs"
TRACE_TEMPLATE = "https://smith.example/r/{trace_id}"

# A valid request body: the test dataset, with settings whose collection we create.
RUN_REQUEST = {"name": "api-test", "dataset": "test-runner", "chunk_size": 200, "chunk_overlap": 20}


class FakeQueue:
    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.enqueued: list[str] = []

    async def enqueue_run(self, run_id: str) -> None:
        if not self.healthy:
            raise ConnectionError("Redis is down")
        self.enqueued.append(run_id)

    async def is_healthy(self) -> bool:
        return self.healthy


@pytest.fixture
def queue() -> FakeQueue:
    return FakeQueue()


@pytest.fixture
def client(db_session: Session, queue: FakeQueue, tmp_path: Path) -> Iterator[TestClient]:
    save_dataset(DATASET, tmp_path / DATASET.name, source_url="test", source_sha256="test")
    # The collection POST /runs checks for (empty is fine: "fully embedded").
    db_session.add(
        Collection(
            name=collection_name(DATASET.name, 200, 20, "text-embedding-3-small"),
            chunk_size=200,
            chunk_overlap=20,
            embedding_model="text-embedding-3-small",
        )
    )
    db_session.flush()

    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_queue] = lambda: queue
    app.dependency_overrides[get_datasets_dir] = lambda: tmp_path
    app.dependency_overrides[get_configs_dir] = lambda: REPO_CONFIGS
    app.dependency_overrides[get_trace_url_template] = lambda: TRACE_TEMPLATE
    yield TestClient(app)  # (not `with TestClient(...)`: that would connect to real Redis)
    app.dependency_overrides.clear()


def finished_run(db_session: Session, client: TestClient) -> str:
    """Start a run through the API, then execute it with the fakes (like the worker would)."""
    run_id: str = client.post("/runs", json=RUN_REQUEST).json()["id"]
    execute_run(db_session, run_id, DATASET, FakePipeline(), FakeJudge())  # type: ignore[arg-type]
    return run_id


# ===========================================================================


@pytest.mark.integration
def test_starting_a_run_queues_it(client: TestClient, queue: FakeQueue) -> None:
    response = client.post("/runs", json=RUN_REQUEST)

    assert response.status_code == 202  # "accepted: will be done later"
    run = response.json()
    assert run["status"] == "queued"
    assert run["progress"] == {"answered": 0, "total": 3}
    assert run["config"]["chunk_size"] == 200
    assert queue.enqueued == [run["id"]]  # the ticket for the worker


@pytest.mark.integration
def test_a_typo_in_the_config_is_refused(client: TestClient, queue: FakeQueue) -> None:
    response = client.post("/runs", json={**RUN_REQUEST, "chunk_sise": 500})

    assert response.status_code == 422
    assert "chunk_sise" in response.text
    assert queue.enqueued == []


@pytest.mark.integration
def test_a_run_without_ingested_chunks_is_refused(client: TestClient, queue: FakeQueue) -> None:
    response = client.post("/runs", json={**RUN_REQUEST, "chunk_size": 777})

    assert response.status_code == 400
    assert "make ingest" in response.json()["detail"]
    assert queue.enqueued == []  # fail fast: nothing queued


@pytest.mark.integration
def test_when_the_queue_is_down_the_run_is_marked_failed(
    client: TestClient, queue: FakeQueue, db_session: Session
) -> None:
    queue.healthy = False

    response = client.post("/runs", json=RUN_REQUEST)

    assert response.status_code == 503
    runs = client.get("/runs").json()
    assert runs[0]["status"] == "failed"
    assert "Could not queue" in runs[0]["error"]


@pytest.mark.integration
def test_unknown_run_is_404(client: TestClient) -> None:
    assert client.get("/runs/no-such-run").status_code == 404
    assert client.get("/runs/compare", params={"a": "x", "b": "y"}).status_code == 404


@pytest.mark.integration
def test_a_finished_run_shows_its_metrics_and_questions(
    client: TestClient, db_session: Session
) -> None:
    run_id = finished_run(db_session, client)

    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed"
    assert run["progress"] == {"answered": 3, "total": 3}
    assert run["metrics"]["recall@5"] == 1.0

    questions = client.get(f"/runs/{run_id}/questions").json()
    assert len(questions) == 3
    first = questions[0]
    assert first["question"] == "Capital of France?"
    assert first["gold_answers"] == ["Paris"]
    assert first["correct_doc_ids"] == ["d1"]
    assert first["contexts"][0]["is_correct_document"] is True  # the chunk came from d1
    assert first["metrics"]["faithfulness"] == 1.0


@pytest.mark.integration
def test_two_runs_can_be_compared(client: TestClient, db_session: Session) -> None:
    run_a = finished_run(db_session, client)
    run_b = finished_run(db_session, client)

    comparison = client.get("/runs/compare", params={"a": run_a, "b": run_b}).json()

    assert comparison["questions_in_both"] == 3
    mrr = next(row for row in comparison["metrics"] if row["name"] == "mrr")
    assert mrr["delta"] == 0.0  # same fakes, same results
    assert comparison["changed"] == []


@pytest.mark.integration
def test_health_reports_each_dependency(client: TestClient, queue: FakeQueue) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": True, "queue": True}

    queue.healthy = False
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["queue"] is False


@pytest.mark.integration
def test_datasets_and_config_presets_are_listed(client: TestClient) -> None:
    datasets = client.get("/datasets").json()
    assert datasets == [{"name": "test-runner", "documents": 3, "questions": 3}]

    presets = client.get("/configs").json()
    files = [preset["file"] for preset in presets]
    assert "baseline.yaml" in files
    assert "chunks-500.yaml" in files


@pytest.mark.integration
def test_tracing_tells_the_dashboard_how_to_link_traces(client: TestClient) -> None:
    assert client.get("/tracing").json() == {
        "enabled": True,
        "trace_url_template": TRACE_TEMPLATE,
    }
