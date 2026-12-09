# One entry point for every common task. Run `make help` to list them.
# The commands are identical locally and in CI, so "works on my machine" == "works in CI".

BACKEND := backend

# Chunking settings. 200/20 won the Phase 6 experiment (see docs/learning/phase-06-retrieval-eval.md).
# Change them per run: make ingest CHUNK_SIZE=300 CHUNK_OVERLAP=30
CHUNK_SIZE ?= 200
CHUNK_OVERLAP ?= 20
# Which search to evaluate: vector (semantic) or bm25 (keywords). make eval-retrieval RETRIEVER=bm25
RETRIEVER ?= vector
UV := cd $(BACKEND) && uv run

.PHONY: help install lint format typecheck test test-integration check doctor hooks dataset \
        up down migrate migration db-shell ingest ingest-dry-run \
        eval-retrieval results ask ask-sample eval-generation eval runs compare resume api worker \
        dashboard-install dashboard dashboard-check gate stack stack-setup stack-down stack-logs

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-17s\033[0m %s\n", $$1, $$2}'

install:  ## Create the virtualenv and install all deps from the lockfile
	cd $(BACKEND) && uv sync

lint:  ## Check code style and common bugs (does not modify files)
	$(UV) ruff check .
	$(UV) ruff format --check .

format:  ## Auto-fix style issues
	$(UV) ruff check --fix .
	$(UV) ruff format .

typecheck:  ## Static type checking with mypy
	$(UV) mypy src

test:  ## Run unit tests
	$(UV) pytest

test-integration:  ## Run slow tests that need internet/services (e.g. real SQuAD download)
	$(UV) pytest -m integration

check: lint typecheck test  ## Everything CI runs: lint + types + tests

doctor:  ## Startup self-check: loads .env and prints a safe config summary
	$(UV) python -m rag_eval

hooks:  ## Install git pre-commit hooks
	$(UV) pre-commit install

dataset:  ## Download SQuAD and build the evaluation dataset (200 questions, seed 42)
	$(UV) python -m rag_eval.data.squad_loader --num-questions 200 --seed 42

# ---------- Docker services & database (Phase 4) ----------

up:  ## Start Postgres + Redis in Docker and wait until they are healthy
	docker compose up -d --wait

down:  ## Stop the Docker services (your data is kept)
	docker compose down

migrate:  ## Apply all database migrations (create/update tables)
	cd $(BACKEND) && uv run alembic upgrade head

migration:  ## Create a new migration from model changes: make migration m="add x column"
	cd $(BACKEND) && uv run alembic revision --autogenerate -m "$(m)"

db-shell:  ## Open a SQL prompt inside the database (type \q to quit)
	docker compose exec postgres psql -U rag -d rag_eval

# ---------- Ingestion (Phase 5) ----------

ingest-dry-run:  ## Predict chunks, tokens and cost of ingestion (free: no OpenAI, no database)
	$(UV) python -m rag_eval.rag.ingest --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP) --dry-run

ingest:  ## Chunk + embed the documents into Postgres (costs ~$0.01; safe to re-run)
	$(UV) python -m rag_eval.rag.ingest --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP)

# ---------- Retrieval evaluation (Phase 6) ----------

eval-retrieval:  ## Measure search quality: Recall@K, MRR, nDCG (RETRIEVER=vector|bm25)
	$(UV) python -m rag_eval.evaluation.retrieval_eval --retriever $(RETRIEVER) --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP)

results:  ## Compare all retrieval experiments run so far
	$(UV) python -m rag_eval.evaluation.retrieval_eval --compare

# ---------- Generation (Phase 7) ----------

ask:  ## Ask the RAG pipeline your own question: make ask Q="Who won Super Bowl 50?"
	$(UV) python -m rag_eval.rag.pipeline --question "$(Q)" --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP)

ask-sample:  ## Ask N dataset questions and compare with gold answers: make ask-sample N=5
	$(UV) python -m rag_eval.rag.pipeline --sample $(or $(N),5) --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP)

eval-generation:  ## Judge answer quality with Ragas: faithfulness + relevancy (N=20, ~$0.02)
	$(UV) python -m rag_eval.evaluation.generation_eval --sample $(or $(N),20) --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP)

eval:  ## Run a full evaluation from a config: make eval CONFIG=configs/baseline.yaml
	$(UV) python -m rag_eval.evaluation.runner run --config ../$(or $(CONFIG),configs/smoke.yaml)

runs:  ## List all evaluation runs and their scores
	$(UV) python -m rag_eval.evaluation.runner list

compare:  ## Compare two runs: make compare A=3f2a B=8c1d (id prefixes from `make runs`)
	$(UV) python -m rag_eval.evaluation.runner compare $(A) $(B)

resume:  ## Continue an interrupted run: make resume RUN=3f2a
	$(UV) python -m rag_eval.evaluation.runner resume $(RUN)

api:  ## Start the web API (docs at http://localhost:8001/docs); needs `make up`
	$(UV) uvicorn rag_eval.api.main:app --reload --port 8001

gate:  ## Quality gate: 20 questions vs the limits in configs/quality-gate/ (~$0.015). RUN=<id> to check a run
	$(UV) python -m rag_eval.evaluation.quality_gate $(if $(RUN),--run $(RUN),)

worker:  ## Start the background worker that executes queued runs; needs `make up`
	$(UV) arq rag_eval.worker.tasks.WorkerSettings

# ---------- Dashboard (Phase 11) ----------

dashboard-install:  ## Install the dashboard's JavaScript packages (once; needs Node.js)
	cd frontend && npm install

dashboard:  ## Start the dashboard on http://localhost:5173 (needs `make api` and `make worker`)
	cd frontend && npm run dev

dashboard-check:  ## Lint, type-check and build the dashboard
	cd frontend && npm run lint && npm run build

# ---------- Everything in Docker (Phase 12) ----------
# The same system, but api + worker + dashboard run in containers too.
# Needs only Docker and a .env file with your keys (cp .env.example .env).
COMPOSE_APP := docker compose --profile app

stack:  ## Build and start EVERYTHING in Docker: dashboard http://localhost:5173, API :8001
	$(COMPOSE_APP) up -d --build --wait

stack-setup:  ## (once, after `make stack`) download SQuAD + ingest, inside Docker (~$0.01)
	$(COMPOSE_APP) run --rm worker python -m rag_eval.data.squad_loader --num-questions 200 --seed 42
	$(COMPOSE_APP) run --rm worker python -m rag_eval.rag.ingest --chunk-size $(CHUNK_SIZE) --chunk-overlap $(CHUNK_OVERLAP)

stack-logs:  ## Follow the logs of the api and worker containers (Ctrl+C to stop)
	$(COMPOSE_APP) logs -f api worker

stack-down:  ## Stop everything (your data is kept)
	$(COMPOSE_APP) down
