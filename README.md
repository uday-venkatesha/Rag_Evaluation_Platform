# RAG Evaluation Dashboard

Measure the quality of a Retrieval-Augmented Generation (RAG) system:

- **Retrieval:** Recall@K, MRR, nDCG (via `ir-measures`)
- **Generation:** Faithfulness, Answer Relevance (via `Ragas`)
- **Observability:** traces and experiments (via `LangSmith`)

Built in phases as a learning project. See `docs/learning/` for the what and why of every phase.

## Quick start (backend)

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.11, Docker (from Phase 4).

```bash
cp .env.example .env      # then put your real OPENAI_API_KEY in .env
make install              # create .venv and install locked dependencies
make hooks                # install git pre-commit hooks (once)
make check                # lint + type-check + tests
make doctor               # startup self-check: validates config
make dataset              # download SQuAD and build the 200-question eval dataset
make up                   # start Postgres (+pgvector) and Redis in Docker
make migrate              # create the database tables
make ingest-dry-run       # predict chunks/tokens/cost (free)
make ingest               # chunk + embed documents into Postgres (~$0.01)
make eval-retrieval       # measure search quality: Recall@K, MRR, nDCG
make results              # compare all retrieval experiments
make ask Q="..."          # ask the RAG pipeline a question (traced in LangSmith if enabled)
make ask-sample N=5       # ask 5 dataset questions, compare with gold answers
make eval-generation      # judge 20 answers with Ragas: faithfulness + relevancy (~$0.01)
make eval CONFIG=configs/baseline.yaml   # full run: all 5 metrics, saved in Postgres (~$0.15)
make runs                 # list all runs and their scores
make compare A=<id> B=<id>   # compare two runs, question by question
make api                  # web API on http://localhost:8001/docs (start runs, read results)
make worker               # background worker that executes queued runs
```

## Quick start (dashboard)

Prerequisites: Node.js 20+. Three terminals, after `make up`:

```bash
make api                  # terminal 1: the API
make worker               # terminal 2: the worker
make dashboard-install    # (once) install the dashboard's packages
make dashboard            # terminal 3: open http://localhost:5173
make dashboard-check      # lint + type-check + build the dashboard
```

Run `make help` to list all commands.

## Project status

| Phase | Topic | Status |
|---|---|---|
| 0 | Metrics by hand | ✅ |
| 1 | Project skeleton | ✅ |
| 2 | Retrieval metrics (ir-measures) | ✅ |
| 3 | Evaluation dataset (SQuAD) | ✅ |
| 4 | Docker, Postgres + pgvector, migrations | ✅ |
| 5 | Ingestion: chunking + OpenAI embeddings | ✅ |
| 6 | Retriever + first evaluation (vector vs BM25, chunk sizes) | ✅ |
| 7 | Generation (GPT) + LangSmith tracing | ✅ |
| 8 | Generation metrics with Ragas (faithfulness, answer relevancy) | ✅ |
| 9 | Evaluation runner: configs → runs in Postgres, all 5 metrics, compare | ✅ |
| 10 | FastAPI backend + Redis queue + background worker | ✅ |
| 11 | React dashboard: runs, drill-down per question, compare, new run | ✅ |
| 12 | Production: Docker, CI, quality gate | ⏳ |
