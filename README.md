# RAG Evaluation Dashboard

[![CI](https://github.com/uday-venkatesha/Rag_Evaluation_Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/uday-venkatesha/Rag_Evaluation_Platform/actions/workflows/ci.yml)

Measure the quality of a Retrieval-Augmented Generation (RAG) system, run experiments, and find out **why** an answer went wrong.

- **Retrieval:** Recall@K, MRR, nDCG (via `ir-measures`)
- **Generation:** Faithfulness, Answer Relevance (via `Ragas`, LLM-as-judge)
- **Observability:** a trace for every question (via `LangSmith`)
- **Dashboard:** start runs, follow them live, compare them, drill into any question
- **Quality gate:** CI fails if quality drops below set limits

Built in phases as a learning project. See [`docs/learning/`](docs/learning/) for the what and why of every phase.

## Architecture

```
   Browser
      │  http://localhost:5173
      ▼
┌─────────────┐   HTTP/JSON    ┌─────────────┐   ticket    ┌─────────┐
│  Dashboard  │ ─────────────> │     API     │ ──────────> │  Redis  │
│ React + TS  │                │   FastAPI   │             │ (queue) │
└─────────────┘                └──────┬──────┘             └────┬────┘
                                      │ reads                   │ next ticket
                                      ▼                         ▼
                               ┌─────────────┐   writes   ┌─────────────┐
                               │  Postgres   │ <───────── │   Worker    │
                               │ + pgvector  │            │    (arq)    │
                               └─────────────┘            └──────┬──────┘
                         chunks, embeddings, runs,               │ answer + judge
                         per-question results                    ▼
                                                     OpenAI (GPT, embeddings)
                                                     LangSmith (traces)
```

- The **API** only accepts jobs and reads results. It never does slow work.
- The **worker** does each run: search, answer, judge, score. It saves as it goes, so an interrupted run resumes.
- **Postgres** is the single source of truth. Thanks to pgvector, it is also the vector search.

## Baseline results (200 SQuAD questions)

| Recall@5 | MRR | nDCG@10 | Faithfulness | Answer relevancy | Refusal rate | Contains gold | Cost |
|---|---|---|---|---|---|---|---|
| 0.945 | 0.854 | 0.883 | 0.886 | 0.769 | 0.155 | 0.775 | $0.13 |

Settings: 200-character chunks, `text-embedding-3-small`, `gpt-4o-mini` (answers and judge). Bigger 500-character chunks rank the correct document **worse** (MRR 0.818, 32 questions worse vs 16 better, sign test p = 0.03), so 200 stays the default. See [Phase 9](docs/learning/phase-09-evaluation-runner.md).

## Quick start A: everything in Docker

Needs only [Docker](https://www.docker.com/) and an OpenAI API key.

```bash
cp .env.example .env      # put your real OPENAI_API_KEY in .env
make stack                # build + start everything (the first build is slow)
make stack-setup          # once: download SQuAD + embed the documents (~$0.01)
```

Open **http://localhost:5173**, go to **New run**, and start the `smoke` preset (5 questions, about $0.004).

```bash
make stack-logs           # follow the api + worker logs (JSON, each line tagged with its run_id)
make stack-down           # stop everything (your data is kept)
```

## Quick start B: development mode

For changing the code: only Postgres and Redis run in Docker, and you run the rest with live reload.
Needs [uv](https://docs.astral.sh/uv/), Node.js 20.19+ and Docker.

```bash
cp .env.example .env      # put your real OPENAI_API_KEY in .env
make install              # Python packages (exactly as in uv.lock)
make hooks                # git pre-commit hooks (once)
make up                   # Postgres (+pgvector) and Redis in Docker
make migrate              # create the database tables
make dataset              # download SQuAD, build the 200-question dataset
make ingest               # chunk + embed the documents (~$0.01)
```

Then use three terminals:
```bash
make api                  # API on http://localhost:8001/docs
make worker               # executes queued runs
make dashboard-install    # (once)
make dashboard            # dashboard on http://localhost:5173
```

Use A **or** B at one time, because both use ports 8001 and 5173.

## Commands

```bash
make check                # backend: lint + type-check + unit tests
make test-integration     # backend: tests against real Postgres (needs `make up`)
make dashboard-check      # dashboard: lint + type-check + build
make doctor               # check the config (.env) without showing secrets

make eval CONFIG=configs/baseline.yaml   # a full run from the command line (~$0.13)
make runs                 # list all runs and their scores
make compare A=<id> B=<id>   # compare two runs, question by question
make resume RUN=<id>      # continue an interrupted run
make gate                 # quality gate: 20 questions vs the limits (~$0.015)

make ask Q="..."          # ask the RAG system one question
make eval-retrieval       # search quality only (no LLM answers or judge)
```

Run `make help` to list them all.

## Quality gate and CI

| Workflow | When | What |
|---|---|---|
| **CI** (`.github/workflows/ci.yml`) | every push / pull request | backend lint, types, unit + integration tests (real Postgres); dashboard lint + build; Docker images build |
| **Quality gate** (`.github/workflows/quality-gate.yml`) | when RAG/evaluation code or configs change, or by hand | a real 20-question run, checked against [`configs/quality-gate/thresholds.yaml`](configs/quality-gate/thresholds.yaml) |

The quality gate needs your OpenAI key as a GitHub secret: **Settings → Secrets and variables → Actions → New repository secret**, name `OPENAI_API_KEY`. Without it, the gate is skipped (not failed).

## Project layout

```
backend/            Python: RAG pipeline, evaluation, API, worker (FastAPI, arq, SQLAlchemy)
  src/rag_eval/     data/ rag/ evaluation/ db/ api/ worker/
  tests/            unit/ (fast, no services) and integration/ (real Postgres)
  Dockerfile        one image for the API and the worker
frontend/           React + TypeScript dashboard (Vite, TanStack Query, Recharts)
  Dockerfile        build with Node.js, serve with nginx
configs/            experiment presets (YAML); quality-gate/ holds the gate's run + limits
data/               datasets and results (git-ignored; rebuilt by `make dataset`)
docs/learning/      one note per phase: what we built and why
```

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
| 12 | Production: Docker images, CI, quality gate, correlated logs | ✅ |

**Ideas for later:** hybrid search (BM25 + vectors) and a reranker; "small-to-big" retrieval (search small chunks, give the LLM bigger ones); prompt v2; context precision/recall; a stricter human-checked judge set.
