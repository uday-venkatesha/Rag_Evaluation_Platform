# Phase 12: Production Hardening 🚢

> **Goal:** turn a project that works on *my laptop* into a system that **anyone can start with one command**, that is **checked automatically** on every change, and that **refuses quality drops**.
> **Why:** this is what separates a demo from a system: repeatable deploys, automatic checks, and protection against regressions.

---

## The simple version

| Problem | Production answer | What we built |
|---|---|---|
| "It works on my machine" | **Containers**: the same box everywhere | `backend/Dockerfile`, `frontend/Dockerfile`, `make stack` |
| "I forgot to run the tests" | **CI**: a robot runs every check on every push | `.github/workflows/ci.yml` |
| "The new prompt made answers worse and nobody noticed" | **Quality gate**: unit tests for AI quality | `make gate`, `.github/workflows/quality-gate.yml` |
| "Which log lines belong to the failing run?" | **Correlation id** on every log line | `run_id` bound in the worker |

---

## Concept 1: Docker images (and why two stages)

A **Dockerfile** is a recipe for an **image**: a frozen box with Python, our code, and every package. A running image is a **container**.

```
make stack        # build the images and start everything
make stack-setup  # once: download SQuAD + embed documents, INSIDE Docker
```

Open http://localhost:5173: the same dashboard, now served by containers.

### Multi-stage builds
```
Stage 1 "builder":  Python + C compiler + uv  ──install packages──> .venv
Stage 2 "runtime":  Python + .venv + our code     (no compiler, no uv)
```
Only stage 2 is shipped. We met the reason for real: `pytrec-eval` (used by ir-measures) had no ready-made package for Linux on Apple chips, so it had to be **compiled**, and `python:3.11-slim` has no C compiler. We install the compiler in stage 1 only, and the final image never contains it.

The dashboard image goes further: Node.js builds the files, then **nginx** serves them. Node isn't in the final image at all: **93 MB**, against 1.3 GB for the Python image (mostly Ragas and its many dependencies).

### Layer caching: why the order of lines matters
```dockerfile
COPY pyproject.toml uv.lock ./     # 1. the dependency list
RUN uv sync --frozen --no-dev      # 2. install (slow)  <- cached until (1) changes
COPY src ./src                     # 3. our code         <- changes all the time
```
Docker reuses every step whose inputs didn't change. Dependencies first means a code change rebuilds in seconds, not minutes.

### Other details worth knowing
- **`--frozen` / `npm ci`:** install *exactly* the lockfile, nothing newer.
- **`--no-dev`:** no pytest, ruff or mypy in production.
- **Not root:** the app runs as user `app`. If someone broke in, they'd have few rights.
- **`.dockerignore`:** `.env` is **never** copied into an image. Keys come in at *run* time (`env_file: .env`).
- **Same folder layout as the repo** (`/app/backend`, `/app/data`, `/app/configs`), so paths like `../data/datasets` work unchanged. That's why we didn't need to turn the paths into settings.

## Concept 2: docker compose, profiles, and service names

`docker-compose.yml` now has two groups:
- **`make up`:** Postgres + Redis only, for development (you run the code with live reload).
- **`make stack`:** adds `migrate`, `api`, `worker` and `frontend` (the **"app" profile**).

Three things to notice:
1. **Inside Docker, services find each other by name:** `postgres:5432`, not `localhost:5434`. `localhost` inside a container means *that container itself*. So compose overrides `DATABASE_URL` and `REDIS_URL`.
2. **Start order with health checks:** postgres healthy → `migrate` runs once and exits → `api` + `worker` start → api healthy → `frontend` starts.
3. **`restart: unless-stopped`:** if the API crashes, Docker starts it again.

## Concept 3: CI (continuous integration)

On every push, GitHub starts fresh computers and runs three jobs **in parallel**:

| Job | Checks |
|---|---|
| backend | ruff, mypy, 115 unit tests, migrations, 30 integration tests against a **real Postgres** |
| frontend | lint, type check, production build |
| docker | both images still build |

Notice that CI needs **no API keys**: all tests use fakes. That's a payoff of the dependency injection we've used since Phase 5.

**We simulated CI's hardest part locally.** CI starts with an *empty* database, while mine already had all our runs and chunks. Tests that secretly rely on existing data pass on my laptop and fail in CI. So we stopped our database, started a throwaway empty Postgres on the same port, migrated it, and ran all 30 integration tests against it: all green.

## Concept 4: The quality gate, "unit tests for AI quality"

Normal tests prove the code **works**. They can't see that a new prompt made answers **worse**. The gate can:

```
make gate     # run the baseline settings on 20 questions, then check the limits

| Metric               | Score | Limit    |    |
| recall@5             | 0.950 | >= 0.850 | ✅ |
| faithfulness         | 0.844 | >= 0.750 | ✅ |
| refusal_rate         | 0.200 | <= 0.350 | ✅ |
...
PASSED: all 6 limits met.          (exit code 0 → CI green)
```

When a limit is missed, it exits with **code 1**, and CI turns **red**. We proved that path too, by checking the same run against impossible limits: ❌ ❌, exit code 1.

### How the limits were chosen (with data, not guesses)
1. The baseline run already had all 200 questions, so we computed its scores on the gate's **first 20** for free, from the database.
2. Each limit sits **below** that, with different amounts of room:
   - **Retrieval** is repeatable (same embeddings, same ranking), so the limits are tight. The real gate run matched the prediction exactly: recall 0.95, MRR 0.80.
   - **LLM-judged scores** wobble (faithfulness was 0.875 in the baseline and 0.844 in the gate run, on the same 20 questions), so they get more room.
3. The gate should fail on a **real drop**, not on noise. If you improve the system, **raise the limits**, so the gate protects the new level.

### Why it's a separate workflow
The gate calls OpenAI for real (about $0.03 per run, including embedding the documents), so it doesn't run on *every* push. It runs only when code that changes **answers** changes (`rag/`, `evaluation/`, `configs/`), or when you press "Run workflow". It needs your key as a GitHub **secret** (encrypted, never shown in logs). Without the secret, it's **skipped, not failed**.

## Concept 5: Correlation ids in logs

In production (`APP_ENV=prod`), logs are JSON, and every line written during a run carries its `run_id`, even lines from files that never heard of it:

```json
{"event": "run_started",  "run_id": "9ea220b6-...", "level": "info", "timestamp": "..."}
{"event": "run_finished", "run_id": "9ea220b6-...", "level": "info", "timestamp": "..."}
```

How: the worker **binds** `run_id` once (`structlog.contextvars.bound_contextvars`), and our logging setup adds bound fields to every line. With 50 runs a day, "show me everything for run 9ea220b6" becomes one search. A unit test proves that a log line from *another* file gets the run_id too.

---

## What we saw for real
- `make stack`: 6 services up. `migrate` ran and exited (0). api, worker, frontend and both databases healthy.
- A 5-question run through the **containers**: completed in about 20 s, same scores as before, **$0.0036**, with JSON logs tagged with the run_id.
- `make stack-setup` on existing data: dataset rebuilt identically, ingestion **$0.0000** ("Nothing to do"). Safe to re-run.
- Quality gate: **passed** 6/6 for $0.012. With impossible limits: **failed**, exit code 1.

## Try these
1. `make stack-logs`, then start a run from the dashboard. Find its run_id in the logs.
2. `docker compose --profile app restart api` while the dashboard is open. The health dot goes red, then green again.
3. In `configs/quality-gate/thresholds.yaml`, raise `faithfulness` to `0.95` and run `make gate RUN=<id of a gate run>` (free). Watch it fail, then **put it back**.
4. After you push: open the repo's **Actions** tab and watch CI run. Then add the `OPENAI_API_KEY` secret and start the **Quality gate** workflow by hand.

## ✅ Phase 12 checklist
- [ ] I can explain image vs container, and why we build in two stages.
- [ ] I know why a container uses `postgres:5432` and not `localhost:5434`.
- [ ] I know what CI checks, and why it needs no API keys.
- [ ] I can explain the quality gate, and how its limits were chosen.
- [ ] I know what a correlation id is for.

---

## 🎓 The whole project, in one picture

```
Phase 0-2   what to measure        Recall@K, MRR, nDCG by hand, then with ir-measures
Phase 3     ground truth           200 SQuAD questions, seeded and versioned
Phase 4-6   retrieval              Postgres + pgvector, chunking, embeddings, search, first numbers
Phase 7-8   generation             GPT answers, LangSmith traces, Ragas faithfulness + relevancy
Phase 9     experiments as data    configs → runs → compare, with a sign test
Phase 10    a service              API + queue + worker
Phase 11    for people             the dashboard and the per-question drill-down
Phase 12    production             Docker, CI, quality gate, correlated logs
```

**Ideas for later:** hybrid search (BM25 + vectors) and a reranker; "small-to-big" retrieval; prompt v2; context precision/recall metrics; a small human-labelled set to measure the judge itself.
