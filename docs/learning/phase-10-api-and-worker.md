# Phase 10: The API and the Background Worker 🍽️

> **Goal:** start an evaluation with one web request, follow its progress, and fetch the results, while the slow work happens somewhere else.
> **Why:** a run takes minutes. A web request that waits for minutes times out, and the work is lost if the server restarts. The standard production answer is **API + queue + worker**.

---

## The simple version: a restaurant

| Restaurant | Our system | Does what |
|---|---|---|
| Waiter | **API** (FastAPI) | Takes the order, answers instantly: "it's coming!" Never cooks. |
| Ticket rail | **Redis** (the queue) | Holds the tickets: "run evaluation 47434c8c" |
| Cook | **Worker** (arq) | Takes the next ticket and does the slow work |
| The order board | **Postgres** | Status of every order: queued → running → completed |

```
browser ──POST /runs──> API ──ticket──> Redis ──> worker ──> answers, judges, scores
   │                     │                           │
   │ 202 "queued"        │ creates the run row       │ updates the run row
   │ (milliseconds)      ▼                           ▼
   └── GET /runs/{id} every few seconds ──> Postgres: "running 37/200" ... "completed"
```

We saw this happen for real:
```
 0.0s  status=running    answered 0/5
12.2s  status=running    answered 1/5
18.3s  status=running    answered 5/5
24.5s  status=completed  answered 5/5
```

---

## What we built

```
backend/src/rag_eval/
├── api/
│   ├── main.py            ← the app: startup (Redis pool), CORS, routers
│   ├── schemas.py         ← the exact shape of every answer (the contract)
│   ├── deps.py            ← dependencies: database session, queue, folders
│   └── routers/
│       ├── runs.py        ← start / list / show / questions / compare
│       └── info.py        ← health, datasets, config presets
└── worker/
    ├── queue.py           ← JobQueue: put a ticket on Redis
    └── tasks.py           ← the worker: take a ticket, run the Phase 9 runner
```

Run it in **three terminals**:
```bash
make up        # (once) Postgres + Redis in Docker
make api       # terminal 1: the API → open http://localhost:8001/docs
make worker    # terminal 2: the worker, waiting for tickets
```
Then in `/docs`, open **POST /runs**, click **Try it out**, send `{"name": "my-test", "sample": 5}` and execute. Copy the `id`, and call **GET /runs/{run_id}** a few times to watch it move.

> **Port 8001, not 8000:** another project on this Mac (in Docker) already uses 8000. The first test answered with the *other* app's health check! That's the same kind of conflict as Postgres on 5434 in Phase 4. Lesson: when an answer looks strange, check **who** answered.

---

## Concept 1: The endpoints (REST)

| Method + path | Does | Answers |
|---|---|---|
| `POST /runs` | start a run (body = a config, like `configs/*.yaml` but in JSON) | **202 Accepted** + the queued run |
| `GET /runs` | all runs, newest first | 200 |
| `GET /runs/{id}` | one run: status, **progress** (answered/total), config, averages | 200 / 404 |
| `GET /runs/{id}/questions` | every question: gold answer, answer, chunks (**correct ones flagged**), scores, trace id | 200 / 404 |
| `GET /runs/compare?a=..&b=..` | averages side by side + better/worse per question | 200 / 404 |
| `GET /health` | can we reach Postgres **and** Redis? | 200 / **503** |
| `GET /datasets`, `GET /configs` | what exists (for the "new run" form) | 200 |

**REST** in one sentence: URLs name *things* (`/runs/47434c8c`), and the method says what to do with them (`GET` = read, `POST` = create).

**Status codes are part of the answer:**
- **202**: "accepted, will be done later". This is the honest code for a queued job; 200 would claim it's done.
- **400**: your request can't work (e.g. those chunks were never ingested).
- **422**: your request is malformed (FastAPI does this for us: `chunk_sise` is refused).
- **503**: we can't do it *right now* (Redis is down).

---

## Concept 2: Fail fast

Before queueing a run, `POST /runs` checks that the dataset exists and the chunks are ingested and embedded. Without this, you'd wait for the worker, only to see "failed" minutes later. **Refuse obviously doomed work at the door, with a helpful message** ("run `make ingest`…").

And if Redis is down when we try to queue: the run row already exists, but no worker will ever see it. So we mark it **failed** with the reason. A run stuck in "queued" forever would be a lie.

---

## Concept 3: Schemas are a contract

`api/schemas.py` defines the exact shape of every answer. FastAPI:
1. **checks** every answer against it before sending,
2. **checks** every request (the `RunConfig` from Phase 9, so typos give a 422),
3. **generates `/docs`** from it, which is interactive documentation for free.

The dashboard in Phase 11 relies on these exact field names. Changing them breaks the dashboard, so they're treated as a promise.

---

## Concept 4: Dependency injection (again!)

Endpoints don't create their own database session or queue. They **ask** for them:
```python
def list_runs(session: Session = Depends(get_db)): ...
```
In tests we swap them: `app.dependency_overrides[get_queue] = lambda: FakeQueue()`. Then the API tests run **without Redis**, with a database that's rolled back afterwards, and with a tiny 3-question dataset. It's the same idea as `client=` on our Embedder in Phase 5.

---

## Concept 5: Worker details worth knowing

- **One run at a time** (`max_jobs = 1`). Each run already sends 8 judge requests at once. Two runs would double that and hit OpenAI's rate limit.
- **No double runs:** each ticket's id is `run-<run id>`, and Redis refuses a second identical ticket.
- **If the worker dies mid-run,** arq puts the job back, and Phase 9's save-as-you-go means the next attempt **continues** instead of starting over.
- **`asyncio.to_thread`:** arq is async, and our runner starts its *own* async engine for the judge. You can't start one inside another, so the runner gets its own thread.
- **CORS:** browsers block a page on one address (dashboard, `:5173`) from calling an API on another (`:8001`) unless the API allows it. We allow **only** our dashboard, not every website.

---

## Try these
1. Start `make api` but **not** the worker, and POST a run. It stays **queued**. Now start `make worker`: it picks the ticket up. (The queue kept the order while the cook was away.)
2. Stop Redis (`docker compose stop redis`) and open `/health`: **503**, `"queue": false`. Start it again with `docker compose start redis`.
3. POST `{"name": "x", "chunk_size": 777}` and read the 400 message.

## ✅ Phase 10 checklist
- [ ] I can explain API vs queue vs worker with the restaurant picture.
- [ ] I know why `POST /runs` answers 202 and not 200.
- [ ] I can explain "fail fast" and why a queue failure marks the run failed.
- [ ] I started a run from `/docs` and watched its status change.
- [ ] I know why the tests need no Redis (dependency overrides).

**Next: Phase 11.** The React dashboard: a runs list, a run detail page with charts and a drill-down per question, a compare page, and a "new run" form, all built on these endpoints.
