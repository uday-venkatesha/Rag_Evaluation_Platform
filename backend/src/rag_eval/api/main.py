"""
The web API: the front door of the evaluation system. (Phase 10)

    make api        # start it, then open http://localhost:8001/docs
                    # (port 8001, not the usual 8000: another project on this Mac uses 8000)

/docs is interactive documentation that FastAPI builds from our code: every
endpoint, every field, and a "Try it out" button to call it from the browser.

WHAT HAPPENS WHEN YOU START A RUN
---------------------------------
    browser ──POST /runs──> API ──ticket──> Redis ──> worker (make worker)
       │                     │                          │
       │  "queued" (instant) │ creates the run row      │ answers, judges, scores,
       │<────────────────────┘ in Postgres              │ updates the run row
       │                                                │
       └──GET /runs/{id} every few seconds──> API reads Postgres: "running 37/200"...
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag_eval.api.routers import info, runs
from rag_eval.config import get_settings
from rag_eval.logging_config import configure_logging
from rag_eval.worker.queue import JobQueue

# The dashboard (Phase 11) runs on this address during development.
DASHBOARD_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Code that runs ONCE when the API starts (before `yield`) and stops (after).
    We open the Redis connection pool here and reuse it for every request.
    """
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")
    redis = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    app.state.queue = JobQueue(redis)
    yield  # <- the API serves requests here
    await redis.aclose()


app = FastAPI(
    title="RAG Evaluation API",
    description="Start evaluation runs, follow their progress and compare their results.",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS: browsers block a web page from calling an API on a DIFFERENT address
# (the dashboard on :5173, the API on :8000) unless the API allows it. Here we
# allow ONLY our dashboard, not every website on the internet.
app.add_middleware(
    CORSMiddleware,
    allow_origins=DASHBOARD_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(info.router)
app.include_router(runs.router)
