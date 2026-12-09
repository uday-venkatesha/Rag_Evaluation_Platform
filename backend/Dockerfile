# The image for the API AND the worker (same code, different start command). (Phase 12)
#
# WHAT IS A DOCKERFILE?
#   A recipe for an "image": a frozen box with Python, our code and every
#   package installed. Anyone (a teammate, CI, a server) runs the same box,
#   so "works on my machine" means "works everywhere".
#
# WHY TWO STAGES ("multi-stage build")?
#   Stage 1 (builder) has the tools to INSTALL packages (uv).
#   Stage 2 (runtime) gets only the RESULT: Python + the installed packages
#   + our code. The final image is smaller and contains no build tools.
#
# Build it:   docker compose --profile app build      (see `make stack`)

# ---------- Stage 1: install the packages ----------
FROM python:3.11-slim AS builder

# A C compiler: one package (pytrec-eval, used by ir-measures) has no ready-made
# build for every computer, so it is compiled from source. The compiler stays
# in THIS stage only; the final image doesn't need it (that's the point of two stages).
RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the `uv` program from its official image (pinned to the version we use locally).
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /bin/uv

WORKDIR /app/backend
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# First ONLY the dependency list. Docker caches each step: as long as these two
# files don't change, the slow "install packages" step is reused, even when
# our code changes. (This makes rebuilding after a code change take seconds.)
COPY pyproject.toml uv.lock ./
# --frozen: install EXACTLY what uv.lock says.  --no-dev: no test/lint tools.
RUN uv sync --frozen --no-dev --no-install-project

# Then our own code, installed into the same virtual environment.
COPY src ./src
RUN uv sync --frozen --no-dev


# ---------- Stage 2: the image we actually run ----------
FROM python:3.11-slim AS runtime

# Don't run as "root" (the all-powerful user). If someone ever broke into the
# app, they'd be stuck as an ordinary user with few rights.
RUN useradd --create-home --uid 1000 app

# The SAME folder layout as the repo (/app/backend, /app/data, /app/configs), so
# paths like "../data/datasets" work exactly as they do on your laptop.
WORKDIR /app/backend
COPY --from=builder /app/backend/.venv ./.venv
COPY src ./src
COPY alembic ./alembic
COPY alembic.ini ./

# Use the virtual environment's Python and programs (uvicorn, arq, alembic).
ENV PATH="/app/backend/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    APP_ENV=prod

USER app

# By default: start the API. The worker uses the same image with another command.
EXPOSE 8001
CMD ["uvicorn", "rag_eval.api.main:app", "--host", "0.0.0.0", "--port", "8001"]
