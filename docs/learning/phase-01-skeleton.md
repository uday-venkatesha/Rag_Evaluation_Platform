# Phase 1: Project Skeleton and Engineering Hygiene

> **Goal:** a project with no AI in it yet, but with the foundation every production system needs.
> **Why now?** Every later phase builds on this. Retrofitting config, tests and linting onto messy code is painful. Starting with them is cheap.

---

## What we built

```
Rag_evaluation_dashboard/
├── .env.example              # list of required settings (committed, no secrets)
├── .gitignore                # keeps .env, caches, venvs out of git
├── .pre-commit-config.yaml   # checks that run on every `git commit`
├── Makefile                  # one command per task: make check, make test...
├── README.md
└── backend/
    ├── .python-version       # pins Python 3.11 for uv
    ├── pyproject.toml        # dependencies + tool config (ruff, pytest, mypy)
    ├── uv.lock               # exact versions of EVERY package (auto-generated)
    ├── src/rag_eval/
    │   ├── config.py         # all settings, loaded from env
    │   ├── logging_config.py # structured logs (pretty in dev, JSON in prod)
    │   └── __main__.py       # `python -m rag_eval` startup self-check
    └── tests/
        ├── conftest.py       # isolates every test from your real .env
        └── unit/             # test_config.py, test_logging.py
```

---

## The concepts, one by one

### 1. Dependency management with `uv` and a lockfile
- `pyproject.toml` says **what** we need: `pydantic>=2.7`.
- `uv.lock` records **exactly** what was installed: `pydantic==2.14.4`, plus every sub-dependency.
- **Why it matters:** without a lockfile, installing next month could pull a newer version that breaks your code, and you'd never know why "it worked yesterday". With a lockfile, your laptop, CI and production all run the *same* bytes. **Commit `uv.lock`.**
- `uv` keeps a project-local virtual environment (`backend/.venv`) so this project's packages never clash with other projects or with your Anaconda install.
- Dev tools (pytest, ruff, mypy) are in a separate `dev` group, so they never ship to production.

### 2. The `src/` layout
Code lives in `backend/src/rag_eval/`, not directly in `backend/`. This forces tests to import the *installed* package (exactly like production does) rather than accidentally importing loose files from the current folder. It's a small detail that prevents a whole class of "works in tests, breaks in prod" bugs.

### 3. Configuration from the environment (12-factor)
Look at `config.py`. Key ideas:
- **Config is not code.** The API key, model names and database URL come from env vars or `.env`. The same code runs everywhere; only the environment changes.
- **Typed and validated.** `app_env: Literal["dev","test","prod"]`. If someone sets `APP_ENV=staging`, startup fails immediately instead of behaving strangely later.
- **Fail fast, with a human message.** A missing key produces:
  ```
  [config error] Invalid configuration. Copy .env.example to .env and fill it in.
    - OPENAI_API_KEY: Field required
  ```
  The alternative is a cryptic `401 Unauthorized` halfway through a 20-minute evaluation run.
- **`SecretStr`** shows `**********` in logs, reprs and errors. Leaking API keys into logs is one of the most common real-world security incidents.
- **Cross-field rules.** The `model_validator` enforces "tracing on → LangSmith key required".
- **`@lru_cache` on `get_settings()`** means settings load once, and everyone shares the same object.

### 4. Secrets hygiene
- `.env` holds real secrets and is **git-ignored**.
- `.env.example` documents every variable with fake values and **is committed**. New teammates (or future you) run `cp .env.example .env` and they're set.
- The pre-commit hook `detect-private-key` is a second safety net.

### 5. Structured logging
```python
log.info("chunks_embedded", count=120, seconds=3.2)
```
- **Dev:** coloured, readable lines.
- **Prod** (`APP_ENV=prod`): one JSON object per line:
  `{"event": "chunks_embedded", "count": 120, "run_id": "run-123", "level": "info", ...}`
- **Why:** in production you don't read logs, you **query** them: "show all errors for run_id=run-123". That only works if the fields are structured. `bind_contextvars(run_id=...)` attaches the run id to every log line automatically. We'll rely on this heavily once evaluation runs execute in a background worker.

### 6. Automated quality checks
| Tool | Command | Catches |
|---|---|---|
| **ruff** (lint) | `make lint` | Unused imports, likely bugs, inconsistent style |
| **ruff** (format) | `make format` | Formatting debates; the tool decides |
| **mypy** (strict) | `make typecheck` | Type errors *before* running: e.g. passing `str` where `int` is expected |
| **pytest** | `make test` | Behaviour regressions |
| **pre-commit** | runs on `git commit` | All of the above, plus secrets and huge files, before they enter history |

`make check` runs everything CI will run (Phase 12). **Same commands locally and in CI means no surprises.**

### 7. Tests that are isolated
`conftest.py` has an `autouse` fixture that runs before *every* test. It moves into an empty temp folder and deletes all config env vars. So tests:
- never read your real `.env`,
- never accidentally use (or leak) your real API key,
- behave the same on any machine.

Note what we tested: not "does pydantic work", but **our requirements**: loads from env, loads from `.env`, fails clearly when a key is missing, rejects invalid values, never exposes secrets, and JSON logs are parseable with our fields.

---

## Try it yourself

```bash
cd ~/Projects/Rag_evaluation_dashboard
make help          # list commands
make check         # lint + types + 8 tests, all green
make doctor        # fails: no .env yet, so you see the friendly error
cp .env.example .env
# edit .env: put your real OPENAI_API_KEY
make doctor        # ✅ startup_check_ok ... openai_api_key=**********
APP_ENV=prod make doctor   # same, but as JSON
```

**Experiments to build intuition:**
1. Set `APP_ENV=staging` in `.env` and run `make doctor`. What happens?
2. Set `LANGSMITH_TRACING=true` with no key. What message do you get?
3. Add an unused `import os` to `config.py` and run `make lint`. Then run `make format` and see what changes.
4. Change `assert record["count"] == 120` to `121` in `test_logging.py` and run `make test`. Read how pytest explains the failure. Then change it back!

---

## ✅ Phase 1 checklist
- [ ] I know why `uv.lock` is committed and `.env` is not.
- [ ] I can explain "fail fast" and why config is validated at startup.
- [ ] I know why logs are structured (JSON) in production.
- [ ] `make check` passes on my machine, and `make doctor` works with my real key.

**Next: Phase 2.** We install `ir-measures` and make it reproduce the Phase 0 hand calculations exactly: 0.25, 0.75, 0.75, 0.6220.
