# Phase 4: Infrastructure (Docker, Postgres + pgvector, Migrations)

> **Goal:** a real database that can store documents, their embeddings and evaluation results, and can do "find the most similar meaning" searches.
> **Why:** so far our data lives in files. A production system needs a database that many parts (the worker, the API, the dashboard) can read and write safely at the same time.

---

## The simple version

| Thing | Everyday analogy |
|---|---|
| **Docker** | A shipping container: the program plus everything it needs, packed in a box that runs the same on any computer |
| **Postgres** | A very reliable filing cabinet with strict rules about what goes in each drawer |
| **pgvector** | An add-on for the cabinet that can answer: "which items are most *similar in meaning* to this one?" |
| **Redis** | A fast notice board. From Phase 10 it holds the queue of evaluation jobs to do. |
| **Models** (`models.py`) | The design of each drawer, written in Python |
| **Migrations** (Alembic) | A logbook of every change to the drawer design, so any copy of the cabinet can be brought up to date step by step |

---

## What we built

```
docker-compose.yml                  ← starts Postgres (+pgvector) and Redis
backend/
├── alembic.ini                     ← Alembic settings
├── alembic/
│   ├── env.py                      ← tells Alembic where the DB is + what tables should exist
│   └── versions/
│       └── 2026_12_04_..._create_initial_tables.py   ← migration #1
├── src/rag_eval/db/
│   ├── models.py                   ← the 5 tables, as Python classes
│   └── session.py                  ← how to connect (engine + session)
└── tests/integration/test_database.py   ← 5 tests against the real database
```

**New commands** (see `make help`):
```bash
make up          # start Postgres + Redis (waits until healthy)
make migrate     # create/update the tables
make db-shell    # open a SQL prompt in the database (\dt = list tables, \q = quit)
make down        # stop the services (data is kept)
make migration m="add a column"   # create a new migration after changing models.py
```

---

## Concept 1: Docker and Docker Compose

Without Docker, you'd install Postgres on your Mac, find the right version, install the pgvector add-on, and hope your teammates did the same.

With Docker, `docker-compose.yml` says "run the official `pgvector/pgvector:pg17` image", and **everyone gets exactly the same database** with one command: `make up`.

Things worth noticing in `docker-compose.yml`:
- **`ports: "5434:5432"`**: inside the container Postgres listens on 5432 (its normal port). On your Mac we expose it on **5434**, because your Mac already runs another Postgres on 5432 and another project uses 5433. We found that conflict when the first start failed with `address already in use`.
- **`volumes`**: the database files are stored in a Docker volume, so your data survives `make down` / `make up`.
- **`healthcheck`**: Docker repeatedly asks Postgres "are you ready?". `make up` waits for "yes", so the next command never runs against a half-started database.

---

## Concept 2: The tables (`models.py`)

```
documents ──< chunks >── collections          eval_runs ──< eval_results
  (2,067       (pieces +    (chunking +          (one run:      (one row per
  paragraphs)  embeddings)  model setup)         settings +     question)
                                                 average scores)
```
(`──<` means "one to many": one document has many chunks.)

| Table | Holds | Example row |
|---|---|---|
| `documents` | The searchable paragraphs | `doc-005-048`, "Teacher", "For the salary year…" |
| `collections` | One search setup | id 1, chunk size 500, overlap 50, `text-embedding-3-small` |
| `chunks` | Pieces of documents + their **embedding** (`vector(1536)`) | collection 1, `doc-005-048`, piece 0, "For the salary…", [0.12, -0.83, …] |
| `eval_runs` | One evaluation run | id `3f2a…`, status `completed`, `{"top_k": 5}`, `{"mrr": 0.76}` |
| `eval_results` | One question's result in a run | run `3f2a…`, question `56e77…`, `["doc-005-048", …]`, `{"mrr": 1.0}` |

### Why a separate `collections` table?
In Phase 6 we'll try different chunk sizes. Each try is its own **collection**, so the chunks for "size 300" and "size 800" sit side by side without mixing, and each evaluation run records which collection it used.

### Rules the DATABASE enforces (not just our Python code)
| Rule | What it prevents | Tested by |
|---|---|---|
| **Foreign key** | A chunk pointing to a document that doesn't exist | `test_database_refuses_chunk_of_unknown_document` |
| **Unique constraint** | The same chunk stored twice | `test_database_refuses_the_same_chunk_twice` |
| **`vector(1536)`** | An embedding with the wrong number of values | `test_wrong_embedding_size_is_refused` |

Why enforce rules in the database too? Because **many programs** will write to it (the worker, the API, scripts). Python checks only protect the code that runs them. Database rules protect the data from *everyone*.

### JSONB columns
`eval_runs.config`, `eval_runs.aggregate_metrics` and `eval_results.metrics` are **JSONB**: a whole dictionary stored in one column. We use it where the exact keys will grow over time (new settings, new metrics), so we don't need a migration for every new metric.

---

## Concept 3: Engine and session (`session.py`)

- **Engine** = the connection to Postgres. It keeps a **pool** of open connections and reuses them. Created **once**.
- **Session** = one unit of work. Inside `with session_scope() as session:` you add and change things. At the end, either **everything is saved (commit)** or, if an error happened, **everything is undone (rollback)**. The database is never left half-updated, so a run never ends up with only half of its results saved.

---

## Concept 4: Migrations (Alembic)

**The problem:** you change `models.py` (say, add a `cost_usd` column). Your database doesn't change by itself. Your teammate's database, the CI database and the production database don't either. How does every copy get the same change, safely?

**The answer: migrations.** Each change is a small numbered script with two halves:
- `upgrade()`: apply the change,
- `downgrade()`: undo it.

The database remembers which migrations it has applied (the `alembic_version` table). `make migrate` applies whatever is missing, in order.

**Our workflow:**
1. Edit `models.py`.
2. `make migration m="what changed"`. Alembic **compares** the models with the real database and **writes the script for you**.
3. **Read the script!** Alembic isn't perfect. In our first migration it missed that Postgres must switch on the `vector` add-on (`CREATE EXTENSION vector`) before a table can use it. We added that line by hand.
4. `make migrate` applies it.
5. Commit the migration file with the code change.

We also tested **downgrade**: it removed all tables, and upgrade brought them back. A migration you can't undo is risky in production.

The test `test_database_matches_the_models` runs `alembic check`. It **fails if someone changes `models.py` but forgets the migration**, a very common real-world mistake.

---

## Concept 5: Vector search, the heart of semantic search

The most important test is `test_vector_search_finds_the_closest_meaning`:

```python
cats  → embedding pointing  →        (1.0, 0.0)
dogs  → embedding pointing  ↗ almost (0.9, 0.2)   similar direction = similar meaning
cars  → embedding pointing  ↑        (0.0, 1.0)   different direction = different meaning

question ≈ (1.0, 0.05)   →  database ranks:  cats, dogs, cars  ✅
```
The query that does it:
```python
select(Chunk.text).order_by(Chunk.embedding.cosine_distance(question_vector)).limit(3)
```
**Cosine distance** measures the angle between two vectors: small angle = similar meaning. pgvector computes it **inside the database**, so we never load all embeddings into Python. In Phase 6 this exact query, with real 1,536-number embeddings from OpenAI, becomes our search engine.

> **Note:** we deliberately did **not** add a vector *index* (HNSW). An index makes search faster but **approximate**: it can occasionally miss the true closest match. With only ~2,000–10,000 chunks, the exact search is already fast, and for an *evaluation* system exact results matter more than milliseconds. A large production system with millions of vectors would add the index.

---

## Concept 6: Tests that clean up after themselves

Every database test runs inside a transaction that is **rolled back** at the end (see the `db_session` fixture). The tests insert data, check it, and then all of it disappears, so your database never fills up with test junk.

The tests also surfaced a real-world rule: **save the parent before the child.** When a document and its chunks were saved in one batch, the database sometimes received the chunks first and correctly refused them ("document doesn't exist"). The fix was to save collection and document first, then the chunks.

---

## Try these

```bash
make up && make migrate
make db-shell
```
Then, inside the SQL prompt:
```sql
\dt                       -- list all tables
\d chunks                 -- see the chunks table: notice "embedding | vector(1536)"
SELECT * FROM alembic_version;   -- which migration the database is on
\q
```
And:
1. Run `make down`, then `make up`. Are the tables still there? (Yes, because of the volume.)
2. Run `docker compose ps`. What does "healthy" mean?

---

## ✅ Phase 4 checklist
- [ ] I can explain what Docker does and why we use it for Postgres and Redis.
- [ ] I know the 5 tables and what each one holds.
- [ ] I can explain what a migration is and the 5-step workflow.
- [ ] I understand that cosine distance = "how different in meaning".
- [ ] `make up`, `make migrate`, `make check` and `make test-integration` all work.

**Next: Phase 5.** We cut the 2,067 paragraphs into chunks, send them to OpenAI to get embeddings (this costs about $0.01), and store them in the `chunks` table.
