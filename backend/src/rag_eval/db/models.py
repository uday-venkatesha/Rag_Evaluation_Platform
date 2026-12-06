"""
Database tables, written as Python classes ("models").

WHAT THIS FILE DOES
-------------------
Each class below is one TABLE in Postgres. Each attribute is one COLUMN.
The library SQLAlchemy (an "ORM" = Object-Relational Mapper) translates between
Python objects and database rows, so we can write:

    session.add(Document(doc_id="doc-000-001", title="...", text="..."))

instead of writing SQL by hand:

    INSERT INTO documents (doc_id, title, text) VALUES ('doc-000-001', '...', '...');

THE FIVE TABLES
---------------
    documents      the 2,067 SQuAD paragraphs (the text we search through)
    collections    one "search index setup": chunk size + overlap + embedding model
    chunks         pieces of documents + their embedding (list of 1,536 numbers)
    eval_runs      one evaluation run: its settings, status and average scores
    eval_results   the result for ONE question inside a run

How they connect:

    documents 1 ──< many chunks >── 1 collections
    eval_runs 1 ──< many eval_results

WHY "collections"?
------------------
In Phase 6 we will compare settings, e.g. chunks of 300 characters vs 800 characters.
Each setup gets its own collection, so different chunkings can live side by side
in the same table without mixing.

NOTE: changing this file does NOT change the database by itself.
After editing it, create a migration:  make migration m="describe the change"
(see alembic/ and docs/learning/phase-04-database.md)
"""

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# OpenAI's "text-embedding-3-small" turns any text into a list of 1,536 numbers.
# A pgvector column must know this size in advance.
EMBEDDING_DIMENSIONS = 1536


class Base(DeclarativeBase):
    """The parent class of all our tables. SQLAlchemy uses it to find every table."""


# How to read a column line:
#     title: Mapped[str] = mapped_column(String(300))
#     ^name  ^Python type             ^database type (and options)
#
# `Mapped[str | None]` means the column may be empty (NULL in database terms).


class Document(Base):
    """One searchable paragraph (from SQuAD)."""

    __tablename__ = "documents"

    doc_id: Mapped[str] = mapped_column(String(50), primary_key=True)  # e.g. "doc-005-048"
    title: Mapped[str] = mapped_column(String(300))  # e.g. "Teacher"
    text: Mapped[str] = mapped_column(Text)  # Text = no length limit


class Collection(Base):
    """One search-index setup: how documents were cut into chunks and embedded."""

    __tablename__ = "collections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)  # 1, 2, 3... set automatically
    name: Mapped[str] = mapped_column(String(200), unique=True)  # e.g. "size500-overlap50-..."
    chunk_size: Mapped[int] = mapped_column(Integer)  # max characters per chunk
    chunk_overlap: Mapped[int] = mapped_column(Integer)  # characters shared by neighbour chunks
    embedding_model: Mapped[str] = mapped_column(String(100))
    # server_default=func.now(): the DATABASE fills in the current time when a row is added.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Chunk(Base):
    """A piece of a document, together with its embedding."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # ForeignKey = "this value must exist in that other table". The database itself
    # refuses a chunk that points to a missing document or collection.
    # ondelete="CASCADE": deleting a collection automatically deletes its chunks.
    collection_id: Mapped[int] = mapped_column(
        ForeignKey("collections.id", ondelete="CASCADE"), index=True
    )
    doc_id: Mapped[str] = mapped_column(ForeignKey("documents.doc_id", ondelete="CASCADE"))

    chunk_index: Mapped[int] = mapped_column(Integer)  # 0 = first piece of the document, 1 = 2nd
    text: Mapped[str] = mapped_column(Text)

    # The embedding: 1,536 numbers that capture the MEANING of `text`.
    # It starts empty (None) and is filled in by the embedding step (Phase 5).
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIMENSIONS))

    # The same piece of the same document may only appear once per collection.
    __table_args__ = (UniqueConstraint("collection_id", "doc_id", "chunk_index"),)


class EvalRun(Base):
    """One evaluation run: which settings were used, how it went, and the average scores."""

    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # a random unique id (UUID)
    name: Mapped[str | None] = mapped_column(String(100))  # e.g. "baseline" (from the config)
    # One of: "queued", "running", "completed", "failed"
    status: Mapped[str] = mapped_column(String(20), default="queued")
    dataset_name: Mapped[str] = mapped_column(String(200))  # e.g. "squad-dev-200q-seed42"

    # JSONB = store a whole dictionary in one column, e.g. {"top_k": 5, "llm_model": "..."}.
    # Handy for settings and scores, whose exact keys may grow over time.
    config: Mapped[dict[str, Any]] = mapped_column(JSONB)
    aggregate_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # e.g. {"mrr": 0.76}
    error: Mapped[str | None] = mapped_column(Text)  # what went wrong, if the run failed
    cost_usd: Mapped[float | None] = mapped_column()  # what the whole run cost (OpenAI)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvalResult(Base):
    """The result for ONE question inside one evaluation run."""

    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("eval_runs.id", ondelete="CASCADE"), index=True)
    query_id: Mapped[str] = mapped_column(String(50))

    retrieved_doc_ids: Mapped[list[str]] = mapped_column(JSONB)  # search results, best first
    answer: Mapped[str | None] = mapped_column(Text)  # the AI's answer (from Phase 7)
    # The chunks the AI read: [{"doc_id": ..., "chunk_index": ..., "text": ...}, ...]
    contexts: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB)  # e.g. {"recall@5": 1.0, "mrr": 0.5}
    latency_ms: Mapped[float | None] = mapped_column()  # how long this question took
    cost_usd: Mapped[float | None] = mapped_column()  # answering + judging this question
    trace_id: Mapped[str | None] = mapped_column(String(64))  # its LangSmith trace, if traced
    error: Mapped[str | None] = mapped_column(Text)  # what went wrong for THIS question

    # Each question appears only once per run.
    __table_args__ = (UniqueConstraint("run_id", "query_id"),)
