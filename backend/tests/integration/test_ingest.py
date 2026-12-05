"""
Integration tests for ingestion: real database, FAKE OpenAI.

We check the two promises of ingestion:
  1. it stores documents, chunks and embeddings correctly,
  2. running it again does nothing (and costs nothing) - "idempotent".
"""

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_eval.data.schemas import Document, EvalDataset, Qrel, Query, Reference
from rag_eval.db import models
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.ingest import ingest
from tests.fakes import FakeOpenAI

LONG_TEXT = " ".join(f"word{i}" for i in range(60))  # ~400 characters -> several chunks


def tiny_dataset() -> EvalDataset:
    return EvalDataset(
        name="test-ingest-dataset",
        documents=[
            Document(doc_id="test-ingest-doc-1", title="Short", text="A short paragraph."),
            Document(doc_id="test-ingest-doc-2", title="Long", text=LONG_TEXT),
        ],
        queries=[Query(query_id="q1", text="What?")],
        qrels=[Qrel(query_id="q1", doc_id="test-ingest-doc-1")],
        references=[Reference(query_id="q1", answers=["short"])],
    )


def count_chunks(session: Session, collection_name: str, embedded_only: bool = False) -> int:
    query = (
        select(func.count())
        .select_from(models.Chunk)
        .join(models.Collection)
        .where(models.Collection.name == collection_name)
    )
    if embedded_only:
        query = query.where(models.Chunk.embedding.is_not(None))
    return session.scalar(query) or 0


@pytest.mark.integration
def test_ingest_stores_documents_chunks_and_embeddings(db_session: Session) -> None:
    client = FakeOpenAI()
    embedder = Embedder(api_key="x", model="fake-model", client=client)

    report = ingest(db_session, tiny_dataset(), chunk_size=100, chunk_overlap=20, embedder=embedder)

    assert report.documents_added == 2
    assert report.chunks_added > 2  # the long document was split into several chunks
    assert report.chunks_embedded == report.chunks_added
    assert count_chunks(db_session, report.collection_name, embedded_only=True) == (
        report.chunks_added
    )
    # Every chunk's text was sent to OpenAI exactly once.
    texts_sent = [text for call in client.calls for text in call]
    assert len(texts_sent) == report.chunks_added


@pytest.mark.integration
def test_running_ingest_twice_does_nothing_the_second_time(db_session: Session) -> None:
    client = FakeOpenAI()
    embedder = Embedder(api_key="x", model="fake-model", client=client)
    first = ingest(db_session, tiny_dataset(), chunk_size=100, chunk_overlap=20, embedder=embedder)
    calls_after_first_run = len(client.calls)

    second = ingest(db_session, tiny_dataset(), chunk_size=100, chunk_overlap=20, embedder=embedder)

    assert second.documents_added == 0
    assert second.chunks_added == 0
    assert second.chunks_embedded == 0
    assert second.cost_usd == 0.0
    assert len(client.calls) == calls_after_first_run  # OpenAI was not called again
    assert count_chunks(db_session, first.collection_name) == first.chunks_added


@pytest.mark.integration
def test_ingest_continues_where_it_stopped(db_session: Session) -> None:
    # Pretend a previous run crashed after creating chunks but before embedding them.
    embedder = Embedder(api_key="x", model="fake-model", client=FakeOpenAI())
    report = ingest(db_session, tiny_dataset(), chunk_size=100, chunk_overlap=20, embedder=embedder)
    first_chunk = db_session.scalars(
        select(models.Chunk).join(models.Collection)
        .where(models.Collection.name == report.collection_name)
        .order_by(models.Chunk.id)
    ).first()  # fmt: skip
    assert first_chunk is not None
    first_chunk.embedding = None  # "lost" one embedding
    db_session.commit()

    client = FakeOpenAI()
    again = Embedder(api_key="x", model="fake-model", client=client)
    resumed = ingest(db_session, tiny_dataset(), chunk_size=100, chunk_overlap=20, embedder=again)

    assert resumed.chunks_embedded == 1  # only the missing one
    assert client.calls == [[first_chunk.text]]


@pytest.mark.integration
def test_different_chunk_sizes_get_different_collections(db_session: Session) -> None:
    embedder = Embedder(api_key="x", model="fake-model", client=FakeOpenAI())
    small = ingest(db_session, tiny_dataset(), chunk_size=100, chunk_overlap=20, embedder=embedder)
    large = ingest(db_session, tiny_dataset(), chunk_size=300, chunk_overlap=20, embedder=embedder)

    assert small.collection_name != large.collection_name
    assert large.documents_added == 0  # documents are shared between collections
    assert large.chunks_added < small.chunks_added  # bigger chunks -> fewer of them
