"""
Integration tests for vector search: real database, hand-made embeddings.
Like the Phase 4 test, only the first two of the 1,536 numbers are used.
"""

import pytest
from sqlalchemy.orm import Session

from rag_eval.db import models
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.retriever import CollectionNotReadyError, VectorRetriever
from tests.fakes import FakeOpenAI


def vector(x: float, y: float) -> list[float]:
    numbers = [0.0] * models.EMBEDDING_DIMENSIONS
    numbers[0] = x
    numbers[1] = y
    return numbers


def fake_embedder(model: str = "fake-model") -> Embedder:
    return Embedder(api_key="x", model=model, client=FakeOpenAI())


def add_collection(session: Session, chunks: list[tuple[str, int, list[float] | None]]) -> None:
    """Add a collection called "test-retriever" with the given (doc_id, chunk_index, vector)."""
    collection = models.Collection(
        name="test-retriever", chunk_size=100, chunk_overlap=0, embedding_model="fake-model"
    )
    session.add(collection)
    for doc_id in sorted({doc_id for doc_id, _, _ in chunks}):
        session.add(models.Document(doc_id=doc_id, title="", text="..."))
    session.flush()  # parents first, then the chunks that point to them
    for doc_id, chunk_index, embedding in chunks:
        session.add(
            models.Chunk(
                collection_id=collection.id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                text=f"{doc_id} piece {chunk_index}",
                embedding=embedding,
            )
        )
    session.flush()


@pytest.mark.integration
def test_chunks_of_the_same_document_are_merged(db_session: Session) -> None:
    add_collection(
        db_session,
        [
            ("test-doc-a", 0, vector(1.0, 0.0)),  # closest
            ("test-doc-a", 1, vector(0.9, 0.1)),  # 2nd closest - but the SAME document
            ("test-doc-b", 0, vector(0.7, 0.7)),
            ("test-doc-c", 0, vector(0.0, 1.0)),  # furthest
        ],
    )
    retriever = VectorRetriever(db_session, "test-retriever", fake_embedder())

    assert retriever.retrieve_by_vector(vector(1.0, 0.0), top_k=3) == [
        "test-doc-a",
        "test-doc-b",
        "test-doc-c",
    ]
    assert retriever.retrieve_by_vector(vector(1.0, 0.0), top_k=2) == ["test-doc-a", "test-doc-b"]


@pytest.mark.integration
def test_a_document_is_ranked_by_its_best_chunk(db_session: Session) -> None:
    add_collection(
        db_session,
        [
            ("test-doc-a", 0, vector(0.0, 1.0)),  # far...
            ("test-doc-a", 1, vector(1.0, 0.0)),  # ...but this chunk is a perfect match
            ("test-doc-b", 0, vector(0.8, 0.6)),
        ],
    )
    retriever = VectorRetriever(db_session, "test-retriever", fake_embedder())
    assert retriever.retrieve_by_vector(vector(1.0, 0.0), top_k=2) == ["test-doc-a", "test-doc-b"]


@pytest.mark.integration
def test_unknown_collection_gives_a_helpful_error(db_session: Session) -> None:
    with pytest.raises(CollectionNotReadyError, match="make ingest"):
        VectorRetriever(db_session, "no-such-collection", fake_embedder())


@pytest.mark.integration
def test_chunks_without_embeddings_are_refused(db_session: Session) -> None:
    add_collection(db_session, [("test-doc-a", 0, vector(1.0, 0.0)), ("test-doc-b", 0, None)])
    with pytest.raises(CollectionNotReadyError, match="1 chunks"):
        VectorRetriever(db_session, "test-retriever", fake_embedder())


@pytest.mark.integration
def test_question_must_use_the_same_embedding_model(db_session: Session) -> None:
    add_collection(db_session, [("test-doc-a", 0, vector(1.0, 0.0))])
    with pytest.raises(CollectionNotReadyError, match="embedded with"):
        VectorRetriever(db_session, "test-retriever", fake_embedder(model="another-model"))
