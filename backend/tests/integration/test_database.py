"""
Integration tests for the database (needs Postgres running).

    make up                  # start Postgres + Redis
    make migrate             # create the tables
    make test-integration    # run these tests

Every test runs inside a transaction that is UNDONE (rolled back) at the end,
so the tests never leave junk data in your database.
"""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from rag_eval.db.models import EMBEDDING_DIMENSIONS, Chunk, Collection, Document
from rag_eval.db.session import get_engine

BACKEND_DIR = Path(__file__).parents[2]  # .../backend


@pytest.fixture
def db_session(monkeypatch: pytest.MonkeyPatch) -> Iterator[Session]:
    # Our settings need an OpenAI key to load. A fake one is fine: we never call OpenAI here.
    # DATABASE_URL is not set, so the default (localhost:5434, our Docker Postgres) is used.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    # Give a clear message if the database is not running.
    try:
        with get_engine().connect() as connection:
            connection.execute(text("SELECT 1"))
    except Exception as error:
        pytest.fail(f"Cannot reach Postgres. Start it with `make up`. ({error})")

    session = Session(get_engine())
    yield session  # <- the test runs here
    session.rollback()  # undo everything the test did
    session.close()


def make_vector(x: float, y: float) -> list[float]:
    """
    Make a 1,536-number embedding where only the first two numbers are set.
    Real embeddings use all 1,536 numbers, but 2 are enough to test "closest meaning".
    """
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[0] = x
    vector[1] = y
    return vector


def add_collection_and_document(session: Session) -> Collection:
    """
    Add one test collection and one test document, and save them FIRST.
    Chunks point to both, so they must exist in the database before any chunk is added.
    """
    collection = Collection(
        name="test-collection", chunk_size=500, chunk_overlap=50, embedding_model="test"
    )
    session.add(collection)
    session.add(Document(doc_id="test-doc", title="Test", text="..."))
    session.flush()  # send to the database now (also gives `collection.id` its value)
    return collection


# ===========================================================================


@pytest.mark.integration
def test_database_matches_the_models(db_session: Session) -> None:
    # `alembic check` compares models.py with the real database.
    # It fails if someone changed models.py but forgot to create/apply a migration.
    alembic_config = Config(str(BACKEND_DIR / "alembic.ini"))
    command.check(alembic_config)


@pytest.mark.integration
def test_vector_search_finds_the_closest_meaning(db_session: Session) -> None:
    collection = add_collection_and_document(db_session)

    # Three chunks with "embeddings" pointing in different directions:
    #   cats and dogs point in almost the same direction (similar meaning)
    #   cars points in a completely different direction (different meaning)
    db_session.add_all(
        [
            Chunk(collection_id=collection.id, doc_id="test-doc", chunk_index=0,
                  text="cats", embedding=make_vector(1.0, 0.0)),
            Chunk(collection_id=collection.id, doc_id="test-doc", chunk_index=1,
                  text="dogs", embedding=make_vector(0.9, 0.2)),
            Chunk(collection_id=collection.id, doc_id="test-doc", chunk_index=2,
                  text="cars", embedding=make_vector(0.0, 1.0)),
        ]
    )  # fmt: skip
    db_session.flush()

    # A "question" whose embedding is very close to "cats".
    question_vector = make_vector(1.0, 0.05)

    # Ask the database: order chunks by cosine distance to the question (closest first).
    # This is the core of semantic search, done by pgvector inside Postgres.
    query = (
        select(Chunk.text)
        .where(Chunk.collection_id == collection.id)
        .order_by(Chunk.embedding.cosine_distance(question_vector))
        .limit(3)
    )
    ranked_texts = list(db_session.scalars(query))

    assert ranked_texts == ["cats", "dogs", "cars"]


@pytest.mark.integration
def test_database_refuses_chunk_of_unknown_document(db_session: Session) -> None:
    # The foreign key makes the DATABASE itself refuse broken data.
    collection = add_collection_and_document(db_session)
    db_session.add(
        Chunk(collection_id=collection.id, doc_id="no-such-doc", chunk_index=0, text="x")
    )

    with pytest.raises(IntegrityError):
        db_session.flush()


@pytest.mark.integration
def test_database_refuses_the_same_chunk_twice(db_session: Session) -> None:
    # The unique constraint: one (collection, document, chunk number) combination only once.
    collection = add_collection_and_document(db_session)
    db_session.add(Chunk(collection_id=collection.id, doc_id="test-doc", chunk_index=0, text="a"))
    db_session.flush()

    db_session.add(Chunk(collection_id=collection.id, doc_id="test-doc", chunk_index=0, text="b"))
    with pytest.raises(IntegrityError):
        db_session.flush()


@pytest.mark.integration
def test_wrong_embedding_size_is_refused(db_session: Session) -> None:
    # Embeddings must have exactly 1,536 numbers. 3 numbers is a mistake.
    collection = add_collection_and_document(db_session)
    db_session.add(
        Chunk(collection_id=collection.id, doc_id="test-doc", chunk_index=0, text="x",
              embedding=[0.1, 0.2, 0.3])
    )  # fmt: skip

    with pytest.raises(Exception, match="expected 1536 dimensions"):
        db_session.flush()
