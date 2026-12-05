"""
Shared fixtures for integration tests (tests that need running services).

THE `db_session` FIXTURE
------------------------
Gives a test a database session, and makes sure NOTHING the test does is kept.

The trick: we open one outer transaction, and the session works INSIDE it.
Even when the code under test calls `session.commit()` (ingestion commits after
every batch), that commit only finishes an inner "savepoint". At the end
we roll back the outer transaction, and everything disappears.

    outer transaction ─────────────────────────────────────── ROLLBACK (undo all)
        savepoint ── commit()   savepoint ── commit()   ...
"""

from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from rag_eval.db.session import get_engine


@pytest.fixture
def db_session(monkeypatch: pytest.MonkeyPatch) -> Iterator[Session]:
    # Our settings need an OpenAI key to load. A fake one is fine: we never call OpenAI here.
    # DATABASE_URL is not set, so the default (localhost:5434, our Docker Postgres) is used.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    try:
        connection = get_engine().connect()
        connection.execute(text("SELECT 1"))
        connection.rollback()  # end the small transaction that SELECT 1 started
    except Exception as error:
        pytest.fail(f"Cannot reach Postgres. Start it with `make up`. ({error})")

    outer_transaction = connection.begin()
    # join_transaction_mode="create_savepoint": session.commit() only commits a savepoint.
    session = Session(bind=connection, join_transaction_mode="create_savepoint")

    yield session  # <- the test runs here

    session.close()
    outer_transaction.rollback()  # undo everything the test did
    connection.close()
