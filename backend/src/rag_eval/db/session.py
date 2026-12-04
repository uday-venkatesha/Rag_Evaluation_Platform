"""
Connecting to the database.

TWO WORDS TO KNOW
-----------------
Engine:   the connection to Postgres. It keeps a small "pool" of open connections
          and reuses them, because opening a new connection every time is slow.
          We create it ONCE for the whole program.

Session:  one "unit of work". You add / change / read objects in a session, then
          COMMIT (save everything) or ROLLBACK (undo everything). Either all the
          changes are saved, or none of them: the database is never left half-updated.

HOW TO USE IT
-------------
    from rag_eval.db.session import session_scope

    with session_scope() as session:
        session.add(Document(doc_id="d1", title="T", text="hello"))
    # <- here the changes are saved automatically. If an error happened inside
    #    the `with` block, they are undone instead.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from rag_eval.config import get_settings


@lru_cache  # create the engine only once, then reuse it
def get_engine() -> Engine:
    database_url = get_settings().database_url
    # pool_pre_ping=True: before using a pooled connection, check it's still alive.
    # (Avoids errors after the database restarted, or a connection timed out.)
    return create_engine(database_url, pool_pre_ping=True)


@contextmanager
def session_scope() -> Iterator[Session]:
    """Open a session, save on success, undo on error, and always close it."""
    make_session = sessionmaker(bind=get_engine())
    session = make_session()
    try:
        yield session  # <- the code inside the `with` block runs here
        session.commit()  # no error: save everything
    except Exception:
        session.rollback()  # an error happened: undo everything
        raise  # and still report the error
    finally:
        session.close()  # always give the connection back to the pool
