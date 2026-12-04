"""
Alembic's setup file. Alembic runs this every time you run a migration command.

It tells Alembic two things:
  1. WHERE the database is   -> DATABASE_URL from our settings (.env)
  2. WHAT the tables should look like -> our models in rag_eval/db/models.py
     (Alembic compares this with the real database to write new migrations for us.)
"""

from alembic import context
from sqlalchemy import create_engine

from rag_eval.config import get_settings
from rag_eval.db.models import Base

# 1. Where the database is.
database_url = get_settings().database_url

# 2. What the tables should look like.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """'Offline' mode: print the SQL instead of running it (`alembic upgrade head --sql`)."""
    context.configure(url=database_url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Normal mode: connect to the database and apply the migrations."""
    engine = create_engine(database_url)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
