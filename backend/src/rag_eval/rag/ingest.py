"""
Ingestion: put the dataset's documents into the database, cut them into chunks,
and give every chunk an embedding.

    make ingest-dry-run    # predict how many chunks / tokens / dollars (free, no OpenAI)
    make ingest            # do it for real

THE STEPS
---------
    1. Save the documents          -> `documents` table
    2. Find or create a collection -> `collections` table (one per chunking setup)
    3. Cut documents into chunks   -> `chunks` table (embedding still empty)
    4. Embed the empty chunks      -> fill in `chunks.embedding`, 100 at a time

SAFE TO RUN AGAIN ("IDEMPOTENT")
--------------------------------
Every step only does what is MISSING:
  - documents already saved are skipped,
  - chunks already created are skipped,
  - chunks that already have an embedding are skipped.
So running it twice costs nothing the second time. And if it crashes halfway
(network down, laptop closed), just run it again: each batch of 100 embeddings is
saved (committed) as soon as it's done, so it continues where it stopped and you
never pay twice for the same embeddings.
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_eval.config import get_settings
from rag_eval.data.dataset_files import load_dataset
from rag_eval.data.schemas import Document, EvalDataset
from rag_eval.db import models
from rag_eval.db.session import session_scope
from rag_eval.logging_config import configure_logging, get_logger
from rag_eval.rag.chunking import chunk_text
from rag_eval.rag.embedder import (
    BATCH_SIZE,
    Embedder,
    estimate_cost_usd,
    estimate_tokens,
)

log = get_logger(__name__)

DEFAULT_DATASET_DIR = Path("../data/datasets/squad-dev-200q-seed42")  # run from backend/


@dataclass
class IngestReport:
    """A summary of what one ingestion did."""

    collection_name: str
    documents_added: int
    chunks_added: int
    chunks_embedded: int
    total_tokens: int
    cost_usd: float


def collection_name(dataset_name: str, chunk_size: int, chunk_overlap: int, model: str) -> str:
    """
    A name that describes the setup exactly, e.g.
    "squad-dev-200q-seed42__size500-overlap50__text-embedding-3-small".
    Same settings -> same name -> the same collection is reused.
    """
    return f"{dataset_name}__size{chunk_size}-overlap{chunk_overlap}__{model}"


# ---------------------------------------------------------------------------
# Step 1: documents
# ---------------------------------------------------------------------------


def save_documents(session: Session, documents: list[Document]) -> int:
    """Save documents that are not in the database yet. Returns how many were added."""
    already_saved = set(session.scalars(select(models.Document.doc_id)))

    added = 0
    for document in documents:
        if document.doc_id in already_saved:
            continue
        session.add(
            models.Document(doc_id=document.doc_id, title=document.title, text=document.text)
        )
        added += 1

    session.flush()  # send to the database now, so chunks can point to these documents
    return added


# ---------------------------------------------------------------------------
# Step 2: collection
# ---------------------------------------------------------------------------


def get_or_create_collection(
    session: Session, name: str, chunk_size: int, chunk_overlap: int, model: str
) -> models.Collection:
    """Find the collection with this name, or create it if it doesn't exist yet."""
    existing = session.scalars(
        select(models.Collection).where(models.Collection.name == name)
    ).first()
    if existing is not None:
        return existing

    collection = models.Collection(
        name=name, chunk_size=chunk_size, chunk_overlap=chunk_overlap, embedding_model=model
    )
    session.add(collection)
    session.flush()  # gives the collection its id
    return collection


# ---------------------------------------------------------------------------
# Step 3: chunks (without embeddings)
# ---------------------------------------------------------------------------


def create_missing_chunks(
    session: Session, collection: models.Collection, documents: list[Document]
) -> int:
    """Cut every document into chunks and save the ones not saved yet. Returns how many."""
    # Which (document, chunk number) pairs does this collection already have?
    rows = session.execute(
        select(models.Chunk.doc_id, models.Chunk.chunk_index).where(
            models.Chunk.collection_id == collection.id
        )
    )
    already_saved = set()
    for doc_id, chunk_index in rows:
        already_saved.add((doc_id, chunk_index))

    added = 0
    for document in documents:
        pieces = chunk_text(document.text, collection.chunk_size, collection.chunk_overlap)
        for chunk_index, piece in enumerate(pieces):
            if (document.doc_id, chunk_index) in already_saved:
                continue
            session.add(
                models.Chunk(
                    collection_id=collection.id,
                    doc_id=document.doc_id,
                    chunk_index=chunk_index,
                    text=piece,
                    embedding=None,  # filled in by step 4
                )
            )
            added += 1

    session.commit()  # save the chunks before we start spending money on embeddings
    return added


# ---------------------------------------------------------------------------
# Step 4: embeddings
# ---------------------------------------------------------------------------


def count_chunks_without_embedding(session: Session, collection: models.Collection) -> int:
    query = (
        select(func.count())
        .select_from(models.Chunk)
        .where(models.Chunk.collection_id == collection.id, models.Chunk.embedding.is_(None))
    )
    return session.scalar(query) or 0


def embed_missing_chunks(
    session: Session, collection: models.Collection, embedder: Embedder
) -> tuple[int, int]:
    """
    Give an embedding to every chunk that doesn't have one, BATCH_SIZE at a time.
    Returns (number of chunks embedded, number of tokens used).
    """
    to_do = count_chunks_without_embedding(session, collection)
    embedded = 0
    total_tokens = 0

    while True:
        # Take the next batch of chunks that still have no embedding.
        batch = list(
            session.scalars(
                select(models.Chunk)
                .where(
                    models.Chunk.collection_id == collection.id,
                    models.Chunk.embedding.is_(None),
                )
                .order_by(models.Chunk.id)
                .limit(BATCH_SIZE)
            )
        )
        if len(batch) == 0:
            break  # all done

        # Ask OpenAI for the embeddings of these texts (one request).
        texts = [chunk.text for chunk in batch]
        result = embedder.embed(texts)

        # Store each embedding on its chunk, then SAVE this batch right away.
        for chunk, vector in zip(batch, result.vectors, strict=True):
            chunk.embedding = vector
        session.commit()

        embedded += len(batch)
        total_tokens += result.total_tokens
        log.info("embedding_progress", done=embedded, total=to_do, tokens=total_tokens)

    return embedded, total_tokens


# ---------------------------------------------------------------------------
# All steps together
# ---------------------------------------------------------------------------


def ingest(
    session: Session,
    dataset: EvalDataset,
    chunk_size: int,
    chunk_overlap: int,
    embedder: Embedder,
) -> IngestReport:
    """Run steps 1-4. Safe to run again: it only does what is missing."""
    documents = list(dataset.documents)
    name = collection_name(dataset.name, chunk_size, chunk_overlap, embedder.model)

    documents_added = save_documents(session, documents)
    collection = get_or_create_collection(session, name, chunk_size, chunk_overlap, embedder.model)
    chunks_added = create_missing_chunks(session, collection, documents)
    chunks_embedded, total_tokens = embed_missing_chunks(session, collection, embedder)

    return IngestReport(
        collection_name=name,
        documents_added=documents_added,
        chunks_added=chunks_added,
        chunks_embedded=chunks_embedded,
        total_tokens=total_tokens,
        cost_usd=estimate_cost_usd(total_tokens, embedder.model),
    )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def dry_run(dataset: EvalDataset, chunk_size: int, chunk_overlap: int, model: str) -> None:
    """Predict the work and the cost WITHOUT touching the database or OpenAI."""
    all_chunks = []
    for document in dataset.documents:
        all_chunks.extend(chunk_text(document.text, chunk_size, chunk_overlap))

    tokens = estimate_tokens(all_chunks)
    print(f"Dry run for '{dataset.name}' (chunk size {chunk_size}, overlap {chunk_overlap})")
    print(f"  documents:          {len(dataset.documents)}")
    print(f"  chunks:             {len(all_chunks)}")
    print(f"  estimated tokens:   ~{tokens:,}")
    print(f"  estimated cost:     ~${estimate_cost_usd(tokens, model):.4f}  ({model})")
    print("Nothing was saved and OpenAI was not called.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed and store the documents.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true", help="only predict the cost")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")
    dataset = load_dataset(args.dataset_dir)

    if args.dry_run:
        dry_run(dataset, args.chunk_size, args.chunk_overlap, settings.embedding_model)
        return

    embedder = Embedder(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.embedding_model,
        dimensions=models.EMBEDDING_DIMENSIONS,
    )

    started = time.perf_counter()
    with session_scope() as session:
        report = ingest(session, dataset, args.chunk_size, args.chunk_overlap, embedder)
    seconds = time.perf_counter() - started

    print(f"Collection: {report.collection_name}")
    print(f"  documents added:  {report.documents_added}")
    print(f"  chunks added:     {report.chunks_added}")
    print(f"  chunks embedded:  {report.chunks_embedded}")
    print(f"  tokens used:      {report.total_tokens:,}")
    print(f"  cost:             ${report.cost_usd:.4f}")
    print(f"  time:             {seconds:.1f}s")
    if report.chunks_embedded == 0:
        print("Nothing to do: everything was already ingested.")


if __name__ == "__main__":
    main()
