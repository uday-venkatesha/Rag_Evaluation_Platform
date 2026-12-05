"""
Retrieval: given a question, find the most relevant DOCUMENTS.

HOW VECTOR (SEMANTIC) SEARCH WORKS
----------------------------------
    1. Turn the question into an embedding (1,536 numbers), with the SAME model
       that embedded the chunks. (Different models = different "languages" of numbers.)
    2. Ask Postgres for the chunks whose embeddings are closest (smallest cosine distance).
    3. Turn the chunk results into a ranked list of DOCUMENTS.

WHY STEP 3? CHUNKS vs DOCUMENTS
-------------------------------
We search CHUNKS (sharper embeddings), but the answer key (qrels) lists DOCUMENTS.
One document can have several chunks in the results:

    rank  chunk                 distance
    1     doc-000-036 chunk 0   0.544
    2     doc-000-037 chunk 1   0.556
    3     doc-000-036 chunk 1   0.581   <- same document again!

A document's score is its BEST chunk's score ("max-pooling"), so the documents are:

    1. doc-000-036 (0.544)    2. doc-000-037 (0.556)

If we didn't merge, the same document would take up two of the top-K places
and push other documents out, and the metrics would be wrong.
"""

from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from rag_eval.db import models
from rag_eval.rag.embedder import Embedder


@dataclass
class RetrievedChunk:
    """One piece of text found by the search (what the LLM gets to read)."""

    doc_id: str
    chunk_index: int
    text: str
    distance: float  # cosine distance to the question: smaller = closer in meaning


class CollectionNotReadyError(Exception):
    """The collection doesn't exist, or some of its chunks have no embedding yet."""


class VectorRetriever:
    """
    Semantic search over one collection. Two ways to use the same search:

        retriever = VectorRetriever(session, "squad-...__size200-overlap20__...", embedder)

        # For GRADING: ranked DOCUMENT ids (chunks merged, compared with the answer key)
        retriever.retrieve("Who wrote Hamlet?", top_k=10)
        -> ["doc-012-003", "doc-012-007", ...]

        # For ANSWERING: the best CHUNKS, with their text (given to the LLM)
        retriever.retrieve_chunks_by_vector(question_vector, top_k=5)
        -> [RetrievedChunk(doc_id="doc-012-003", chunk_index=1, text="...", distance=0.41), ...]
    """

    def __init__(self, session: Session, collection_name: str, embedder: Embedder) -> None:
        self.session = session
        self.embedder = embedder
        self.collection = self._load_collection(collection_name)

    def _load_collection(self, name: str) -> models.Collection:
        """Find the collection and check it's fully embedded, with a helpful error if not."""
        collection = self.session.scalars(
            select(models.Collection).where(models.Collection.name == name)
        ).first()
        if collection is None:
            raise CollectionNotReadyError(
                f"Collection '{name}' not found. Create it first with `make ingest` "
                "(using the same CHUNK_SIZE and CHUNK_OVERLAP)."
            )

        # The question must be embedded with the same model as the chunks.
        if collection.embedding_model != self.embedder.model:
            raise CollectionNotReadyError(
                f"Collection '{name}' was embedded with '{collection.embedding_model}', "
                f"but the question would be embedded with '{self.embedder.model}'."
            )

        missing = self.session.scalar(
            select(func.count())
            .select_from(models.Chunk)
            .where(models.Chunk.collection_id == collection.id, models.Chunk.embedding.is_(None))
        )
        if missing:
            raise CollectionNotReadyError(
                f"{missing} chunks in '{name}' have no embedding yet. Run `make ingest` again."
            )
        return collection

    def retrieve(self, question: str, top_k: int) -> list[str]:
        """Find the `top_k` best documents for one question."""
        question_vector = self.embedder.embed([question]).vectors[0]
        return self.retrieve_by_vector(question_vector, top_k)

    def retrieve_by_vector(self, question_vector: list[float], top_k: int) -> list[str]:
        """
        Find the `top_k` best documents for an ALREADY-EMBEDDED question.
        (Handy when evaluating: embed all 200 questions in one go, then search.)

        The SQL this builds is roughly:

            SELECT doc_id, MIN(embedding <=> :question) AS best_distance
            FROM chunks
            WHERE collection_id = :collection
            GROUP BY doc_id                      -- one row per DOCUMENT...
            ORDER BY best_distance, doc_id       -- ...ranked by its best chunk
            LIMIT :top_k

        (`<=>` is pgvector's cosine-distance operator.)
        """
        distance = models.Chunk.embedding.cosine_distance(question_vector)
        best_distance = func.min(distance).label("best_distance")

        query = (
            select(models.Chunk.doc_id, best_distance)
            .where(models.Chunk.collection_id == self.collection.id)
            .group_by(models.Chunk.doc_id)
            # Ties (equal distance) are broken by doc_id, so results never change randomly.
            .order_by(best_distance, models.Chunk.doc_id)
            .limit(top_k)
        )

        doc_ids = []
        for doc_id, _distance in self.session.execute(query):
            doc_ids.append(doc_id)
        return doc_ids

    def retrieve_chunks_by_vector(
        self, question_vector: list[float], top_k: int
    ) -> list[RetrievedChunk]:
        """
        The `top_k` closest CHUNKS (not merged), with their text, for the LLM to read.

        Here we do NOT merge by document: if two pieces of the same paragraph are both
        relevant, the LLM should read both.
        """
        distance = models.Chunk.embedding.cosine_distance(question_vector).label("distance")
        query = (
            select(models.Chunk.doc_id, models.Chunk.chunk_index, models.Chunk.text, distance)
            .where(models.Chunk.collection_id == self.collection.id)
            .order_by(distance, models.Chunk.id)  # ties broken by id: repeatable
            .limit(top_k)
        )

        chunks = []
        for doc_id, chunk_index, text, chunk_distance in self.session.execute(query):
            chunks.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    chunk_index=chunk_index,
                    text=text,
                    distance=float(chunk_distance),
                )
            )
        return chunks
