"""
Integration test for the whole pipeline: real database, fake OpenAI (embeddings + chat).
Checks the plumbing: the retrieved text reaches the LLM, and everything is reported.
"""

import pytest
from sqlalchemy.orm import Session

from rag_eval.db import models
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.generator import Generator
from rag_eval.rag.pipeline import RagPipeline
from rag_eval.rag.retriever import VectorRetriever
from tests.fakes import FakeChatOpenAI, FakeOpenAI, fake_vector


def add_test_collection(session: Session) -> None:
    collection = models.Collection(
        name="test-pipeline", chunk_size=100, chunk_overlap=0, embedding_model="fake-model"
    )
    session.add(collection)
    for doc_id in ["test-pipe-a", "test-pipe-b"]:
        session.add(models.Document(doc_id=doc_id, title="", text="..."))
    session.flush()
    texts = [
        ("test-pipe-a", 0, "The Eiffel Tower is in Paris."),
        ("test-pipe-a", 1, "It was finished in 1889."),
        ("test-pipe-b", 0, "The Colosseum is in Rome."),
    ]
    for doc_id, chunk_index, text in texts:
        session.add(
            models.Chunk(
                collection_id=collection.id,
                doc_id=doc_id,
                chunk_index=chunk_index,
                text=text,
                embedding=fake_vector(text),
            )
        )
    session.flush()


@pytest.mark.integration
def test_pipeline_answers_from_retrieved_chunks(db_session: Session) -> None:
    add_test_collection(db_session)
    embedder = Embedder(api_key="x", model="fake-model", client=FakeOpenAI())
    chat = FakeChatOpenAI(answer="Paris.")
    generator = Generator(api_key="x", model="gpt-4o-mini", client=chat)
    pipeline = RagPipeline(
        VectorRetriever(db_session, "test-pipeline", embedder), generator, context_chunks=2
    )

    result = pipeline.answer("Where is the Eiffel Tower?")

    assert result.answer == "Paris."
    assert len(result.contexts) == 2  # context_chunks=2
    assert set(result.retrieved_doc_ids) == {"test-pipe-a", "test-pipe-b"}  # merged documents
    # The text the LLM received is exactly the retrieved chunks.
    sent_to_llm = chat.calls[0]["messages"][1]["content"]
    for chunk in result.contexts:
        assert chunk.text in sent_to_llm
    assert result.cost_usd > 0
    assert result.total_ms >= result.retrieval_ms
    assert result.trace_id is None  # tracing is off in tests
