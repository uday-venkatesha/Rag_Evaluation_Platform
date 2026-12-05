"""
The RAG pipeline: question -> search -> LLM -> answer. Every step is traced.

    make ask Q="Who won Super Bowl 50?"     # ask your own question
    make ask-sample N=5                     # ask 5 dataset questions, compare with the gold answer

THE STEPS
---------
    question
       │
       ▼
    1. retrieve  ─ embed the question, then ONE search gives us two things:
       │             - the 5 best CHUNKS (text)      -> for the LLM to read
       │             - the 10 best DOCUMENTS (ids)   -> for grading (Recall, MRR, nDCG)
       ▼
    2. generate  ─ the LLM answers using only those 5 chunks
       │
       ▼
    answer + sources + timing + tokens + cost

Each step is marked `@traceable`, so in LangSmith you see one trace per question,
with "retrieve" and "generate" nested inside it.
"""

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from rag_eval.config import get_settings
from rag_eval.data.dataset_files import load_dataset
from rag_eval.db import models
from rag_eval.db.session import session_scope
from rag_eval.logging_config import configure_logging
from rag_eval.openai_utils import embedding_cost_usd
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.generator import GenerationResult, Generator
from rag_eval.rag.ingest import DEFAULT_DATASET_DIR, collection_name
from rag_eval.rag.retriever import RetrievedChunk, VectorRetriever
from rag_eval.tracing import configure_tracing, flush_traces

CONTEXT_CHUNKS = 5  # how many chunks the LLM reads
TOP_K_DOCUMENTS = 10  # how many documents we rank for grading


@dataclass
class RetrievalOutput:
    chunks: list[RetrievedChunk]  # for the LLM
    doc_ids: list[str]  # for grading
    embedding_tokens: int


@dataclass
class PipelineAnswer:
    """Everything about one answered question."""

    question: str
    answer: str
    contexts: list[RetrievedChunk]  # what the LLM read
    retrieved_doc_ids: list[str]  # ranked documents, for Recall/MRR/nDCG
    model: str
    prompt_version: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float  # question embedding + answer generation
    retrieval_ms: float
    generation_ms: float
    total_ms: float
    trace_id: str | None = None  # the LangSmith trace of this question (if tracing is on)
    context_doc_ids: list[str] = field(default_factory=list)


def chunks_for_langsmith(output: RetrievalOutput) -> dict[str, Any]:
    """
    Show retrieved chunks in LangSmith's "documents" format, so its screen
    displays them as a readable list (text + where it came from).
    """
    documents = []
    for chunk in output.chunks:
        documents.append(
            {
                "page_content": chunk.text,
                "type": "Document",
                "metadata": {
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "distance": round(chunk.distance, 4),
                },
            }
        )
    return {"documents": documents, "ranked_doc_ids": output.doc_ids}


class RagPipeline:
    def __init__(
        self,
        retriever: VectorRetriever,
        generator: Generator,
        context_chunks: int = CONTEXT_CHUNKS,
        top_k_documents: int = TOP_K_DOCUMENTS,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.context_chunks = context_chunks
        self.top_k_documents = top_k_documents

    @traceable(name="retrieve", run_type="retriever", process_outputs=chunks_for_langsmith)
    def retrieve(self, question: str) -> RetrievalOutput:
        """Step 1: embed the question once, then search for chunks and documents."""
        embedded = self.retriever.embedder.embed([question])
        vector = embedded.vectors[0]
        return RetrievalOutput(
            chunks=self.retriever.retrieve_chunks_by_vector(vector, self.context_chunks),
            doc_ids=self.retriever.retrieve_by_vector(vector, self.top_k_documents),
            embedding_tokens=embedded.total_tokens,
        )

    @traceable(name="generate", run_type="chain")
    def generate(self, question: str, contexts: list[str]) -> GenerationResult:
        """Step 2: the LLM answers from the retrieved text."""
        return self.generator.generate(question, contexts)

    @traceable(name="rag_pipeline", run_type="chain")
    def answer(self, question: str) -> PipelineAnswer:
        """Run both steps for one question, measuring time and cost."""
        started = time.perf_counter()
        retrieval = self.retrieve(question)
        retrieved_at = time.perf_counter()

        texts = [chunk.text for chunk in retrieval.chunks]
        generation = self.generate(question, texts)
        finished = time.perf_counter()

        # If tracing is on, remember this question's trace id (so we can link to it later).
        run_tree = get_current_run_tree()
        trace_id = str(run_tree.trace_id) if run_tree is not None else None

        context_doc_ids = []
        for chunk in retrieval.chunks:
            if chunk.doc_id not in context_doc_ids:
                context_doc_ids.append(chunk.doc_id)

        embedding_cost = embedding_cost_usd(
            retrieval.embedding_tokens, self.retriever.embedder.model
        )
        return PipelineAnswer(
            question=question,
            answer=generation.answer,
            contexts=retrieval.chunks,
            retrieved_doc_ids=retrieval.doc_ids,
            model=generation.model,
            prompt_version=generation.prompt_version,
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
            cost_usd=embedding_cost + generation.cost_usd,
            retrieval_ms=(retrieved_at - started) * 1000,
            generation_ms=(finished - retrieved_at) * 1000,
            total_ms=(finished - started) * 1000,
            trace_id=trace_id,
            context_doc_ids=context_doc_ids,
        )


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def print_answer(result: PipelineAnswer, gold_answers: list[str] | None = None) -> None:
    print(f"\nQ: {result.question}")
    print(f"A: {result.answer}")
    if gold_answers is not None:
        print(f"   gold answer: {gold_answers[0]}")
    print(f"   sources: {', '.join(result.context_doc_ids)}")
    print(
        f"   time: {result.total_ms:.0f} ms (search {result.retrieval_ms:.0f} + "
        f"LLM {result.generation_ms:.0f})   tokens: {result.prompt_tokens}+"
        f"{result.completion_tokens}   cost: ${result.cost_usd:.5f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the RAG pipeline questions.")
    parser.add_argument("--question", help="your own question")
    parser.add_argument("--sample", type=int, default=0, help="ask N questions from the dataset")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    args = parser.parse_args()
    if not args.question and args.sample <= 0:
        parser.error("give --question 'text' or --sample N")

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")
    tracing_on = configure_tracing(settings)

    dataset = load_dataset(args.dataset_dir)
    api_key = settings.openai_api_key.get_secret_value()
    embedder = Embedder(api_key, settings.embedding_model, dimensions=models.EMBEDDING_DIMENSIONS)
    generator = Generator(api_key, settings.llm_model)
    collection = collection_name(
        dataset.name, args.chunk_size, args.chunk_overlap, settings.embedding_model
    )

    # What to ask: one question, or the first N dataset questions (with their gold answers).
    to_ask: list[tuple[str, list[str] | None]] = []
    if args.question:
        to_ask.append((args.question, None))
    else:
        gold = {reference.query_id: reference.answers for reference in dataset.references}
        for query in dataset.queries[: args.sample]:
            to_ask.append((query.text, gold[query.query_id]))

    total_cost = 0.0
    with session_scope() as session:
        pipeline = RagPipeline(VectorRetriever(session, collection, embedder), generator)
        for question, gold_answers in to_ask:
            result = pipeline.answer(question)
            print_answer(result, gold_answers)
            total_cost += result.cost_usd

    print(f"\n{len(to_ask)} question(s), total cost ${total_cost:.5f}")
    if tracing_on:
        flush_traces()
        print(f"Traces: https://smith.langchain.com  (project '{settings.langsmith_project}')")
    else:
        print("Tracing is off. Set LANGSMITH_TRACING=true in .env to record traces.")


if __name__ == "__main__":
    main()
