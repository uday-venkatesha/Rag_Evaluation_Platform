"""
Generation evaluation: answer N dataset questions, then let the judge score the answers.

    make eval-generation          # 20 questions (about $0.02)
    make eval-generation N=5      # fewer questions while experimenting

WHAT IT DOES
------------
    1. ANSWER: run the RAG pipeline (Phase 7) on the first N dataset questions.
    2. JUDGE:  score every answer with Ragas: faithfulness + answer relevancy.
    3. CHECK:  does the answer contain SQuAD's gold answer? (free, no LLM)
    4. REPORT: one line per question + averages + cost; save everything as JSON
               in data/results/generation/.

WHY ONLY 20 QUESTIONS?
----------------------
The judge makes about 5 LLM calls per answer. That's cheap with gpt-4o-mini, but
it adds up and takes time. While developing, a small sample is enough to spot
problems. The full 200 can run later in the background (Phases 9-10).
"""

import argparse
from pathlib import Path
from typing import Any

from rag_eval.config import get_settings
from rag_eval.data.dataset_files import load_dataset
from rag_eval.db import models
from rag_eval.db.session import session_scope
from rag_eval.evaluation.generation_metrics import (
    GenerationJudge,
    JudgeInput,
    average,
    contains_gold_answer,
)
from rag_eval.evaluation.retrieval_eval import save_results
from rag_eval.logging_config import configure_logging
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.generator import Generator
from rag_eval.rag.ingest import DEFAULT_DATASET_DIR, collection_name
from rag_eval.rag.pipeline import PipelineAnswer, RagPipeline
from rag_eval.rag.retriever import VectorRetriever
from rag_eval.tracing import configure_tracing, flush_traces

# A separate folder, so these files don't mix with the retrieval results.
DEFAULT_RESULTS_DIR = Path("../data/results/generation")


def format_score(value: float | None) -> str:
    """0.8333 -> "0.83";  None -> "  - " (not scored)."""
    if value is None:
        return "  - "
    return f"{value:.2f}"


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    The averages for the whole run.

    Faithfulness and relevancy are averaged over the ANSWERED questions only.
    Refusals are reported as their own number (see generation_metrics.py for why).
    """
    answered = [row for row in rows if not row["refused"]]
    return {
        "questions": len(rows),
        "answered": len(answered),
        "refusal_rate": (len(rows) - len(answered)) / len(rows),
        "faithfulness": average([row["faithfulness"] for row in answered]),
        "answer_relevancy": average([row["answer_relevancy"] for row in answered]),
        "contains_gold_answer": average(
            [1.0 if row["contains_gold_answer"] else 0.0 for row in rows]
        ),
    }


def print_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    print("\n faith  relev  gold  question -> answer")
    for row in rows:
        gold_mark = " yes" if row["contains_gold_answer"] else "  no"
        status = "REFUSED " if row["refused"] else ""
        print(
            f"  {format_score(row['faithfulness'])}   {format_score(row['answer_relevancy'])}"
            f"  {gold_mark}  {row['question'][:55]}"
        )
        print(f"                     -> {status}{row['answer'][:90]}")

    print("\n=== Summary ===")
    print(f"questions:             {summary['questions']}")
    print(f"refusal rate:          {summary['refusal_rate']:.0%}")
    print(f"faithfulness:          {format_score(summary['faithfulness'])}   (answered only)")
    print(f"answer relevancy:      {format_score(summary['answer_relevancy'])}   (answered only)")
    print(f"contains gold answer:  {format_score(summary['contains_gold_answer'])}")

    # The most useful part: the answers that look suspicious, to read by hand.
    print("\nWorth a closer look (faithfulness below 1, or gold answer missing):")
    found = False
    for row in rows:
        low_faithfulness = row["faithfulness"] is not None and row["faithfulness"] < 1.0
        if low_faithfulness or not row["contains_gold_answer"]:
            found = True
            print(f"  - {row['question']}")
            print(f"      answer: {row['answer']}")
            print(f"      gold:   {row['gold_answers'][0]}")
    if not found:
        print("  (none)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score generated answers with Ragas.")
    parser.add_argument("--sample", type=int, default=20, help="how many questions")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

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
    gold = {reference.query_id: reference.answers for reference in dataset.references}
    queries = dataset.queries[: args.sample]

    # ---- Step 1: answer the questions --------------------------------------
    print(f"Answering {len(queries)} questions...")
    answers: list[PipelineAnswer] = []
    with session_scope() as session:
        pipeline = RagPipeline(VectorRetriever(session, collection, embedder), generator)
        for query in queries:
            answers.append(pipeline.answer(query.text))
    pipeline_cost = sum(answer.cost_usd for answer in answers)

    # ---- Step 2: let the judge score them ----------------------------------
    print(f"Judging with {settings.judge_model}...")
    judge = GenerationJudge(api_key, settings.judge_model, settings.embedding_model)
    judge_inputs = []
    for answer in answers:
        contexts = [chunk.text for chunk in answer.contexts]
        judge_inputs.append(JudgeInput(answer.question, answer.answer, contexts))
    scores = judge.score_many(judge_inputs)

    # ---- Step 3: one row per question --------------------------------------
    rows = []
    for query, answer, score in zip(queries, answers, scores, strict=True):
        rows.append(
            {
                "query_id": query.query_id,
                "question": query.text,
                "answer": answer.answer,
                "gold_answers": gold[query.query_id],
                "faithfulness": score.faithfulness,
                "answer_relevancy": score.answer_relevancy,
                "refused": score.refused,
                "contains_gold_answer": contains_gold_answer(answer.answer, gold[query.query_id]),
                "context_doc_ids": answer.context_doc_ids,
                "trace_id": answer.trace_id,
            }
        )

    # ---- Step 4: report and save -------------------------------------------
    summary = summarize(rows)
    print_report(rows, summary)
    judge_cost = judge.cost_usd()
    print(
        f"\ncost: answering ${pipeline_cost:.4f} + judging ${judge_cost:.4f} "
        f"({judge.usage.chat_calls} judge calls) = ${pipeline_cost + judge_cost:.4f}"
    )

    experiment = (
        f"generation__size{args.chunk_size}-overlap{args.chunk_overlap}"
        f"__{settings.llm_model}__prompt-{answers[0].prompt_version}__n{len(rows)}"
    )
    details = {
        "experiment": experiment,
        "dataset": dataset.name,
        "collection": collection,
        "llm_model": settings.llm_model,
        "judge_model": settings.judge_model,
        "prompt_version": answers[0].prompt_version,
        "summary": summary,
        "cost_usd": {"answering": pipeline_cost, "judging": judge_cost},
        "questions": rows,
    }
    path = save_results(args.results_dir, experiment, details)
    print(f"Saved: {path}")

    if tracing_on:
        flush_traces()
        print(f"Traces: project '{settings.langsmith_project}' in LangSmith")


if __name__ == "__main__":
    main()
