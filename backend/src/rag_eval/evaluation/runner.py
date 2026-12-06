"""
The evaluation runner: ONE config in, ONE complete, saved evaluation run out. (Phase 9)

    make eval CONFIG=configs/baseline.yaml     # run an experiment
    make runs                                  # list all runs and their scores
    make compare A=3f2a B=8c1d                 # compare two runs (id prefixes are enough)
    make resume RUN=3f2a                       # continue a run that was interrupted

WHAT A RUN DOES
---------------
    1. CREATE  a row in `eval_runs`: status "queued", the full config saved with it.
    2. ANSWER  every question with the RAG pipeline. Save each answer in
               `eval_results` straight away (one row per question).
    3. JUDGE   every answer with Ragas (faithfulness, answer relevancy),
               several answers at a time.
    4. SCORE   the search: Recall@K, MRR, nDCG over all questions (ir-measures).
    5. FINISH  store the averages + total cost on the run: status "completed".

So ALL FIVE metrics (Recall@K, MRR, nDCG, faithfulness, answer relevancy) end up
in ONE place, next to the exact config that produced them.

THREE PRODUCTION HABITS IN THIS FILE
------------------------------------
1. One bad question must not kill the run.
   If a question fails (e.g. OpenAI is down for a minute), we save the error on
   THAT question's row and carry on. The report shows how many failed.

2. Save progress as you go, so a crash costs little.
   Every answer is committed to the database immediately. If the program stops
   halfway (crash, Ctrl+C, laptop closed), `make resume` continues where it left
   off: questions that already have an answer are skipped, not paid for again.

3. Know what it cost.
   Every run records its OpenAI cost (answering + judging).

The status moves:  queued -> running -> completed   (or -> failed, with the error)
In Phase 10 the API will create runs ("queued") and a background worker will
call execute_run(). That's why creating and executing are separate functions.
"""

import argparse
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_eval.config import Settings, get_settings
from rag_eval.data.dataset_files import load_dataset
from rag_eval.data.schemas import EvalDataset, Query
from rag_eval.db import models
from rag_eval.db.models import EvalResult, EvalRun
from rag_eval.db.session import session_scope
from rag_eval.evaluation.generation_eval import summarize
from rag_eval.evaluation.generation_metrics import (
    GenerationJudge,
    JudgeInput,
    contains_gold_answer,
)
from rag_eval.evaluation.retrieval_metrics import compute_retrieval_metrics
from rag_eval.evaluation.run_config import RunConfig, load_run_config
from rag_eval.logging_config import configure_logging
from rag_eval.rag.embedder import Embedder
from rag_eval.rag.generator import Generator
from rag_eval.rag.ingest import collection_name
from rag_eval.rag.pipeline import RagPipeline
from rag_eval.rag.retriever import VectorRetriever
from rag_eval.tracing import configure_tracing, flush_traces

DATASETS_DIR = Path("../data/datasets")  # run from backend/
K_VALUES = [1, 3, 5, 10]


def now() -> datetime:
    return datetime.now(UTC)


# ===========================================================================
# Step 1: create a run
# ===========================================================================


def create_run(session: Session, config: RunConfig) -> EvalRun:
    """Add a new run with status "queued". Nothing is computed yet."""
    run = EvalRun(
        id=str(uuid.uuid4()),  # a random, unique id like "3f2a9c1e-..."
        name=config.name,
        status="queued",
        dataset_name=config.dataset,
        config=config.model_dump(),  # the WHOLE config, saved with the run
        cost_usd=0.0,
    )
    session.add(run)
    session.commit()
    return run


def select_questions(dataset: EvalDataset, config: RunConfig) -> list[Query]:
    """The questions this run uses: all of them, or the first `sample`."""
    if config.sample is None:
        return list(dataset.queries)
    return list(dataset.queries[: config.sample])


def results_of(session: Session, run_id: str) -> list[EvalResult]:
    """All per-question rows of one run."""
    query = select(EvalResult).where(EvalResult.run_id == run_id).order_by(EvalResult.id)
    return list(session.scalars(query))


# ===========================================================================
# Step 2: answer every question
# ===========================================================================


def answer_questions(
    session: Session, run: EvalRun, questions: list[Query], pipeline: RagPipeline
) -> None:
    """Run the RAG pipeline on every question that doesn't have an answer yet."""
    existing: dict[str, EvalResult] = {}
    for saved in results_of(session, run.id):
        existing[saved.query_id] = saved

    for number, question in enumerate(questions, start=1):
        print(f"  answered {number - 1}/{len(questions)}", end="\r", flush=True)
        result = existing.get(question.query_id)
        if result is not None and result.error is None:
            continue  # answered in an earlier attempt (resume): skip, don't pay twice

        try:
            answer = pipeline.answer(question.text)
            error = None
        except Exception as problem:
            session.rollback()  # in case the problem came from the database
            answer = None
            error = repr(problem)

        if result is None:
            result = EvalResult(run_id=run.id, query_id=question.query_id)
            session.add(result)

        if answer is None:
            # Habit 1: save the error on THIS question and keep going.
            result.retrieved_doc_ids = []
            result.answer = None
            result.contexts = None
            result.metrics = {}
            result.error = error
        else:
            result.retrieved_doc_ids = answer.retrieved_doc_ids
            result.answer = answer.answer
            result.contexts = []
            for chunk in answer.contexts:
                result.contexts.append(
                    {"doc_id": chunk.doc_id, "chunk_index": chunk.chunk_index, "text": chunk.text}
                )
            result.metrics = {}
            result.latency_ms = answer.total_ms
            result.cost_usd = answer.cost_usd
            result.trace_id = answer.trace_id
            result.error = None
            run.cost_usd = (run.cost_usd or 0.0) + answer.cost_usd

        session.commit()  # Habit 2: save every answer immediately
    print(f"  answered {len(questions)}/{len(questions)}")


# ===========================================================================
# Step 3: judge the answers
# ===========================================================================


def judge_answers(
    session: Session,
    run: EvalRun,
    dataset: EvalDataset,
    judge: GenerationJudge,
    concurrency: int,
) -> None:
    """Score every answered question that hasn't been judged yet."""
    question_text = {query.query_id: query.text for query in dataset.queries}
    gold = {reference.query_id: reference.answers for reference in dataset.references}

    to_judge = []
    for result in results_of(session, run.id):
        if result.error is None and not result.metrics.get("judged"):
            to_judge.append(result)
    if not to_judge:
        return

    inputs = []
    for result in to_judge:
        contexts = [context["text"] for context in result.contexts or []]
        inputs.append(JudgeInput(question_text[result.query_id], result.answer or "", contexts))

    cost_before = judge.cost_usd()
    scores = judge.score_many(inputs, max_concurrency=concurrency)
    run.cost_usd = (run.cost_usd or 0.0) + (judge.cost_usd() - cost_before)

    for result, score in zip(to_judge, scores, strict=True):
        # NOTE: we build a NEW dictionary and assign it. Changing the old one in
        # place (result.metrics["x"] = 1) would NOT be noticed by SQLAlchemy,
        # and the change would silently never reach the database.
        metrics = dict(result.metrics)
        metrics["faithfulness"] = score.faithfulness
        metrics["answer_relevancy"] = score.answer_relevancy
        metrics["refused"] = score.refused
        metrics["contains_gold_answer"] = contains_gold_answer(
            result.answer or "", gold[result.query_id]
        )
        if score.error is None:
            metrics["judged"] = True
        else:
            metrics["judge_error"] = score.error  # stays un-judged: a resume retries it
        result.metrics = metrics
    session.commit()


# ===========================================================================
# Steps 4 and 5: retrieval metrics, averages, finish
# ===========================================================================


def finish_run(
    session: Session, run: EvalRun, dataset: EvalDataset, questions: list[Query]
) -> None:
    """Compute the retrieval metrics and all averages, and mark the run completed."""
    results = results_of(session, run.id)

    # ---- Retrieval: Recall@K, MRR, nDCG ------------------------------------
    # The answer key for THIS run's questions only. A question that failed is
    # left out of `ranked`, so it scores 0 (not skipped: skipping would flatter us).
    all_qrels = dataset.qrels_as_dict()
    qrels = {question.query_id: all_qrels[question.query_id] for question in questions}
    ranked = {}
    for result in results:
        if result.error is None:
            ranked[result.query_id] = result.retrieved_doc_ids
    retrieval = compute_retrieval_metrics(qrels, ranked, K_VALUES)

    for result in results:
        result.metrics = {**result.metrics, **retrieval.per_query[result.query_id]}

    # ---- Generation: faithfulness, relevancy, refusals ---------------------
    judged = [result.metrics for result in results if result.metrics.get("judged")]
    generation = summarize(judged) if judged else {}

    aggregate: dict[str, Any] = dict(retrieval.aggregate)
    aggregate["faithfulness"] = generation.get("faithfulness")
    aggregate["answer_relevancy"] = generation.get("answer_relevancy")
    aggregate["refusal_rate"] = generation.get("refusal_rate")
    aggregate["contains_gold_answer"] = generation.get("contains_gold_answer")
    aggregate["questions"] = len(questions)
    aggregate["failed_questions"] = sum(1 for result in results if result.error is not None)
    aggregate["unjudged_answers"] = len(results) - aggregate["failed_questions"] - len(judged)
    latencies = [result.latency_ms for result in results if result.latency_ms is not None]
    aggregate["avg_latency_ms"] = sum(latencies) / len(latencies) if latencies else None

    run.aggregate_metrics = aggregate
    run.status = "completed"
    run.finished_at = now()
    session.commit()


# ===========================================================================
# The whole run
# ===========================================================================


def execute_run(
    session: Session,
    run_id: str,
    dataset: EvalDataset,
    pipeline: RagPipeline,
    judge: GenerationJudge,
) -> EvalRun:
    """
    Do the work of one run (steps 2-5). Safe to call again on an interrupted run:
    finished questions are skipped. Calling it on a completed run does nothing.
    """
    run = session.get(EvalRun, run_id)
    if run is None:
        raise ValueError(f"No run with id {run_id!r}")
    if run.status == "completed":
        return run

    config = RunConfig(**run.config)
    run.status = "running"
    run.started_at = run.started_at or now()
    run.error = None
    session.commit()

    try:
        questions = select_questions(dataset, config)
        print(f"Run {run.id[:8]} '{run.name}': {len(questions)} questions")
        answer_questions(session, run, questions, pipeline)
        print(f"Judging with {config.judge_model} ({config.judge_concurrency} at a time)...")
        judge_answers(session, run, dataset, judge, config.judge_concurrency)
        finish_run(session, run, dataset, questions)
    except Exception as problem:
        # Something went wrong for the WHOLE run (not just one question).
        # Record it, so the dashboard can show "failed" with the reason.
        session.rollback()
        run.status = "failed"
        run.error = repr(problem)
        run.finished_at = now()
        session.commit()
        raise
    return run


# ===========================================================================
# Building the real pieces (the tests build fake ones instead)
# ===========================================================================


def build_pipeline(session: Session, config: RunConfig, settings: Settings) -> RagPipeline:
    api_key = settings.openai_api_key.get_secret_value()
    embedder = Embedder(api_key, config.embedding_model, dimensions=models.EMBEDDING_DIMENSIONS)
    generator = Generator(api_key, config.llm_model, prompt_version=config.prompt_version)
    collection = collection_name(
        config.dataset, config.chunk_size, config.chunk_overlap, config.embedding_model
    )
    retriever = VectorRetriever(session, collection, embedder)
    return RagPipeline(
        retriever,
        generator,
        context_chunks=config.context_chunks,
        top_k_documents=config.top_k_documents,
    )


def build_judge(config: RunConfig, settings: Settings) -> GenerationJudge:
    api_key = settings.openai_api_key.get_secret_value()
    return GenerationJudge(api_key, config.judge_model, config.embedding_model)


def run_and_report(session: Session, run_id: str, settings: Settings) -> None:
    """Load everything a run needs, execute it, and print its report."""
    run = session.get(EvalRun, run_id)
    if run is None:
        # A normal error, not SystemExit: the worker (Phase 10) must survive this.
        raise ValueError(f"No run with id {run_id!r}")
    config = RunConfig(**run.config)
    dataset = load_dataset(DATASETS_DIR / config.dataset)
    pipeline = build_pipeline(session, config, settings)
    judge = build_judge(config, settings)
    execute_run(session, run_id, dataset, pipeline, judge)
    print_run(run)


# ===========================================================================
# Reports
# ===========================================================================

# The headline numbers, in the order we show them.
HEADLINE = [
    "recall@5",
    "mrr",
    "ndcg@10",
    "faithfulness",
    "answer_relevancy",
    "refusal_rate",
    "contains_gold_answer",
]


def show(value: Any) -> str:
    """Format one number for a table: 0.8542 -> "0.854";  None -> "-"."""
    if value is None:
        return "-"
    return f"{value:.3f}"


def find_run(session: Session, id_prefix: str) -> EvalRun:
    """Find a run by the start of its id ("3f2a" is enough, like short git hashes)."""
    matches = list(session.scalars(select(EvalRun).where(EvalRun.id.startswith(id_prefix))))
    if len(matches) != 1:
        raise SystemExit(f"{len(matches)} runs match {id_prefix!r}: give more characters")
    return matches[0]


def print_run(run: EvalRun) -> None:
    metrics = run.aggregate_metrics or {}
    print(f"\n=== Run {run.id[:8]} '{run.name}': {run.status} ===")
    for name in HEADLINE:
        print(f"  {name:<22} {show(metrics.get(name))}")
    print(f"  {'failed questions':<22} {metrics.get('failed_questions', '-')}")
    print(f"  {'unjudged answers':<22} {metrics.get('unjudged_answers', '-')}")
    print(f"  {'cost':<22} ${run.cost_usd or 0:.4f}")
    if run.error:
        print(f"  error: {run.error}")


def print_run_list(session: Session) -> None:
    runs = list(session.scalars(select(EvalRun).order_by(EvalRun.created_at)))
    if not runs:
        print("No runs yet. Start one with: make eval CONFIG=configs/baseline.yaml")
        return
    header = f"{'id':<9}{'name':<16}{'status':<11}{'n':>4} "
    for name in HEADLINE:
        header += f"{name[:10]:>11}"
    print(header + f"{'cost':>9}")
    for run in runs:
        metrics = run.aggregate_metrics or {}
        line = f"{run.id[:8]:<9}{(run.name or '')[:15]:<16}{run.status:<11}"
        line += f"{metrics.get('questions', 0):>4} "
        for name in HEADLINE:
            line += f"{show(metrics.get(name)):>11}"
        print(line + f"{'$' + format(run.cost_usd or 0, '.3f'):>9}")


# The per-question metrics used for "better on N / worse on M questions".
PER_QUESTION = ["mrr", "faithfulness", "contains_gold_answer"]


def compare_runs(session: Session, run_a: EvalRun, run_b: EvalRun) -> dict[str, Any]:
    """
    Compare two runs, as DATA (the command line prints it, the API returns it as JSON).

    Returns:
        metrics:       [{"name": "mrr", "a": 0.854, "b": 0.818, "delta": -0.036}, ...]
        per_question:  {"mrr": {"better": 16, "worse": 32}, ...}   (B compared with A)
        changed:       the questions where any PER_QUESTION metric changed
        questions_in_both: how many questions both runs answered
    """
    metrics_a = run_a.aggregate_metrics or {}
    metrics_b = run_b.aggregate_metrics or {}
    metrics = []
    for name in HEADLINE:
        a, b = metrics_a.get(name), metrics_b.get(name)
        delta = b - a if a is not None and b is not None else None
        metrics.append({"name": name, "a": a, "b": b, "delta": delta})

    # Per question: the "is it real or luck?" check from Phase 6.
    results_a = {result.query_id: result.metrics for result in results_of(session, run_a.id)}
    results_b = {result.query_id: result.metrics for result in results_of(session, run_b.id)}
    shared = [query_id for query_id in results_a if query_id in results_b]

    per_question = {}
    for name in PER_QUESTION:
        per_question[name] = {"better": 0, "worse": 0}

    changed = []
    for query_id in shared:
        differences = {}
        for name in PER_QUESTION:
            a = results_a[query_id].get(name)
            b = results_b[query_id].get(name)
            if a is None or b is None or a == b:
                continue  # not scored in one of the runs (e.g. a refusal), or no change
            if b > a:
                per_question[name]["better"] += 1
            else:
                per_question[name]["worse"] += 1
            differences[name] = {"a": a, "b": b}
        if differences:
            changed.append({"query_id": query_id, "differences": differences})

    return {
        "run_a": run_a.id,
        "run_b": run_b.id,
        "metrics": metrics,
        "per_question": per_question,
        "changed": changed,
        "questions_in_both": len(shared),
    }


def print_comparison(session: Session, run_a: EvalRun, run_b: EvalRun) -> None:
    """Averages side by side, then question by question: which got better or worse?"""
    comparison = compare_runs(session, run_a, run_b)
    print(f"\nA = {run_a.id[:8]} '{run_a.name}'      B = {run_b.id[:8]} '{run_b.name}'")
    print(f"{'metric':<22}{'A':>8}{'B':>8}{'B - A':>9}")
    for row in comparison["metrics"]:
        delta = f"{row['delta']:+.3f}" if row["delta"] is not None else "-"
        print(f"{row['name']:<22}{show(row['a']):>8}{show(row['b']):>8}{delta:>9}")

    print(f"\nPer question ({comparison['questions_in_both']} questions in both runs):")
    for name, counts in comparison["per_question"].items():
        print(f"  {name:<22} B better on {counts['better']:>3}, worse on {counts['worse']:>3}")


# ===========================================================================
# Command line
# ===========================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and compare evaluation runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    run_command = commands.add_parser("run", help="start a new run from a config file")
    run_command.add_argument("--config", type=Path, required=True)
    resume_command = commands.add_parser("resume", help="continue an interrupted run")
    resume_command.add_argument("run_id")
    commands.add_parser("list", help="list all runs")
    compare_command = commands.add_parser("compare", help="compare two runs")
    compare_command.add_argument("run_a")
    compare_command.add_argument("run_b")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")

    with session_scope() as session:
        if args.command == "list":
            print_run_list(session)
            return
        if args.command == "compare":
            print_comparison(session, find_run(session, args.run_a), find_run(session, args.run_b))
            return

        tracing_on = configure_tracing(settings)
        if args.command == "run":
            config = load_run_config(args.config)
            run_id = create_run(session, config).id
        else:
            run_id = find_run(session, args.run_id).id
        try:
            run_and_report(session, run_id, settings)
        finally:
            if tracing_on:
                flush_traces()


if __name__ == "__main__":
    main()
