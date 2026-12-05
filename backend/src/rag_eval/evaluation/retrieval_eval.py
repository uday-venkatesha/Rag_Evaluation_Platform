"""
Retrieval evaluation: how good is our search? Our first REAL measurement.

    make eval-retrieval                       # vector search, chunk size 200 (the default)
    make eval-retrieval CHUNK_SIZE=300 CHUNK_OVERLAP=30
    make eval-retrieval RETRIEVER=bm25        # keyword-search baseline
    make results                              # compare every experiment so far

THE STEPS
---------
    1. Load the dataset (200 questions + answer key).
    2. Search: for every question, get the top 10 documents  -> the "run".
    3. Score the run against the answer key with Recall@K, MRR, nDCG (Phase 2 code).
    4. Print the scores, plus a few questions we MISSED (where real learning happens).
    5. Save everything to data/results/<time>__<experiment>.json.

EVALUATION-DRIVEN DEVELOPMENT
-----------------------------
Change ONE thing (chunk size, retriever...), re-run, compare the numbers.
Keep the change only if the numbers say it's better. Not "it feels better".
"""

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_eval.config import get_settings
from rag_eval.data.dataset_files import load_dataset
from rag_eval.data.schemas import EvalDataset
from rag_eval.db import models
from rag_eval.db.session import session_scope
from rag_eval.evaluation.retrieval_metrics import (
    RetrievalMetrics,
    compute_retrieval_metrics,
    metric_names,
)
from rag_eval.logging_config import configure_logging, get_logger
from rag_eval.rag.bm25 import BM25Retriever
from rag_eval.rag.embedder import Embedder, estimate_cost_usd
from rag_eval.rag.ingest import DEFAULT_DATASET_DIR, collection_name
from rag_eval.rag.retriever import VectorRetriever

log = get_logger(__name__)

K_VALUES = [1, 3, 5, 10]
TOP_K = max(K_VALUES)  # retrieve as many documents as the largest K we measure
DEFAULT_RESULTS_DIR = Path("../data/results")  # run from backend/


# ---------------------------------------------------------------------------
# Step 2: build a "run" = {question_id: [doc ids, best first]}
# ---------------------------------------------------------------------------


def bm25_run(dataset: EvalDataset) -> dict[str, list[str]]:
    """Keyword search for every question. Free: no OpenAI, no database."""
    retriever = BM25Retriever(list(dataset.documents))
    run = {}
    for query in dataset.queries:
        run[query.query_id] = retriever.retrieve(query.text, top_k=TOP_K)
    return run


def vector_run(
    dataset: EvalDataset, retriever: VectorRetriever, embedder: Embedder
) -> tuple[dict[str, list[str]], int]:
    """
    Semantic search for every question.
    Returns (run, tokens used to embed the questions).
    """
    # Embed ALL questions at once (batched: 200 questions = 2 requests), then search.
    questions = [query.text for query in dataset.queries]
    embedded = embedder.embed(questions)

    run = {}
    for query, vector in zip(dataset.queries, embedded.vectors, strict=True):
        run[query.query_id] = retriever.retrieve_by_vector(vector, top_k=TOP_K)
    return run, embedded.total_tokens


# ---------------------------------------------------------------------------
# Steps 4 and 5: report and save
# ---------------------------------------------------------------------------


def missed_questions(dataset: EvalDataset, run: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Questions whose correct document is NOT anywhere in the top results."""
    answer_key = dataset.qrels_as_dict()
    questions = {query.query_id: query.text for query in dataset.queries}

    missed = []
    for query_id, retrieved in run.items():
        correct = set(answer_key[query_id])
        if not correct.intersection(retrieved):
            missed.append(
                {
                    "query_id": query_id,
                    "question": questions[query_id],
                    "correct": sorted(correct),
                    "retrieved_top3": retrieved[:3],
                }
            )
    return missed


def print_report(
    experiment: str, metrics: RetrievalMetrics, missed: list[dict[str, Any]], show: int
) -> None:
    print(f"\nExperiment: {experiment}   ({len(metrics.per_query)} questions)")
    print("-" * 40)
    for name in metric_names(K_VALUES):
        print(f"  {name:<10} {metrics.aggregate[name]:.3f}")

    print(f"\nMissed completely (correct document not in top {TOP_K}): {len(missed)}")
    for item in missed[:show]:
        print(f"  - {item['question']}")
        print(f"      correct: {item['correct']}   got: {item['retrieved_top3']}")


def save_results(results_dir: Path, experiment: str, details: dict[str, Any]) -> Path:
    """Write one JSON file per experiment run, named by time + experiment."""
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = results_dir / f"{timestamp}__{experiment}.json"
    path.write_text(json.dumps(details, indent=2), encoding="utf-8")
    return path


def print_comparison(results_dir: Path) -> None:
    """A table with the LATEST result of every experiment, best MRR first."""
    latest: dict[str, dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*.json")):  # sorted by time, so later files win
        details = json.loads(path.read_text(encoding="utf-8"))
        latest[details["experiment"]] = details

    if not latest:
        print(f"No results in {results_dir} yet. Run `make eval-retrieval` first.")
        return

    columns = metric_names(K_VALUES)
    print(f"{'experiment':<28}" + "".join(f"{name:>10}" for name in columns) + "    cost")
    rows = sorted(latest.values(), key=lambda details: -details["aggregate"]["mrr"])
    for details in rows:
        scores = "".join(f"{details['aggregate'][name]:>10.3f}" for name in columns)
        print(f"{details['experiment']:<28}{scores}  ${details['cost_usd']:.4f}")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure retrieval quality.")
    parser.add_argument("--retriever", choices=["vector", "bm25"], default="vector")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--chunk-overlap", type=int, default=20)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--show-missed", type=int, default=5, help="how many misses to print")
    parser.add_argument("--compare", action="store_true", help="compare saved results")
    args = parser.parse_args()

    if args.compare:
        print_comparison(args.results_dir)
        return

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.app_env == "prod")

    # Step 1: the dataset.
    dataset = load_dataset(args.dataset_dir)

    # Step 2: search for every question.
    started = time.perf_counter()
    tokens = 0
    if args.retriever == "bm25":
        experiment = "bm25"
        collection = None
        run = bm25_run(dataset)
    else:
        experiment = f"vector__size{args.chunk_size}-overlap{args.chunk_overlap}"
        collection = collection_name(
            dataset.name, args.chunk_size, args.chunk_overlap, settings.embedding_model
        )
        embedder = Embedder(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.embedding_model,
            dimensions=models.EMBEDDING_DIMENSIONS,
        )
        with session_scope() as session:
            retriever = VectorRetriever(session, collection, embedder)
            run, tokens = vector_run(dataset, retriever, embedder)
    seconds = time.perf_counter() - started

    # Step 3: score it.
    metrics = compute_retrieval_metrics(dataset.qrels_as_dict(), run, K_VALUES)
    missed = missed_questions(dataset, run)

    # Steps 4 and 5: report and save.
    print_report(experiment, metrics, missed, args.show_missed)
    cost = estimate_cost_usd(tokens, settings.embedding_model) if tokens else 0.0
    path = save_results(
        args.results_dir,
        experiment,
        {
            "experiment": experiment,
            "created_at": datetime.now(UTC).isoformat(),
            "dataset": dataset.name,
            "retriever": args.retriever,
            "collection": collection,
            "k_values": K_VALUES,
            "aggregate": metrics.aggregate,
            "seconds": round(seconds, 2),
            "question_tokens": tokens,
            "cost_usd": cost,
            "missed": missed,
            "per_query": metrics.per_query,
            "run": run,
        },
    )
    print(f"\nTime: {seconds:.1f}s   Cost: ${cost:.5f}   Saved: {path}")


if __name__ == "__main__":
    main()
