"""Retrieval metrics (Recall@K, MRR, nDCG@K), computed with `ir-measures`.

This is a thin wrapper around the library. The rest of the app talks only to this module,
never to `ir_measures` directly. That gives us:

1. **Simple inputs.** A retriever naturally produces a *ranked list* of doc ids, so that's
   what we accept, instead of the library's (query, doc, score) tuples.
2. **Stable names.** We return "recall@5", "mrr" and "ndcg@10" no matter how the library
   spells them, so the database and dashboard never depend on library internals.
3. **Guard rails.** We found these library behaviours by probing it:
   - Unknown query ids in the run are *silently ignored*. A typo ("q1" vs "Q1") would
     quietly change your scores. We raise an error instead.
   - Ranking comes from *scores*, and tied scores are broken by doc id, not by your order.
     We generate strictly decreasing scores from list positions, so the order you give
     is exactly the order that's evaluated.
   - Duplicate doc ids in one ranked list (e.g. two chunks of the same doc) make the
     numbers meaningless. We reject them; the retriever must de-duplicate first.

Metric definitions (see docs/learning/phase-00-metrics.md for worked examples):
- recall@k: (relevant docs in top k) / (all relevant docs for the query)
- mrr:      1 / rank of the first relevant doc. Per query this is the "reciprocal
            rank"; averaged over queries it is the Mean Reciprocal Rank.
- ndcg@k:   DCG@k / ideal DCG@k, with gain = relevance and discount = 1/log2(rank+1).
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import ir_measures
from ir_measures import RR, R, nDCG

# query_id -> {doc_id: relevance}. Relevance > 0 means relevant (1 = relevant, 2 = highly...).
Qrels = Mapping[str, Mapping[str, int]]
# query_id -> doc ids in ranked order (best first), as returned by a retriever.
RankedRun = Mapping[str, Sequence[str]]

DEFAULT_K_VALUES: tuple[int, ...] = (1, 3, 5, 10)


@dataclass(frozen=True)
class RetrievalMetrics:
    """Result of an evaluation.

    aggregate: metric name -> mean over all queries in the qrels, e.g. {"mrr": 0.75}
    per_query: query id -> metric name -> value, e.g. {"Q1": {"mrr": 0.5}}
               (kept so the dashboard can show *which* questions failed)
    """

    aggregate: dict[str, float]
    per_query: dict[str, dict[str, float]]


def metric_names(k_values: Iterable[int] = DEFAULT_K_VALUES) -> list[str]:
    """The metric names produced for the given cutoffs, in a stable display order."""
    ks = sorted(set(k_values))
    return [f"recall@{k}" for k in ks] + ["mrr"] + [f"ndcg@{k}" for k in ks]


def compute_retrieval_metrics(
    qrels: Qrels,
    run: RankedRun,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
) -> RetrievalMetrics:
    """Score a ranked run against the qrels (the answer key).

    Every query in `qrels` is evaluated. A query missing from `run`, or with an empty
    list, scores 0 (the system found nothing), so missing results can't inflate the average.
    """
    ks = sorted(set(k_values))
    _validate(qrels, run, ks)

    # Our names -> library measure objects.
    measures = (
        {f"recall@{k}": R @ k for k in ks} | {"mrr": RR} | {f"ndcg@{k}": nDCG @ k for k in ks}
    )
    name_of = {measure: name for name, measure in measures.items()}

    library_qrels = [
        ir_measures.Qrel(query_id, doc_id, relevance)
        for query_id, judgments in qrels.items()
        for doc_id, relevance in judgments.items()
    ]
    library_run = [
        # Position 0 gets the highest score, so ranking is exactly the list order (no ties).
        ir_measures.ScoredDoc(query_id, doc_id, float(len(ranked) - position))
        for query_id, ranked in run.items()
        for position, doc_id in enumerate(ranked)
    ]

    # Start every query at 0.0 for every metric, then fill in what the library computes.
    per_query = {query_id: dict.fromkeys(measures, 0.0) for query_id in qrels}
    for result in ir_measures.iter_calc(list(measures.values()), library_qrels, library_run):
        per_query[result.query_id][name_of[result.measure]] = float(result.value)

    aggregate = {
        name: sum(scores[name] for scores in per_query.values()) / len(per_query)
        for name in measures
    }
    return RetrievalMetrics(aggregate=aggregate, per_query=per_query)


def _validate(qrels: Qrels, run: RankedRun, ks: Sequence[int]) -> None:
    """Fail loudly on inputs that would silently produce misleading numbers."""
    if not ks or min(ks) < 1:
        raise ValueError(f"k_values must be positive integers, got {list(ks)}")
    if not qrels:
        raise ValueError("qrels is empty: there is nothing to evaluate against")

    no_relevant = sorted(q for q, docs in qrels.items() if not any(r > 0 for r in docs.values()))
    if no_relevant:
        # Recall = found / total relevant, which is undefined when total relevant is 0.
        raise ValueError(f"queries with no relevant docs in qrels: {no_relevant[:5]}")

    unknown = sorted(set(run) - set(qrels))
    if unknown:
        raise ValueError(f"run has query ids that are not in qrels (id mismatch?): {unknown[:5]}")

    for query_id, ranked in run.items():
        if len(ranked) != len(set(ranked)):
            raise ValueError(
                f"query {query_id!r} has duplicate doc ids in its ranking; "
                "de-duplicate (e.g. chunks -> docs) before evaluating"
            )
