"""
Retrieval metrics: Recall@K, MRR and nDCG@K.

WHAT THIS FILE DOES
-------------------
It checks how good our search results are, by comparing them with an answer key.

    answer key  (called "qrels"):  which documents are correct for each question
    our results (called "run"):    which documents our system returned, best first

Example:
    qrels = {"Q1": {"D2": 1}}            # for question Q1, document D2 is the correct one
    run   = {"Q1": ["D5", "D2", "D1"]}   # our system returned D5 first, then D2, then D1

    compute_retrieval_metrics(qrels, run)
    # -> recall@3 = 1.0  (D2 was found in the top 3)
    # -> mrr      = 0.5  (D2 was in 2nd place, so 1/2)

The actual math is done by the `ir_measures` library. This file is a "wrapper":
it prepares our simple data for the library, then turns the library's answer
back into a simple dictionary. See docs/learning/phase-02-retrieval-metrics.md.
"""

from dataclasses import dataclass

import ir_measures
from ir_measures import RR, R, nDCG

# By default we measure at these cut-offs: top 1, top 3, top 5 and top 10 results.
DEFAULT_K_VALUES = [1, 3, 5, 10]


@dataclass
class RetrievalMetrics:
    """
    The result of an evaluation. It holds two things:

    aggregate:  the average score over ALL questions.
                Example: {"recall@3": 0.75, "mrr": 0.75}

    per_query:  the score for EACH question separately (so we can find the bad ones).
                Example: {"Q1": {"recall@3": 1.0, "mrr": 0.5}, "Q2": {...}}
    """

    aggregate: dict[str, float]
    per_query: dict[str, dict[str, float]]


def metric_names(k_values: list[int] = DEFAULT_K_VALUES) -> list[str]:
    """
    Return the names of all metrics we compute, in a fixed order.

    Example: metric_names([1, 3]) -> ["recall@1", "recall@3", "mrr", "ndcg@1", "ndcg@3"]
    """
    ks = sorted(set(k_values))  # remove duplicates and sort: [5, 1, 5] -> [1, 5]

    names = []
    for k in ks:
        names.append(f"recall@{k}")
    names.append("mrr")
    for k in ks:
        names.append(f"ndcg@{k}")
    return names


def compute_retrieval_metrics(
    qrels: dict[str, dict[str, int]],
    run: dict[str, list[str]],
    k_values: list[int] = DEFAULT_K_VALUES,
) -> RetrievalMetrics:
    """
    Compare our search results (`run`) with the answer key (`qrels`).

    qrels:    {question_id: {document_id: relevance}}
              relevance 1 = relevant, 0 = not relevant (2 = very relevant, if used)
    run:      {question_id: [document_id, ...]}  -- best result FIRST
    k_values: which "top K" cut-offs to measure, e.g. [1, 3, 5, 10]

    Every question in the answer key gets a score. If our system returned nothing
    for a question, that question scores 0 (it is NOT skipped, because skipping it
    would make our system look better than it really is).
    """
    ks = sorted(set(k_values))

    # ---- Step 1: Refuse bad input --------------------------------------------
    # A crash with a clear message is much better than a wrong number that looks fine.
    _check_inputs(qrels, run, ks)

    # ---- Step 2: Choose the metrics ------------------------------------------
    # The library has its own metric objects: R@3 means Recall@3, RR means
    # Reciprocal Rank (its average is MRR), nDCG@3 means nDCG@3.
    # We keep a dictionary from OUR simple name to the LIBRARY's metric object.
    metrics_to_compute = {}
    for k in ks:
        metrics_to_compute[f"recall@{k}"] = R @ k
    metrics_to_compute["mrr"] = RR
    for k in ks:
        metrics_to_compute[f"ndcg@{k}"] = nDCG @ k

    # ---- Step 3: Convert the answer key into the library's format ------------
    # The library wants one row per (question, document, relevance).
    library_qrels = []
    for question_id, documents in qrels.items():
        for document_id, relevance in documents.items():
            library_qrels.append(ir_measures.Qrel(question_id, document_id, relevance))

    # ---- Step 4: Convert our results into the library's format ---------------
    # The library does not look at list order. It ranks documents by a SCORE
    # (higher score = better rank). So we give the 1st document the highest score,
    # the 2nd document a lower score, and so on.
    # Example: ["D5", "D2", "D1"] -> D5 gets 3, D2 gets 2, D1 gets 1.
    # (We never give two documents the same score, because the library would then
    #  break the tie alphabetically and silently change our ranking.)
    library_run = []
    for question_id, ranked_documents in run.items():
        number_of_documents = len(ranked_documents)
        for position, document_id in enumerate(ranked_documents):
            score = number_of_documents - position
            library_run.append(ir_measures.ScoredDoc(question_id, document_id, score))

    # ---- Step 5: Start every question at 0 for every metric ------------------
    # This makes sure questions with no results still appear, with a score of 0.
    per_query: dict[str, dict[str, float]] = {}
    for question_id in qrels:
        per_query[question_id] = {}
        for metric_name in metrics_to_compute:
            per_query[question_id][metric_name] = 0.0

    # ---- Step 6: Let the library calculate, and store each answer ------------
    # The library gives back results one at a time, like:
    #   (question "Q1", metric R@3, value 1.0)
    # We translate the library's metric object back into our simple name.
    library_metric_to_our_name = {}
    for our_name, library_metric in metrics_to_compute.items():
        library_metric_to_our_name[library_metric] = our_name

    library_metrics = list(metrics_to_compute.values())
    for result in ir_measures.iter_calc(library_metrics, library_qrels, library_run):
        our_name = library_metric_to_our_name[result.measure]
        per_query[result.query_id][our_name] = float(result.value)

    # ---- Step 7: Average each metric over all questions ----------------------
    aggregate = {}
    number_of_questions = len(per_query)
    for metric_name in metrics_to_compute:
        total = 0.0
        for question_scores in per_query.values():
            total += question_scores[metric_name]
        aggregate[metric_name] = total / number_of_questions

    return RetrievalMetrics(aggregate=aggregate, per_query=per_query)


def _check_inputs(
    qrels: dict[str, dict[str, int]],
    run: dict[str, list[str]],
    ks: list[int],
) -> None:
    """
    Stop with a clear error if the input would give a misleading result.
    (The underscore at the start of the name means "for use inside this file only".)
    """
    # K must be 1 or more: "top 0 results" makes no sense.
    if len(ks) == 0 or min(ks) < 1:
        raise ValueError(f"k_values must be positive integers, got {ks}")

    # We need an answer key to compare against.
    if len(qrels) == 0:
        raise ValueError("qrels is empty: there is nothing to evaluate against")

    # Every question needs at least one correct document.
    # (Recall = found / total correct, and dividing by 0 is impossible.)
    for question_id, documents in qrels.items():
        has_a_relevant_document = False
        for relevance in documents.values():
            if relevance > 0:
                has_a_relevant_document = True
        if not has_a_relevant_document:
            raise ValueError(f"queries with no relevant docs in qrels: {question_id!r}")

    for question_id, ranked_documents in run.items():
        # Every question in our results must exist in the answer key.
        # The library would silently IGNORE an unknown id (e.g. a typo "q1" vs "Q1"),
        # so we catch it here instead.
        if question_id not in qrels:
            raise ValueError(
                f"run has query ids that are not in qrels (id mismatch?): {question_id!r}"
            )

        # The same document must not appear twice in one result list.
        # (In RAG this happens when two chunks come from the same document.
        #  The retriever must merge them before we evaluate.)
        if len(ranked_documents) != len(set(ranked_documents)):
            raise ValueError(
                f"query {question_id!r} has duplicate doc ids in its ranking; "
                "de-duplicate (e.g. chunks -> docs) before evaluating"
            )
