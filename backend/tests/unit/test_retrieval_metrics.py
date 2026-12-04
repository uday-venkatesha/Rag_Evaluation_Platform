"""The code must reproduce the hand calculations in docs/learning/phase-00-metrics.md.

If one of these tests fails, either the code is wrong or our understanding of the metric
is wrong. Both are worth knowing before any real data goes through it.
"""

import pytest

from rag_eval.evaluation.retrieval_metrics import compute_retrieval_metrics, metric_names

# ---------------------------------------------------------------------------
# The Phase 0 toy example
#   Qrels: Q1 -> {D2}          Q2 -> {D3, D4}
#   Run:   Q1 -> [D5, D2, D1]  Q2 -> [D3, D6, D1]
# ---------------------------------------------------------------------------
TOY_QRELS = {"Q1": {"D2": 1}, "Q2": {"D3": 1, "D4": 1}}
TOY_RUN = {"Q1": ["D5", "D2", "D1"], "Q2": ["D3", "D6", "D1"]}


def approx(value: float) -> object:
    return pytest.approx(value, abs=1e-4)


def test_phase0_aggregate_matches_hand_calculation() -> None:
    result = compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[1, 3])

    assert result.aggregate == {
        "recall@1": approx(0.25),
        "recall@3": approx(0.75),
        "mrr": approx(0.75),
        "ndcg@1": approx(0.5),  # Q1: 0 (rank 1 wrong), Q2: 1 (rank 1 right) -> mean 0.5
        "ndcg@3": approx(0.6220),
    }


def test_phase0_per_query_matches_hand_calculation() -> None:
    result = compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[1, 3])

    q1, q2 = result.per_query["Q1"], result.per_query["Q2"]
    assert (q1["recall@1"], q1["recall@3"], q1["mrr"], q1["ndcg@3"]) == (
        approx(0.0),
        approx(1.0),
        approx(0.5),
        approx(0.6309),
    )
    assert (q2["recall@1"], q2["recall@3"], q2["mrr"], q2["ndcg@3"]) == (
        approx(0.5),
        approx(0.5),
        approx(1.0),
        approx(0.6131),
    )


def test_phase0_exercise_1() -> None:
    # Q3 -> {D1, D4}, run [D2, D4, D1]: perfect recall, but the ranking is not ideal.
    qrels = {"Q3": {"D1": 1, "D4": 1}}
    result = compute_retrieval_metrics(qrels, {"Q3": ["D2", "D4", "D1"]}, [1, 3])

    assert result.per_query["Q3"] == {
        "recall@1": approx(0.0),
        "recall@3": approx(1.0),
        "mrr": approx(0.5),
        "ndcg@1": approx(0.0),
        "ndcg@3": approx(0.6934),
    }


# ---------------------------------------------------------------------------
# Behaviour that teaches something about the metrics
# ---------------------------------------------------------------------------
def test_perfect_ranking_scores_one_everywhere() -> None:
    result = compute_retrieval_metrics({"Q": {"A": 1, "B": 1}}, {"Q": ["A", "B", "C"]}, [2, 3])

    assert all(value == approx(1.0) for value in result.aggregate.values())


def test_order_matters_for_mrr_and_ndcg_but_not_recall() -> None:
    qrels = {"Q": {"A": 1}}
    top = compute_retrieval_metrics(qrels, {"Q": ["A", "X", "Y"]}, [3]).aggregate
    bottom = compute_retrieval_metrics(qrels, {"Q": ["X", "Y", "A"]}, [3]).aggregate

    assert top["recall@3"] == bottom["recall@3"] == approx(1.0)  # found either way
    assert top["mrr"] == approx(1.0) and bottom["mrr"] == approx(1 / 3)
    assert top["ndcg@3"] > bottom["ndcg@3"]


def test_graded_relevance_rewards_putting_the_best_doc_first() -> None:
    # A is "highly relevant" (2), B is "somewhat relevant" (1). Run puts B before A.
    # DCG = 1/log2(2) + 2/log2(3) = 2.2619;  IDCG = 2/log2(2) + 1/log2(3) = 2.6309
    result = compute_retrieval_metrics({"Q": {"A": 2, "B": 1}}, {"Q": ["B", "A"]}, [3])

    assert result.aggregate["ndcg@3"] == approx(0.8597)
    assert result.aggregate["recall@3"] == approx(1.0)  # recall ignores grades


def test_judged_non_relevant_docs_do_not_count() -> None:
    # Relevance 0 = "a human looked at it and said: not relevant".
    result = compute_retrieval_metrics({"Q": {"A": 1, "X": 0}}, {"Q": ["X", "A"]}, [1])

    assert result.aggregate["recall@1"] == approx(0.0)
    assert result.aggregate["mrr"] == approx(0.5)


def test_k_larger_than_the_result_list_is_fine() -> None:
    result = compute_retrieval_metrics({"Q": {"A": 1, "B": 1}}, {"Q": ["A"]}, [10])

    assert result.aggregate["recall@10"] == approx(0.5)


def test_missing_or_empty_results_count_as_zero_not_skipped() -> None:
    # If Q2 were skipped, MRR would look like 1.0. Counting it as 0 gives the honest 0.5.
    qrels = {"Q1": {"A": 1}, "Q2": {"B": 1}, "Q3": {"C": 1}}
    result = compute_retrieval_metrics(qrels, {"Q1": ["A"], "Q3": []}, [1])

    assert result.per_query["Q2"]["mrr"] == 0.0
    assert result.per_query["Q3"]["mrr"] == 0.0
    assert result.aggregate["mrr"] == approx(1 / 3)


def test_list_order_is_respected_exactly() -> None:
    # The library ranks by score and breaks ties by doc id. We must not depend on that:
    # "Z" is listed first, so "Z" is rank 1, even though "A" sorts first alphabetically.
    result = compute_retrieval_metrics({"Q": {"Z": 1}}, {"Q": ["Z", "A"]}, [1])

    assert result.aggregate["mrr"] == approx(1.0)


def test_metric_names_are_stable_and_ordered() -> None:
    assert metric_names([10, 5, 5]) == ["recall@5", "recall@10", "mrr", "ndcg@5", "ndcg@10"]
    result = compute_retrieval_metrics(TOY_QRELS, TOY_RUN, [10, 5])
    assert list(result.aggregate) == metric_names([10, 5])


# ---------------------------------------------------------------------------
# Guard rails: inputs that would silently produce wrong numbers must fail loudly
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("qrels", "run", "k_values", "error"),
    [
        (TOY_QRELS, {"q1": ["D2"]}, [1], "not in qrels"),  # id typo: q1 vs Q1
        (TOY_QRELS, {"Q1": ["D2", "D2"]}, [1], "duplicate doc ids"),
        ({"Q": {"A": 0}}, {"Q": ["A"]}, [1], "no relevant docs"),
        ({}, {}, [1], "qrels is empty"),
        (TOY_QRELS, TOY_RUN, [0], "positive"),
        (TOY_QRELS, TOY_RUN, [], "positive"),
    ],
)
def test_invalid_inputs_raise(
    qrels: dict[str, dict[str, int]], run: dict[str, list[str]], k_values: list[int], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        compute_retrieval_metrics(qrels, run, k_values)
