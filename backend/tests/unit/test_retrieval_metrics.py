"""
Tests for retrieval_metrics.py

The expected numbers here are the ones we calculated BY HAND in
docs/learning/phase-00-metrics.md. If the code gives a different number,
either the code is wrong or our understanding is wrong.

How to run:   make test
"""

import pytest

from rag_eval.evaluation.retrieval_metrics import compute_retrieval_metrics, metric_names

# Computers store decimals slightly imprecisely (0.1 + 0.2 = 0.30000000000000004),
# so we compare numbers up to 4 decimal places, the same as our hand calculations.
TOLERANCE = 0.0001

# ---------------------------------------------------------------------------
# The toy example from Phase 0
#
#   Answer key:   Q1 -> D2 is correct        Q2 -> D3 and D4 are correct
#   Our results:  Q1 -> [D5, D2, D1]         Q2 -> [D3, D6, D1]
# ---------------------------------------------------------------------------
TOY_QRELS = {
    "Q1": {"D2": 1},
    "Q2": {"D3": 1, "D4": 1},
}
TOY_RUN = {
    "Q1": ["D5", "D2", "D1"],
    "Q2": ["D3", "D6", "D1"],
}


# ===========================================================================
# Part 1: The code must match our hand calculations
# ===========================================================================


def test_phase0_averages_match_hand_calculation() -> None:
    result = compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[1, 3])

    assert result.aggregate["recall@1"] == pytest.approx(0.25, abs=TOLERANCE)
    assert result.aggregate["recall@3"] == pytest.approx(0.75, abs=TOLERANCE)
    assert result.aggregate["mrr"] == pytest.approx(0.75, abs=TOLERANCE)
    assert result.aggregate["ndcg@3"] == pytest.approx(0.6220, abs=TOLERANCE)
    # nDCG@1: Q1 has a wrong doc at rank 1 (0), Q2 has a right one (1). Average = 0.5
    assert result.aggregate["ndcg@1"] == pytest.approx(0.5, abs=TOLERANCE)


def test_phase0_question_1_matches_hand_calculation() -> None:
    result = compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[1, 3])
    q1 = result.per_query["Q1"]

    assert q1["recall@1"] == pytest.approx(0.0, abs=TOLERANCE)  # rank 1 was D5 (wrong)
    assert q1["recall@3"] == pytest.approx(1.0, abs=TOLERANCE)  # D2 is in the top 3
    assert q1["mrr"] == pytest.approx(0.5, abs=TOLERANCE)  # first correct at rank 2 -> 1/2
    assert q1["ndcg@3"] == pytest.approx(0.6309, abs=TOLERANCE)


def test_phase0_question_2_matches_hand_calculation() -> None:
    result = compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[1, 3])
    q2 = result.per_query["Q2"]

    assert q2["recall@1"] == pytest.approx(0.5, abs=TOLERANCE)  # found 1 of 2 correct docs
    assert q2["recall@3"] == pytest.approx(0.5, abs=TOLERANCE)  # D4 was never found
    assert q2["mrr"] == pytest.approx(1.0, abs=TOLERANCE)  # first correct at rank 1
    assert q2["ndcg@3"] == pytest.approx(0.6131, abs=TOLERANCE)


def test_phase0_exercise_1() -> None:
    # Q3 -> D1 and D4 are correct. Our results: [D2, D4, D1].
    qrels = {"Q3": {"D1": 1, "D4": 1}}
    run = {"Q3": ["D2", "D4", "D1"]}

    result = compute_retrieval_metrics(qrels, run, k_values=[1, 3])
    q3 = result.per_query["Q3"]

    assert q3["recall@1"] == pytest.approx(0.0, abs=TOLERANCE)
    assert q3["recall@3"] == pytest.approx(1.0, abs=TOLERANCE)  # found both...
    assert q3["mrr"] == pytest.approx(0.5, abs=TOLERANCE)
    assert q3["ndcg@3"] == pytest.approx(0.6934, abs=TOLERANCE)  # ...but not at the top


# ===========================================================================
# Part 2: Tests that show HOW the metrics behave
# ===========================================================================


def test_perfect_results_score_1_everywhere() -> None:
    qrels = {"Q": {"A": 1, "B": 1}}
    run = {"Q": ["A", "B", "C"]}  # both correct docs at the very top

    result = compute_retrieval_metrics(qrels, run, k_values=[2, 3])

    for metric_name, value in result.aggregate.items():
        assert value == pytest.approx(1.0, abs=TOLERANCE), metric_name


def test_order_matters_for_mrr_and_ndcg_but_not_for_recall() -> None:
    qrels = {"Q": {"A": 1}}

    # Same docs, different order: correct doc "A" at the top vs at the bottom.
    a_on_top = compute_retrieval_metrics(qrels, {"Q": ["A", "X", "Y"]}, k_values=[3])
    a_at_bottom = compute_retrieval_metrics(qrels, {"Q": ["X", "Y", "A"]}, k_values=[3])

    # Recall only asks "was it found in the top 3?", so both get 1.0
    assert a_on_top.aggregate["recall@3"] == pytest.approx(1.0, abs=TOLERANCE)
    assert a_at_bottom.aggregate["recall@3"] == pytest.approx(1.0, abs=TOLERANCE)

    # MRR cares about the position: rank 1 -> 1/1, rank 3 -> 1/3
    assert a_on_top.aggregate["mrr"] == pytest.approx(1.0, abs=TOLERANCE)
    assert a_at_bottom.aggregate["mrr"] == pytest.approx(1 / 3, abs=TOLERANCE)

    # nDCG also prefers the correct doc near the top
    assert a_on_top.aggregate["ndcg@3"] > a_at_bottom.aggregate["ndcg@3"]


def test_graded_relevance_rewards_the_best_doc_first() -> None:
    # A is "very relevant" (2), B is "somewhat relevant" (1). We put B before A.
    #   Our score   (DCG)  = 1/log2(2) + 2/log2(3) = 2.2619
    #   Best score  (IDCG) = 2/log2(2) + 1/log2(3) = 2.6309
    #   nDCG = 2.2619 / 2.6309 = 0.8597
    qrels = {"Q": {"A": 2, "B": 1}}
    run = {"Q": ["B", "A"]}

    result = compute_retrieval_metrics(qrels, run, k_values=[3])

    assert result.aggregate["ndcg@3"] == pytest.approx(0.8597, abs=TOLERANCE)
    assert result.aggregate["recall@3"] == pytest.approx(1.0, abs=TOLERANCE)  # ignores grades


def test_documents_marked_not_relevant_do_not_count() -> None:
    # Relevance 0 means "a person checked this doc and it is NOT relevant".
    qrels = {"Q": {"A": 1, "X": 0}}
    run = {"Q": ["X", "A"]}

    result = compute_retrieval_metrics(qrels, run, k_values=[1])

    assert result.aggregate["recall@1"] == pytest.approx(0.0, abs=TOLERANCE)
    assert result.aggregate["mrr"] == pytest.approx(0.5, abs=TOLERANCE)  # A is at rank 2


def test_k_bigger_than_the_number_of_results_is_fine() -> None:
    # We ask for the top 10, but only 1 result was returned.
    qrels = {"Q": {"A": 1, "B": 1}}
    run = {"Q": ["A"]}

    result = compute_retrieval_metrics(qrels, run, k_values=[10])

    assert result.aggregate["recall@10"] == pytest.approx(0.5, abs=TOLERANCE)  # 1 of 2


def test_questions_with_no_results_score_zero() -> None:
    # Q2 is missing from the results and Q3 has an empty list.
    # They must count as 0. If they were skipped, the average would wrongly be 1.0.
    qrels = {"Q1": {"A": 1}, "Q2": {"B": 1}, "Q3": {"C": 1}}
    run = {"Q1": ["A"], "Q3": []}

    result = compute_retrieval_metrics(qrels, run, k_values=[1])

    assert result.per_query["Q2"]["mrr"] == 0.0
    assert result.per_query["Q3"]["mrr"] == 0.0
    assert result.aggregate["mrr"] == pytest.approx(1 / 3, abs=TOLERANCE)  # (1 + 0 + 0) / 3


def test_our_list_order_is_kept_exactly() -> None:
    # "Z" is first in our list, so it must be rank 1,
    # even though "A" comes before "Z" in the alphabet.
    qrels = {"Q": {"Z": 1}}
    run = {"Q": ["Z", "A"]}

    result = compute_retrieval_metrics(qrels, run, k_values=[1])

    assert result.aggregate["mrr"] == pytest.approx(1.0, abs=TOLERANCE)


def test_metric_names_are_in_a_fixed_order() -> None:
    # Duplicates are removed and the cut-offs are sorted.
    assert metric_names([10, 5, 5]) == ["recall@5", "recall@10", "mrr", "ndcg@5", "ndcg@10"]


# ===========================================================================
# Part 3: Bad input must stop with a clear error (not a wrong number)
# ===========================================================================


def test_error_when_question_id_is_not_in_answer_key() -> None:
    run_with_typo = {"q1": ["D2"]}  # lowercase "q1", but the answer key has "Q1"

    with pytest.raises(ValueError, match="not in qrels"):
        compute_retrieval_metrics(TOY_QRELS, run_with_typo, k_values=[1])


def test_error_when_a_document_appears_twice() -> None:
    run_with_duplicate = {"Q1": ["D2", "D2"]}

    with pytest.raises(ValueError, match="duplicate doc ids"):
        compute_retrieval_metrics(TOY_QRELS, run_with_duplicate, k_values=[1])


def test_error_when_a_question_has_no_correct_document() -> None:
    qrels = {"Q": {"A": 0}}  # nothing is relevant, so recall can't be calculated

    with pytest.raises(ValueError, match="no relevant docs"):
        compute_retrieval_metrics(qrels, {"Q": ["A"]}, k_values=[1])


def test_error_when_answer_key_is_empty() -> None:
    with pytest.raises(ValueError, match="qrels is empty"):
        compute_retrieval_metrics({}, {}, k_values=[1])


def test_error_when_k_is_zero_or_missing() -> None:
    with pytest.raises(ValueError, match="positive"):
        compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[0])

    with pytest.raises(ValueError, match="positive"):
        compute_retrieval_metrics(TOY_QRELS, TOY_RUN, k_values=[])
