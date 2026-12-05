"""Tests for the retrieval-evaluation command (with BM25, so no OpenAI or database)."""

from pathlib import Path

import pytest

from rag_eval.data.schemas import Document, EvalDataset, Qrel, Query, Reference
from rag_eval.evaluation.retrieval_eval import (
    bm25_run,
    missed_questions,
    print_comparison,
    save_results,
)
from rag_eval.evaluation.retrieval_metrics import metric_names


def tiny_dataset() -> EvalDataset:
    return EvalDataset(
        name="tiny",
        documents=[
            Document(doc_id="paris", title="Paris", text="The Eiffel Tower is in Paris."),
            Document(doc_id="rome", title="Rome", text="The Colosseum is in Rome."),
        ],
        queries=[
            Query(query_id="q1", text="Where is the Eiffel Tower?"),
            Query(query_id="q2", text="What about pizza?"),  # shares no words with any doc
        ],
        qrels=[Qrel(query_id="q1", doc_id="paris"), Qrel(query_id="q2", doc_id="rome")],
        references=[
            Reference(query_id="q1", answers=["Paris"]),
            Reference(query_id="q2", answers=["Naples"]),
        ],
    )


def test_bm25_run_has_a_ranked_list_for_every_question() -> None:
    run = bm25_run(tiny_dataset())
    assert run["q1"][0] == "paris"
    assert set(run) == {"q1", "q2"}


def test_missed_questions_lists_questions_without_the_correct_document() -> None:
    run = {"q1": ["paris", "rome"], "q2": ["paris"]}
    missed = missed_questions(tiny_dataset(), run)
    assert [item["query_id"] for item in missed] == ["q2"]
    assert missed[0]["correct"] == ["rome"]


def test_saved_results_can_be_compared(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scores = {}
    for name in metric_names([1, 3, 5, 10]):  # recall@1 ... ndcg@10
        scores[name] = 0.5
    better = {**scores, "mrr": 0.9}
    save_results(tmp_path, "worse", {"experiment": "worse", "aggregate": scores, "cost_usd": 0})
    save_results(tmp_path, "better", {"experiment": "better", "aggregate": better, "cost_usd": 0})

    print_comparison(tmp_path)

    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("better")  # best MRR first
    assert lines[2].startswith("worse")


def test_comparison_with_no_results_explains_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    print_comparison(tmp_path)
    assert "make eval-retrieval" in capsys.readouterr().out
