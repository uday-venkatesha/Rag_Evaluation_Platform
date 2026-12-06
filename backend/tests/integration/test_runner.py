"""
Integration tests for the evaluation runner: real database, fake pipeline and judge.

They check the runner's three habits:
    1. one bad question doesn't kill the run,
    2. an interrupted run can be resumed without paying twice,
    3. a crash is recorded on the run ("failed" + the reason).
"""

from typing import Any

import pytest
from sqlalchemy.orm import Session

from rag_eval.data.schemas import Document, EvalDataset, Qrel, Query, Reference
from rag_eval.db.models import EvalRun
from rag_eval.evaluation.generation_metrics import GenerationScores, JudgeInput
from rag_eval.evaluation.run_config import RunConfig
from rag_eval.evaluation.runner import create_run, execute_run, results_of
from rag_eval.rag.pipeline import PipelineAnswer
from rag_eval.rag.retriever import RetrievedChunk

# A tiny dataset: 3 questions, each with one correct document.
DATASET = EvalDataset(
    name="test-runner",
    documents=[
        Document(doc_id="d1", title="", text="Paris is the capital of France."),
        Document(doc_id="d2", title="", text="Rome is the capital of Italy."),
        Document(doc_id="d3", title="", text="Berlin is the capital of Germany."),
    ],
    queries=[
        Query(query_id="q1", text="Capital of France?"),
        Query(query_id="q2", text="Capital of Italy?"),
        Query(query_id="q3", text="Capital of Germany?"),
    ],
    qrels=[
        Qrel(query_id="q1", doc_id="d1"),
        Qrel(query_id="q2", doc_id="d2"),
        Qrel(query_id="q3", doc_id="d3"),
    ],
    references=[
        Reference(query_id="q1", answers=["Paris"]),
        Reference(query_id="q2", answers=["Rome"]),
        Reference(query_id="q3", answers=["Berlin"]),
    ],
)

# What the fake pipeline "finds" and "answers" for each question.
FAKE_RESULTS = {
    "Capital of France?": ("Paris is the capital.", ["d1", "d2"]),  # right doc at rank 1
    "Capital of Italy?": ("Rome is the capital.", ["d2", "d1"]),  # right doc at rank 1
    "Capital of Germany?": ("Berlin is the capital.", ["d1", "d3"]),  # right doc at rank 2
}


class FakePipeline:
    """Answers from FAKE_RESULTS. Questions listed in `fail_on` raise an error."""

    def __init__(self, fail_on: set[str] | None = None) -> None:
        self.fail_on = fail_on or set()
        self.questions_asked: list[str] = []

    def answer(self, question: str) -> PipelineAnswer:
        self.questions_asked.append(question)
        if question in self.fail_on:
            raise TimeoutError("OpenAI did not answer")
        answer, doc_ids = FAKE_RESULTS[question]
        return PipelineAnswer(
            question=question,
            answer=answer,
            contexts=[RetrievedChunk(doc_ids[0], 0, "some context", 0.1)],
            retrieved_doc_ids=doc_ids,
            model="fake",
            prompt_version="v1",
            prompt_tokens=10,
            completion_tokens=5,
            cost_usd=0.001,
            retrieval_ms=1.0,
            generation_ms=2.0,
            total_ms=3.0,
            trace_id=None,
            context_doc_ids=[doc_ids[0]],
        )


class FakeJudge:
    """Gives every answer faithfulness 1.0 and relevancy 0.8 (or crashes, if told to)."""

    def __init__(self, crash: bool = False) -> None:
        self.crash = crash
        self.judged: list[str] = []

    def score_many(self, items: list[JudgeInput], max_concurrency: int = 1) -> list[Any]:
        if self.crash:
            raise RuntimeError("judge crashed")
        self.judged.extend(item.question for item in items)
        return [GenerationScores(1.0, 0.8, refused=False) for _ in items]

    def cost_usd(self) -> float:
        return 0.01 * len(self.judged)


def new_run(session: Session) -> EvalRun:
    return create_run(session, RunConfig(name="test", dataset="test-runner"))


# ===========================================================================


@pytest.mark.integration
def test_a_run_produces_all_five_metrics(db_session: Session) -> None:
    run = new_run(db_session)
    assert run.status == "queued"

    execute_run(db_session, run.id, DATASET, FakePipeline(), FakeJudge())  # type: ignore[arg-type]

    assert run.status == "completed"
    metrics = run.aggregate_metrics or {}
    assert metrics["recall@5"] == 1.0  # all 3 correct documents are in the top 5
    assert metrics["mrr"] == pytest.approx((1 + 1 + 0.5) / 3)  # q3's document was 2nd
    assert "ndcg@10" in metrics
    assert metrics["faithfulness"] == 1.0
    assert metrics["answer_relevancy"] == pytest.approx(0.8)  # 0.8+0.8+0.8 / 3 has rounding
    assert metrics["contains_gold_answer"] == 1.0
    assert metrics["failed_questions"] == 0
    assert run.cost_usd == pytest.approx(3 * 0.001 + 3 * 0.01)  # answering + judging

    rows = results_of(db_session, run.id)
    assert len(rows) == 3  # one row per question
    assert rows[0].answer == "Paris is the capital."
    assert rows[0].contexts == [{"doc_id": "d1", "chunk_index": 0, "text": "some context"}]
    assert rows[0].metrics["mrr"] == 1.0  # per-question scores are saved too


@pytest.mark.integration
def test_one_failing_question_does_not_stop_the_run(db_session: Session) -> None:
    run = new_run(db_session)
    pipeline = FakePipeline(fail_on={"Capital of Italy?"})

    execute_run(db_session, run.id, DATASET, pipeline, FakeJudge())  # type: ignore[arg-type]

    assert run.status == "completed"
    metrics = run.aggregate_metrics or {}
    assert metrics["failed_questions"] == 1
    # The failed question counts as 0 for search (it is NOT skipped): (1 + 0 + 0.5) / 3
    assert metrics["mrr"] == pytest.approx(1.5 / 3)

    failed = next(row for row in results_of(db_session, run.id) if row.query_id == "q2")
    assert failed.error is not None and "OpenAI did not answer" in failed.error
    assert failed.answer is None


@pytest.mark.integration
def test_a_crash_is_recorded_and_the_run_can_be_resumed(db_session: Session) -> None:
    run = new_run(db_session)
    first_pipeline = FakePipeline()

    # Attempt 1: all questions are answered, then the judge crashes.
    with pytest.raises(RuntimeError, match="judge crashed"):
        execute_run(db_session, run.id, DATASET, first_pipeline, FakeJudge(crash=True))  # type: ignore[arg-type]
    assert run.status == "failed"
    assert run.error is not None and "judge crashed" in run.error
    assert len(first_pipeline.questions_asked) == 3

    # Attempt 2 (resume): the answers are already saved, so NO question is asked again.
    second_pipeline = FakePipeline()
    execute_run(db_session, run.id, DATASET, second_pipeline, FakeJudge())  # type: ignore[arg-type]

    assert run.status == "completed"
    assert run.error is None
    assert second_pipeline.questions_asked == []  # nothing paid twice
    assert (run.aggregate_metrics or {})["faithfulness"] == 1.0


@pytest.mark.integration
def test_a_completed_run_is_not_run_again(db_session: Session) -> None:
    run = new_run(db_session)
    execute_run(db_session, run.id, DATASET, FakePipeline(), FakeJudge())  # type: ignore[arg-type]

    again = FakePipeline()
    execute_run(db_session, run.id, DATASET, again, FakeJudge())  # type: ignore[arg-type]

    assert again.questions_asked == []
