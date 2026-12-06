"""
Tests for the generation metrics helpers and the judge's refusal handling.

The Ragas scoring itself needs a real LLM, so it is tested by running
`make eval-generation` (see docs/learning/phase-08-generation-metrics.md).
Everything here runs offline and costs nothing.
"""

import asyncio
import math
from types import SimpleNamespace
from typing import Any

import openai

from rag_eval.evaluation.generation_eval import summarize
from rag_eval.evaluation.generation_metrics import (
    GenerationJudge,
    JudgeInput,
    UsageCounter,
    average,
    clean_score,
    contains_gold_answer,
    is_refusal,
)
from rag_eval.rag.prompts import REFUSAL_ANSWER

# ---- refusals ---------------------------------------------------------------


def test_our_refusal_sentence_is_recognised() -> None:
    assert is_refusal(REFUSAL_ANSWER)
    assert is_refusal("I don\u2019t know based on the provided context.")  # curly apostrophe


def test_a_normal_answer_is_not_a_refusal() -> None:
    assert not is_refusal("The company beat out nine other contestants.")


def test_refusals_are_not_sent_to_the_judge() -> None:
    # A real client with a fake key: if the judge tried to call OpenAI, it would fail.
    client = openai.AsyncOpenAI(api_key="sk-test-not-real")
    judge = GenerationJudge("unused", "gpt-4o-mini", "text-embedding-3-small", client=client)

    scores = judge.score_many([JudgeInput("Who painted the Mona Lisa?", REFUSAL_ANSWER, ["x"])])

    assert scores[0].refused is True
    assert scores[0].faithfulness is None
    assert scores[0].answer_relevancy is None
    assert judge.usage.chat_calls == 0  # nothing was sent, nothing was paid
    assert judge.cost_usd() == 0.0


# ---- gold answers -----------------------------------------------------------


def test_gold_answer_found_despite_punctuation_and_currency_signs() -> None:
    answer = "A Probationer earns £32,583 after 6 years of teaching."
    assert contains_gold_answer(answer, ["32,583", "£32,583"])


def test_gold_answer_found_ignoring_capital_letters() -> None:
    assert contains_gold_answer("Nine other contestants.", ["nine"])


def test_any_accepted_gold_answer_is_enough() -> None:
    assert contains_gold_answer("It was Denver.", ["Denver Broncos", "Denver"])


def test_missing_gold_answer_is_detected() -> None:
    assert not contains_gold_answer("The company beat out ten contestants.", ["nine"])


def test_an_empty_gold_answer_never_matches() -> None:
    # "" is inside every text, so it must not count as a match.
    assert not contains_gold_answer("anything", ["", "!!"])


# ---- scores and averages ----------------------------------------------------


def test_not_a_number_becomes_none() -> None:
    assert clean_score(float("nan")) is None
    assert clean_score(None) is None
    assert clean_score(0.5) == 0.5


def test_average_skips_missing_values() -> None:
    assert average([1.0, None, 0.5]) == 0.75
    assert average([None, None]) is None
    assert average([]) is None


def test_summary_averages_answered_questions_and_counts_refusals() -> None:
    rows = [
        {"refused": False, "faithfulness": 1.0, "answer_relevancy": 0.8,
         "contains_gold_answer": True},
        {"refused": False, "faithfulness": 0.5, "answer_relevancy": 0.6,
         "contains_gold_answer": False},
        {"refused": True, "faithfulness": None, "answer_relevancy": None,
         "contains_gold_answer": False},
        {"refused": False, "faithfulness": None, "answer_relevancy": 1.0,
         "contains_gold_answer": True},  # judge couldn't score faithfulness
    ]  # fmt: skip

    summary = summarize(rows)

    assert summary["questions"] == 4
    assert summary["answered"] == 3
    assert summary["refusal_rate"] == 0.25
    assert summary["faithfulness"] == 0.75  # (1.0 + 0.5) / 2: None is skipped
    assert math.isclose(summary["answer_relevancy"], 0.8)  # (0.8 + 0.6 + 1.0) / 3
    assert summary["contains_gold_answer"] == 0.5  # 2 of 4 (refusals count as "no")


# ---- cost counting ----------------------------------------------------------


class FakeAsyncClient:
    """Pretends to be OpenAI's async client: just returns token counts."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.embeddings = SimpleNamespace(create=self._embed)

    async def _chat(self, **kwargs: Any) -> Any:
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100))

    async def _embed(self, **kwargs: Any) -> Any:
        return SimpleNamespace(usage=SimpleNamespace(total_tokens=50))


def test_usage_counter_adds_up_tokens_and_cost() -> None:
    client = FakeAsyncClient()
    counter = UsageCounter()
    counter.attach_to(client)

    async def make_calls() -> None:
        await client.chat.completions.create(model="gpt-4o-mini")
        await client.chat.completions.create(model="gpt-4o-mini")
        await client.embeddings.create(input="x")

    asyncio.run(make_calls())

    assert counter.chat_calls == 2
    assert counter.prompt_tokens == 2000
    assert counter.completion_tokens == 200
    assert counter.embedding_tokens == 50
    # gpt-4o-mini: 2000 x $0.15/M + 200 x $0.60/M;  embeddings: 50 x $0.02/M
    expected = 2000 * 0.15 / 1e6 + 200 * 0.60 / 1e6 + 50 * 0.02 / 1e6
    assert math.isclose(counter.cost_usd("gpt-4o-mini", "text-embedding-3-small"), expected)
