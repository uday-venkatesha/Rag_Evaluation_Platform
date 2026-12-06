"""
Generation metrics: is the AI's ANSWER any good? (Phase 8)

THE PROBLEM
-----------
Retrieval metrics (Phase 6) only check the SEARCH. The answer can still be bad:
    - it can contain made-up facts that are not in the context ("hallucination"),
    - it can talk about something else than what was asked.
There is no answer key for "is this sentence supported?", so we ask ANOTHER LLM
to act as a judge. This is called "LLM-as-judge". The library Ragas does it for us.

THE TWO METRICS (each a score from 0.0 to 1.0, higher is better)
------------------------------------------------------------------
FAITHFULNESS: is every claim in the answer supported by the retrieved context?
    1. The judge splits the answer into small claims ("statements").
    2. For each claim it decides: does the context support it? yes / no.
    3. Score = supported claims / all claims.
    "£32,583 after 6 years" + context says so          -> 1.0
    "£50,000 and a free car" + context says £32,583    -> 0.0  (hallucination!)

ANSWER RELEVANCY: does the answer address the question that was asked?
    1. The judge reads ONLY the answer and guesses which question it answers (3 times).
    2. We compare those guessed questions with the real question (embeddings, cosine).
    3. Score = average similarity. Vague answers ("it depends...") score 0.
    Note: it does NOT check truth. "£50,000 and a free car" is perfectly relevant!
    That's why we need both metrics.

REFUSALS ARE COUNTED SEPARATELY
-------------------------------
Our prompt tells the LLM to reply "I don't know based on the provided context."
when the context lacks the answer. Ragas would score that 0.0 on both metrics,
which would make an HONEST refusal look like a hallucination. So we don't send
refusals to the judge (saves money too) and report the refusal rate on its own.

A FREE EXTRA CHECK: "contains gold answer"
-----------------------------------------
SQuAD gives the correct answer for every question ("32,583"). We check whether
the AI's answer contains it. No LLM needed, so it costs nothing. It is a useful
sanity check for the judge: faithful + relevant + contains the gold answer = great.

WHY async?
----------
Ragas talks to OpenAI with "async" code (it can wait for several replies at once).
You don't need to understand async for this file. Just know that
`score_many()` runs everything and gives back normal results.
"""

import asyncio
import math
import os
import re
import string
from dataclasses import dataclass
from typing import Any

# Ragas sends anonymous usage statistics by default. We switch that off
# (before importing ragas, which reads this setting).
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import openai
from langsmith import traceable
from langsmith.wrappers import wrap_openai
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

from rag_eval.openai_utils import chat_cost_usd, embedding_cost_usd

# ---------------------------------------------------------------------------
# Small helpers (no LLM needed)
# ---------------------------------------------------------------------------


def is_refusal(answer: str) -> bool:
    """True if the answer is our "I don't know" reply (see REFUSAL_ANSWER in prompts.py)."""
    # "\u2019" is the curly apostrophe that some text uses: treat it like a normal one.
    text = answer.lower().replace("\u2019", "'")
    return "i don't know" in text


def normalize(text: str) -> str:
    """Lowercase, remove punctuation and extra spaces: "The £32,583!" -> "the 32583"."""
    text = text.lower()
    # Also remove currency signs and curly quotes (\u2018 \u2019 \u201c \u201d).
    for character in string.punctuation + "£€\u2018\u2019\u201c\u201d":
        text = text.replace(character, "")
    return re.sub(r"\s+", " ", text).strip()


def contains_gold_answer(answer: str, gold_answers: list[str]) -> bool:
    """True if ANY of the accepted gold answers appears inside the AI's answer."""
    normalized_answer = normalize(answer)
    for gold in gold_answers:  # noqa: SIM110  (a plain loop is easier to read than any())
        if normalize(gold) and normalize(gold) in normalized_answer:
            return True
    return False


def clean_score(value: Any) -> float | None:
    """Ragas returns NaN ("not a number") when it can't score. We store None instead."""
    if value is None or math.isnan(float(value)):
        return None
    return float(value)


def average(values: list[float | None]) -> float | None:
    """The average of the values that exist (None values are skipped)."""
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


# ---------------------------------------------------------------------------
# Counting what the judge costs
# ---------------------------------------------------------------------------


class UsageCounter:
    """
    Counts the tokens the judge uses, so every evaluation run knows its cost.

    How: we put a thin "counting layer" around the OpenAI client's two methods.
    Ragas calls them as usual. Our layer passes each call on, reads the token
    counts from the reply, adds them up, and returns the reply unchanged.
    """

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.embedding_tokens = 0
        self.chat_calls = 0

    def attach_to(self, client: Any) -> None:
        original_chat = client.chat.completions.create
        original_embeddings = client.embeddings.create

        async def counting_chat(*args: Any, **kwargs: Any) -> Any:
            reply = await original_chat(*args, **kwargs)
            self.chat_calls += 1
            if reply.usage is not None:
                self.prompt_tokens += reply.usage.prompt_tokens
                self.completion_tokens += reply.usage.completion_tokens
            return reply

        async def counting_embeddings(*args: Any, **kwargs: Any) -> Any:
            reply = await original_embeddings(*args, **kwargs)
            if reply.usage is not None:
                self.embedding_tokens += reply.usage.total_tokens
            return reply

        client.chat.completions.create = counting_chat
        client.embeddings.create = counting_embeddings

    def cost_usd(self, chat_model: str, embedding_model: str) -> float:
        return chat_cost_usd(
            self.prompt_tokens, self.completion_tokens, chat_model
        ) + embedding_cost_usd(self.embedding_tokens, embedding_model)


# ---------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------


@dataclass
class JudgeInput:
    """Everything the judge needs for one question."""

    question: str
    answer: str
    contexts: list[str]  # the chunk texts the AI was given


@dataclass
class GenerationScores:
    faithfulness: float | None  # None = not scored (refusal, or the judge couldn't)
    answer_relevancy: float | None
    refused: bool
    error: str | None = None  # why the judge failed on this answer, if it did


class GenerationJudge:
    """
    Scores answers with Ragas, using a (cheap) OpenAI model as the judge.

        judge = GenerationJudge(api_key="sk-...", model="gpt-4o-mini",
                                embedding_model="text-embedding-3-small")
        scores = judge.score_many([JudgeInput(question, answer, contexts), ...])

    `client` lets tests pass a fake OpenAI client instead of the real one.
    """

    def __init__(
        self, api_key: str, model: str, embedding_model: str, client: Any | None = None
    ) -> None:
        self.model = model
        self.embedding_model = embedding_model
        if client is None:
            # wrap_openai: if LangSmith tracing is on, every judge call is recorded,
            # so you can read exactly which claims the judge found and how it voted.
            client = wrap_openai(openai.AsyncOpenAI(api_key=api_key, timeout=60))
        self.usage = UsageCounter()
        self.usage.attach_to(client)  # must happen BEFORE Ragas receives the client

        llm = llm_factory(model, client=client, temperature=0.0)
        embeddings = OpenAIEmbeddings(client=client, model=embedding_model)
        self.faithfulness = Faithfulness(llm=llm)
        self.answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)

    @traceable(name="judge", run_type="chain")
    async def ascore(self, item: JudgeInput) -> GenerationScores:
        """Score ONE answer (async; most code should use score_many instead)."""
        if is_refusal(item.answer):
            return GenerationScores(faithfulness=None, answer_relevancy=None, refused=True)

        faithfulness = await self.faithfulness.ascore(
            user_input=item.question, response=item.answer, retrieved_contexts=item.contexts
        )
        relevancy = await self.answer_relevancy.ascore(
            user_input=item.question, response=item.answer
        )
        return GenerationScores(
            faithfulness=clean_score(faithfulness.value),
            answer_relevancy=clean_score(relevancy.value),
            refused=False,
        )

    def score_many(
        self, items: list[JudgeInput], max_concurrency: int = 1
    ) -> list[GenerationScores]:
        """
        Score a list of answers and return the scores in the same order.

        max_concurrency = how many answers are judged AT THE SAME TIME.
            1 -> one after the other (slow: 200 answers x ~4 s = ~13 minutes)
            8 -> 8 at once (~8x faster), but never more than 8 waiting on OpenAI.
        Why a limit at all? Sending 200 at once would hit OpenAI's rate limit.

        One answer that fails (e.g. the judge's reply can't be read) does NOT stop
        the others: its scores are None and the reason is kept in `error`.
        """
        # A "semaphore" is like a car park with N spaces: a task must get a space
        # before it may call OpenAI, and gives it back when done.
        limit = asyncio.Semaphore(max_concurrency)
        finished = 0

        async def score_one(item: JudgeInput) -> GenerationScores:
            nonlocal finished  # lets this inner function update the counter above
            async with limit:
                try:
                    scores = await self.ascore(item)
                except Exception as error:
                    scores = GenerationScores(None, None, refused=False, error=repr(error))
            finished += 1
            print(f"  judged {finished}/{len(items)}", end="\r", flush=True)
            return scores

        async def score_all() -> list[GenerationScores]:
            tasks = []
            for item in items:
                tasks.append(score_one(item))
            # gather() runs all tasks (the semaphore keeps at most N busy at once)
            # and returns their results IN THE ORIGINAL ORDER.
            results = await asyncio.gather(*tasks)
            print()  # end the progress line
            return list(results)

        # asyncio.run starts the "async engine", runs score_all(), and stops it again.
        return asyncio.run(score_all())

    def cost_usd(self) -> float:
        """What the judge has cost so far."""
        return self.usage.cost_usd(self.model, self.embedding_model)
