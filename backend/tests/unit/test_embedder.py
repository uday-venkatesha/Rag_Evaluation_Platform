"""
Tests for the embedder, using a FAKE OpenAI client (see tests/fakes.py):
no internet, no API key, no cost, and the same result every time.
"""

import httpx2
import openai
import pytest
from tenacity import wait_none

from rag_eval.rag.embedder import (
    BATCH_SIZE,
    Embedder,
    estimate_cost_usd,
    estimate_tokens,
)
from tests.fakes import FakeOpenAI


def make_embedder(client: FakeOpenAI) -> Embedder:
    return Embedder(api_key="not-used", model="text-embedding-3-small", client=client)


@pytest.fixture(autouse=True)
def no_waiting_between_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    # Real retries wait 1s, 2s, 4s... Tests shouldn't: retry immediately.
    monkeypatch.setattr(Embedder._embed_one_batch.retry, "wait", wait_none())  # type: ignore[attr-defined]


def a_fake_request() -> httpx2.Request:
    return httpx2.Request("POST", "https://api.openai.com/v1/embeddings")


# ===========================================================================


def test_embeds_texts_in_the_same_order() -> None:
    result = make_embedder(FakeOpenAI()).embed(["a", "bbb", "cc"])
    assert [vector[0] for vector in result.vectors] == [1.0, 3.0, 2.0]
    assert result.total_tokens == 30


def test_sends_texts_in_batches() -> None:
    client = FakeOpenAI()
    texts = [f"text {i}" for i in range(BATCH_SIZE * 2 + 5)]  # 205 texts

    result = make_embedder(client).embed(texts)

    assert [len(call) for call in client.calls] == [BATCH_SIZE, BATCH_SIZE, 5]
    assert len(result.vectors) == len(texts)


def test_no_texts_means_no_requests() -> None:
    client = FakeOpenAI()
    result = make_embedder(client).embed([])
    assert result.vectors == []
    assert client.calls == []


def test_temporary_errors_are_retried() -> None:
    client = FakeOpenAI(
        errors_to_raise=[
            openai.APIConnectionError(request=a_fake_request()),
            openai.APITimeoutError(request=a_fake_request()),
        ]
    )
    result = make_embedder(client).embed(["hello"])

    assert len(client.calls) == 3  # failed, failed, worked
    assert len(result.vectors) == 1


def test_gives_up_after_five_attempts() -> None:
    errors: list[Exception] = []
    for _ in range(10):
        errors.append(openai.APIConnectionError(request=a_fake_request()))
    client = FakeOpenAI(errors_to_raise=errors)

    with pytest.raises(openai.APIConnectionError):
        make_embedder(client).embed(["hello"])
    assert len(client.calls) == 5


def test_permanent_errors_are_not_retried() -> None:
    # A wrong API key will never start working by itself: fail at once.
    response = httpx2.Response(401, request=a_fake_request())
    client = FakeOpenAI(
        errors_to_raise=[openai.AuthenticationError("bad key", response=response, body=None)]
    )

    with pytest.raises(openai.AuthenticationError):
        make_embedder(client).embed(["hello"])
    assert len(client.calls) == 1


def test_wrong_embedding_size_is_caught() -> None:
    embedder = Embedder(api_key="x", model="m", dimensions=3, client=FakeOpenAI())
    with pytest.raises(ValueError, match="Expected 3 numbers"):
        embedder.embed(["hello"])


def test_cost_calculation() -> None:
    # text-embedding-3-small costs $0.02 per million tokens.
    assert estimate_cost_usd(1_000_000, "text-embedding-3-small") == pytest.approx(0.02)
    assert estimate_cost_usd(500_000, "text-embedding-3-small") == pytest.approx(0.01)
    assert estimate_cost_usd(1_000_000, "unknown-model") == 0.0


def test_token_estimate_is_about_four_characters_per_token() -> None:
    assert estimate_tokens(["a" * 400, "b" * 400]) == 200
