"""Tests for the answer generator, with a fake OpenAI chat client (free, offline)."""

import httpx2
import openai
import pytest
from tenacity import wait_none

from rag_eval.openai_utils import chat_cost_usd
from rag_eval.rag.generator import Generator
from tests.fakes import FakeChatOpenAI


@pytest.fixture(autouse=True)
def no_waiting_between_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Generator._call_model.retry, "wait", wait_none())  # type: ignore[attr-defined]


def make_generator(client: FakeChatOpenAI) -> Generator:
    return Generator(api_key="not-used", model="gpt-4o-mini", client=client)


def test_answer_tokens_and_cost_are_returned() -> None:
    result = make_generator(FakeChatOpenAI(answer="  Paris.  ")).generate("Where?", ["In Paris."])

    assert result.answer == "Paris."  # extra spaces removed
    assert result.prompt_tokens == 1000
    assert result.completion_tokens == 100
    # gpt-4o-mini: 1000 x $0.15/M + 100 x $0.60/M
    assert result.cost_usd == pytest.approx(0.00021)
    assert result.prompt_version == "v1"


def test_the_model_gets_our_prompt_with_temperature_zero() -> None:
    client = FakeChatOpenAI()
    make_generator(client).generate("Where is the tower?", ["The tower is in Paris."])

    call = client.calls[0]
    assert call["model"] == "gpt-4o-mini"
    assert call["temperature"] == 0.0  # repeatable answers
    assert "[1] The tower is in Paris." in call["messages"][1]["content"]
    assert "Question: Where is the tower?" in call["messages"][1]["content"]


def test_temporary_errors_are_retried() -> None:
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    client = FakeChatOpenAI(errors_to_raise=[openai.APIConnectionError(request=request)])

    result = make_generator(client).generate("Where?", ["In Paris."])

    assert len(client.calls) == 2  # failed once, then worked
    assert result.answer == "Paris."


def test_unknown_prompt_version_fails_at_start() -> None:
    with pytest.raises(ValueError, match="Unknown prompt version"):
        Generator(api_key="x", model="gpt-4o-mini", prompt_version="v999", client=FakeChatOpenAI())


def test_chat_cost() -> None:
    assert chat_cost_usd(1_000_000, 0, "gpt-4o-mini") == pytest.approx(0.15)
    assert chat_cost_usd(0, 1_000_000, "gpt-4o-mini") == pytest.approx(0.60)
    assert chat_cost_usd(1_000_000, 1_000_000, "unknown-model") == 0.0
