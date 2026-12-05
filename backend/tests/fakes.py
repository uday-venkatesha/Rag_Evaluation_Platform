"""
Fake versions of outside services, shared by many tests.

A fake behaves like the real thing (same method names, same response shape) but runs
entirely on your laptop: no internet, no API key, no cost, same result every time.
"""

from types import SimpleNamespace
from typing import Any

DIMENSIONS = 1536


def fake_vector(text: str) -> list[float]:
    """A made-up embedding: 1,536 numbers, the first one depends on the text."""
    vector = [0.0] * DIMENSIONS
    vector[0] = float(len(text))
    return vector


class FakeOpenAI:
    """
    Pretends to be `openai.OpenAI`. Supports `client.embeddings.create(model=, input=)`.

    errors_to_raise: errors to raise on the first calls, to test retrying.
    """

    def __init__(self, errors_to_raise: list[Exception] | None = None) -> None:
        self.calls: list[list[str]] = []  # every request we received
        self.errors_to_raise = errors_to_raise or []
        self.embeddings = self  # so `client.embeddings.create` works

    def create(self, model: str, input: list[str]) -> Any:
        self.calls.append(input)
        if self.errors_to_raise:
            raise self.errors_to_raise.pop(0)

        items = []
        for index, text in enumerate(input):
            items.append(SimpleNamespace(index=index, embedding=fake_vector(text)))
        items.reverse()  # OpenAI doesn't promise the order: make sure we sort by index

        return SimpleNamespace(data=items, usage=SimpleNamespace(total_tokens=len(input) * 10))


class FakeChatOpenAI:
    """
    Pretends to be `openai.OpenAI` for chat. Supports
    `client.chat.completions.create(model=, messages=, temperature=)`.

    answer:          what the "model" replies, every time.
    errors_to_raise: errors to raise on the first calls, to test retrying.
    """

    def __init__(self, answer: str = "  Paris.  ", errors_to_raise: list[Exception] | None = None):
        self.answer = answer
        self.errors_to_raise = errors_to_raise or []
        self.calls: list[dict[str, Any]] = []  # every request we received
        # So that `client.chat.completions.create(...)` works:
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model: str, messages: list[dict[str, str]], temperature: float) -> Any:
        self.calls.append({"model": model, "messages": messages, "temperature": temperature})
        if self.errors_to_raise:
            raise self.errors_to_raise.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.answer))],
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100),
        )
