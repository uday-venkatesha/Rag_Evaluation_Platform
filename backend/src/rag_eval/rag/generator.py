"""
Generation: the LLM writes an answer from the retrieved text.

    generator = Generator(api_key="sk-...", model="gpt-4o-mini")
    result = generator.generate("Who won?", ["The Broncos won the game 24-10."])
    result.answer   # "The Broncos won."
    result.cost_usd # 0.00002

SETTINGS THAT MATTER FOR EVALUATION
-----------------------------------
- temperature = 0: the model picks its most likely words instead of varying them.
  Same question -> (almost always) the same answer. For evaluation we want
  repeatable results, not creativity.
- prompt version: recorded with every answer (see prompts.py).
- tokens and cost: recorded with every answer.
"""

from dataclasses import dataclass
from typing import Any

import openai
from langsmith.wrappers import wrap_openai

from rag_eval.openai_utils import chat_cost_usd, retry_on_temporary_errors
from rag_eval.rag.prompts import DEFAULT_PROMPT_VERSION, build_messages, get_prompt


@dataclass
class GenerationResult:
    answer: str
    model: str
    prompt_version: str
    prompt_tokens: int  # tokens the model READ (instructions + context + question)
    completion_tokens: int  # tokens the model WROTE (the answer)
    cost_usd: float


class Generator:
    """
    Writes answers with an OpenAI chat model.
    `client` can replace the real OpenAI client (e.g. a fake one in tests).
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        temperature: float = 0.0,
        client: Any = None,
    ) -> None:
        self.model = model
        self.prompt = get_prompt(prompt_version)  # fails early on an unknown version
        self.temperature = temperature
        if client is None:
            # max_retries=0: we use our own retry policy (openai_utils.py), not a hidden one.
            # wrap_openai: when tracing is on, every call to the model appears in LangSmith
            # with the exact messages sent and the tokens used. (When off, it does nothing.)
            client = wrap_openai(openai.OpenAI(api_key=api_key, max_retries=0, timeout=60))
        self.client = client

    def generate(self, question: str, contexts: list[str]) -> GenerationResult:
        """Ask the model to answer `question` using only `contexts`."""
        messages = build_messages(self.prompt, question, contexts)
        response = self._call_model(messages)

        answer = response.choices[0].message.content or ""
        prompt_tokens = response.usage.prompt_tokens
        completion_tokens = response.usage.completion_tokens

        return GenerationResult(
            answer=answer.strip(),
            model=self.model,
            prompt_version=self.prompt.version,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=chat_cost_usd(prompt_tokens, completion_tokens, self.model),
        )

    @retry_on_temporary_errors  # retry "too many requests", network hiccups...
    def _call_model(self, messages: list[dict[str, str]]) -> Any:
        """ONE request to the chat model."""
        return self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature
        )
