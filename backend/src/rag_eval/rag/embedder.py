"""
Turning text into embeddings with OpenAI.

WHAT IS AN EMBEDDING?
---------------------
A list of numbers (1,536 for "text-embedding-3-small") that captures the MEANING
of a text. Texts with similar meaning get similar lists of numbers, even when they
use different words:

    "How tall is the Eiffel Tower?"   -> [0.12, -0.80, 0.33, ...]
    "Eiffel Tower height"             -> [0.11, -0.78, 0.35, ...]   very close!
    "Best pizza in Naples"            -> [-0.60, 0.20, -0.05, ...]  far away

THREE PRODUCTION HABITS IN THIS FILE
------------------------------------
1. BATCHING: we send up to 100 texts in ONE request, instead of 100 requests.
   Far fewer round trips over the internet = much faster.

2. RETRIES WITH BACKOFF: temporary failures ("too many requests", a network
   hiccup) are retried with growing waits: 1s, 2s, 4s... Permanent errors (e.g. a
   wrong API key) are not. The rules live in openai_utils.py, shared with the
   answer generator.

3. COST TRACKING: OpenAI tells us how many tokens each request used.
   We add them up so every ingestion reports what it cost.
"""

from dataclasses import dataclass
from typing import Any

import openai

from rag_eval.openai_utils import embedding_cost_usd, retry_on_temporary_errors

# How many texts to send in one request. (OpenAI allows up to 2,048 per request,
# but smaller batches mean less work is lost if one request fails.)
BATCH_SIZE = 100


@dataclass
class EmbeddingResult:
    """What `embed()` gives back."""

    vectors: list[list[float]]  # one embedding per input text, in the same order
    total_tokens: int  # how many tokens OpenAI counted (this is what you pay for)


def estimate_cost_usd(total_tokens: int, model: str) -> float:
    """Dollars for a number of tokens. Unknown model -> 0.0 (we just can't tell)."""
    return embedding_cost_usd(total_tokens, model)


def estimate_tokens(texts: list[str]) -> int:
    """
    A quick token estimate WITHOUT calling OpenAI: English text averages
    about 4 characters per token. Good enough to predict the cost before spending.
    """
    total_characters = 0
    for text in texts:
        total_characters += len(text)
    return total_characters // 4


class Embedder:
    """
    Turns texts into embeddings.

        embedder = Embedder(api_key="sk-...", model="text-embedding-3-small")
        result = embedder.embed(["hello", "world"])
        result.vectors       # [[...1,536 numbers...], [...1,536 numbers...]]
        result.total_tokens  # 2

    `client` can be given to replace the real OpenAI client, e.g. by a fake one in
    tests, so tests run without internet, without a key and without costing money.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        dimensions: int = 1536,
        client: Any = None,
    ) -> None:
        self.model = model
        self.dimensions = dimensions
        if client is None:
            # max_retries=0: the OpenAI library has its own hidden retries. We turn them
            # off so there is exactly ONE retry policy (ours, below) and we can see it.
            client = openai.OpenAI(api_key=api_key, max_retries=0, timeout=60)
        self.client = client

    def embed(self, texts: list[str]) -> EmbeddingResult:
        """Embed any number of texts, sending them in batches of BATCH_SIZE."""
        all_vectors: list[list[float]] = []
        total_tokens = 0

        for batch_start in range(0, len(texts), BATCH_SIZE):
            batch = texts[batch_start : batch_start + BATCH_SIZE]
            vectors, tokens = self._embed_one_batch(batch)
            all_vectors.extend(vectors)
            total_tokens += tokens

        return EmbeddingResult(vectors=all_vectors, total_tokens=total_tokens)

    # The retry policy (see openai_utils.py): retry temporary errors with growing waits,
    # at most 5 attempts. Written as a "decorator": the @ line above the function.
    @retry_on_temporary_errors
    def _embed_one_batch(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """ONE request to OpenAI for up to BATCH_SIZE texts."""
        response = self.client.embeddings.create(model=self.model, input=texts)

        # OpenAI returns one item per text. Each item says which text it belongs to
        # (`index`), so we sort by it to be 100% sure the order matches our input.
        items = sorted(response.data, key=lambda item: item.index)

        vectors = []
        for item in items:
            # Catch surprises early: a wrong size would be refused by the database later.
            if len(item.embedding) != self.dimensions:
                raise ValueError(
                    f"Expected {self.dimensions} numbers per embedding, "
                    f"got {len(item.embedding)} from model {self.model}"
                )
            vectors.append(item.embedding)

        if len(vectors) != len(texts):
            raise ValueError(f"Sent {len(texts)} texts but got {len(vectors)} embeddings")

        return vectors, response.usage.total_tokens
