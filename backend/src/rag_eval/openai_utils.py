"""
Things shared by every piece of code that calls OpenAI: retries and prices.

RETRIES
-------
Calls over the internet sometimes fail for TEMPORARY reasons ("too many requests",
a network hiccup, a server error). `@retry_on_temporary_errors` waits and tries again:
1s, 2s, 4s, 8s... ("exponential backoff"), at most 5 attempts.
PERMANENT errors (a wrong API key, a bad request) are NOT retried: trying again
would never help, so we fail at once with the real error.

PRICES
------
US dollars per 1 million tokens, to report what every run costs.
Check https://openai.com/api/pricing if these change.
"""

from typing import Any

import openai
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from rag_eval.logging_config import get_logger

log = get_logger(__name__)

# The temporary errors that are worth retrying.
TEMPORARY_ERRORS = (
    openai.RateLimitError,  # "too many requests, slow down"
    openai.APIConnectionError,  # network problem
    openai.APITimeoutError,  # the request took too long
    openai.InternalServerError,  # a problem on OpenAI's side
)

# Embedding models: one price (only the input text is counted).
EMBEDDING_PRICE_PER_MILLION_TOKENS = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}

# Chat models: reading (input / "prompt") and writing (output / "completion") cost differently.
CHAT_PRICE_PER_MILLION_TOKENS = {
    #               (input, output)
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def embedding_cost_usd(tokens: int, model: str) -> float:
    """Dollars for embedding `tokens` tokens. Unknown model -> 0.0 (we just can't tell)."""
    price = EMBEDDING_PRICE_PER_MILLION_TOKENS.get(model, 0.0)
    return tokens / 1_000_000 * price


def chat_cost_usd(prompt_tokens: int, completion_tokens: int, model: str) -> float:
    """Dollars for one chat call. Unknown model -> 0.0."""
    input_price, output_price = CHAT_PRICE_PER_MILLION_TOKENS.get(model, (0.0, 0.0))
    return (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000


def _log_retry(retry_state: Any) -> None:
    """Called before waiting and trying again, so retries are visible in the logs."""
    error = retry_state.outcome.exception()
    log.warning(
        "openai_request_retry",
        attempt=retry_state.attempt_number,
        error=type(error).__name__,
    )


# Use it by writing `@retry_on_temporary_errors` above a function that calls OpenAI.
retry_on_temporary_errors = retry(
    retry=retry_if_exception_type(TEMPORARY_ERRORS),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    before_sleep=_log_retry,
    reraise=True,
)
