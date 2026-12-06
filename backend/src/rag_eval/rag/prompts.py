"""
Prompt templates: the instructions we give the LLM, with VERSION numbers.

WHY VERSION PROMPTS?
--------------------
Changing one word of a prompt can change the answers (and the scores) a lot.
So a prompt is treated like code: it gets a version ("v1", "v2"...), every
evaluation run records which version it used, and an old version is never
edited, only a NEW version added. Then "v2 is better than v1" can be measured.

WHAT THE LLM RECEIVES
---------------------
Two messages:
  - "system": the rules of the game (who you are, how to answer).
  - "user":   the retrieved text pieces ("context") + the question.

    system: You answer questions using ONLY the context below...
    user:   Context:
            [1] CBS set the base rate for a 30-second advertisement...
            [2] QuickBooks sponsored a "Small Business Big Game" contest...

            Question: How many other contestants did the company beat out?

THE KEY RULE: "use ONLY the context"
------------------------------------
GPT already knows a lot about the world. If we let it use that knowledge, we
could no longer tell whether a good answer came from our RETRIEVAL or from GPT's
memory, and we couldn't catch made-up facts ("hallucinations").
Phase 8 measures exactly this rule ("faithfulness").
"""

from dataclasses import dataclass


@dataclass(frozen=True)  # frozen = cannot be changed after creation
class PromptTemplate:
    version: str
    system: str
    user: str  # contains {context} and {question}, filled in by build_messages()


# The exact sentence the LLM must reply when the context doesn't contain the answer.
# The evaluation (Phase 8) looks for it, to count "refusals" separately.
REFUSAL_ANSWER = "I don't know based on the provided context."

PROMPTS = {
    "v1": PromptTemplate(
        version="v1",
        system=(
            "You answer questions using ONLY the context below. "
            "If the context does not contain the answer, reply exactly: "
            f'"{REFUSAL_ANSWER}" '
            "Keep the answer short: one sentence."
        ),
        user="Context:\n{context}\n\nQuestion: {question}",
    ),
}

DEFAULT_PROMPT_VERSION = "v1"


def get_prompt(version: str) -> PromptTemplate:
    """The prompt with this version, or a clear error listing the versions that exist."""
    if version not in PROMPTS:
        raise ValueError(f"Unknown prompt version {version!r}. Known: {sorted(PROMPTS)}")
    return PROMPTS[version]


def format_context(texts: list[str]) -> str:
    """Number the pieces of context: "[1] first piece\\n\\n[2] second piece"."""
    numbered = []
    for number, text in enumerate(texts, start=1):
        numbered.append(f"[{number}] {text}")
    return "\n\n".join(numbered)


def build_messages(
    prompt: PromptTemplate, question: str, contexts: list[str]
) -> list[dict[str, str]]:
    """The messages to send to the chat model, in OpenAI's format."""
    user_message = prompt.user.format(context=format_context(contexts), question=question)
    return [
        {"role": "system", "content": prompt.system},
        {"role": "user", "content": user_message},
    ]
