"""Tests for the versioned prompt templates."""

import pytest

from rag_eval.rag.prompts import build_messages, format_context, get_prompt


def test_context_pieces_are_numbered() -> None:
    assert format_context(["first", "second"]) == "[1] first\n\n[2] second"


def test_messages_contain_rules_context_and_question() -> None:
    messages = build_messages(get_prompt("v1"), "Who won?", ["The Broncos won."])

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "ONLY the context" in messages[0]["content"]
    assert "[1] The Broncos won." in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: Who won?")


def test_unknown_prompt_version_lists_the_known_ones() -> None:
    with pytest.raises(ValueError, match="v1"):
        get_prompt("v999")
