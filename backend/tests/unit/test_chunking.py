"""Tests for cutting text into chunks."""

import pytest

from rag_eval.rag.chunking import chunk_text


def test_short_text_is_one_chunk() -> None:
    assert chunk_text("A short paragraph.", chunk_size=500, chunk_overlap=50) == [
        "A short paragraph."
    ]


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("   \n  ", chunk_size=500, chunk_overlap=50) == []


def test_whitespace_is_tidied() -> None:
    assert chunk_text("a   b\n\nc", chunk_size=500, chunk_overlap=0) == ["a b c"]


def test_the_example_from_the_docstring() -> None:
    chunks = chunk_text("one two three four five", chunk_size=10, chunk_overlap=4)
    assert chunks == ["one two", "two three", "three four", "four five"]


def test_no_overlap() -> None:
    chunks = chunk_text("one two three four five", chunk_size=10, chunk_overlap=0)
    assert chunks == ["one two", "three four", "five"]


def test_no_chunk_is_longer_than_chunk_size() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    for chunk in chunk_text(text, chunk_size=100, chunk_overlap=20):
        assert len(chunk) <= 100


def test_words_are_never_cut_in_half() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    all_words = set(text.split())
    for chunk in chunk_text(text, chunk_size=100, chunk_overlap=20):
        for word in chunk.split():
            assert word in all_words  # a cut word like "wor" would not be in the text


def test_every_word_ends_up_in_some_chunk() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    words_in_chunks = set()
    for chunk in chunk_text(text, chunk_size=100, chunk_overlap=20):
        words_in_chunks.update(chunk.split())
    assert words_in_chunks == set(text.split())


def test_neighbouring_chunks_share_the_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    for i in range(1, len(chunks)):
        previous, current = chunks[i - 1], chunks[i]
        first_word_of_current = current.split()[0]
        assert first_word_of_current in previous.split()


def test_a_giant_word_is_cut_rather_than_looping_forever() -> None:
    chunks = chunk_text("a" * 25, chunk_size=10, chunk_overlap=3)
    assert "".join(chunks).count("a") >= 25
    for chunk in chunks:
        assert len(chunk) <= 10


def test_same_input_gives_same_chunks() -> None:
    text = " ".join(f"word{i}" for i in range(300))
    assert chunk_text(text, 120, 30) == chunk_text(text, 120, 30)


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150)],
)
def test_bad_settings_are_refused(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=size, chunk_overlap=overlap)
