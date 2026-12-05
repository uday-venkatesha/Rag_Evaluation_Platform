"""Tests for the BM25 keyword-search baseline."""

from rag_eval.data.schemas import Document
from rag_eval.rag.bm25 import BM25Retriever, tokenize


def doc(doc_id: str, text: str) -> Document:
    return Document(doc_id=doc_id, title="", text=text)


def test_tokenize_lowercases_and_drops_punctuation() -> None:
    assert tokenize("Who won in 1999?") == ["who", "won", "in", "1999"]


def test_document_with_the_question_words_ranks_first() -> None:
    retriever = BM25Retriever(
        [
            doc("d1", "The Eiffel Tower is in Paris."),
            doc("d2", "Pizza was invented in Naples."),
            doc("d3", "The Colosseum is in Rome."),
        ]
    )
    assert retriever.retrieve("Where is the Eiffel Tower?", top_k=3)[0] == "d1"


def test_rare_words_count_more_than_common_words() -> None:
    # "the" is in every document, "beyonce" in only one.
    retriever = BM25Retriever(
        [
            doc("d1", "the the the the cat"),
            doc("d2", "the beyonce song"),
            doc("d3", "the dog"),
        ]
    )
    assert retriever.retrieve("the beyonce", top_k=1) == ["d2"]


def test_documents_sharing_no_words_are_not_returned() -> None:
    retriever = BM25Retriever([doc("d1", "cats and dogs"), doc("d2", "red cars")])
    assert retriever.retrieve("pizza", top_k=5) == []


def test_short_document_beats_long_one_for_the_same_match() -> None:
    padding = " ".join(f"filler{i}" for i in range(50))
    retriever = BM25Retriever([doc("long", "volcano " + padding), doc("short", "volcano erupts")])
    assert retriever.retrieve("volcano", top_k=2) == ["short", "long"]


def test_ties_are_broken_by_doc_id() -> None:
    retriever = BM25Retriever([doc("b", "apple"), doc("a", "apple"), doc("c", "pear")])
    assert retriever.retrieve("apple", top_k=2) == ["a", "b"]


def test_top_k_limits_the_results() -> None:
    retriever = BM25Retriever([doc(f"d{i}", "apple") for i in range(10)])
    assert len(retriever.retrieve("apple", top_k=3)) == 3
