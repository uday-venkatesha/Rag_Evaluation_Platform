"""
Tests for the dataset code (schemas.py, squad_loader.py, dataset_files.py).

These tests use a TINY fake SQuAD file written below, not the real download.
That keeps them fast, free, and working without internet.
(The real download is tested separately in tests/integration/.)
"""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from rag_eval.data.dataset_files import load_dataset, save_dataset
from rag_eval.data.schemas import Document, EvalDataset, Qrel, Query, Reference
from rag_eval.data.squad_loader import build_dataset, file_sha256
from rag_eval.evaluation.retrieval_metrics import compute_retrieval_metrics


def question(question_id: str, text: str, *answers: str) -> dict[str, Any]:
    """Make one SQuAD-style question. Example: question("q1", "Who?", "Guido")"""
    return {"id": question_id, "question": text, "answers": [{"text": a} for a in answers]}


def make_fake_squad() -> dict[str, Any]:
    """
    A tiny SQuAD-shaped example: 2 articles, 3 paragraphs, 6 questions.
    One question text ("What is it?") appears twice, so it is ambiguous and must be dropped.
    """
    eiffel_paragraph_0 = {
        "context": "The Eiffel Tower is in Paris. It was completed in 1889.",
        "qas": [
            question("q1", "When was the Eiffel Tower completed?", "1889", "1889", "in 1889"),
            question("q2", "What is it?", "a tower"),
        ],
    }
    eiffel_paragraph_1 = {
        "context": "The tower is 330 metres tall.",
        "qas": [question("q3", "How tall is the tower?", "330 metres")],
    }
    python_paragraph_0 = {
        "context": "Python was created by Guido van Rossum and released in 1991.",
        "qas": [
            question("q4", "Who created Python?", "Guido van Rossum"),
            question("q5", "When was Python released?", "1991"),
            question("q6", "What is it?", "a language"),
        ],
    }
    return {
        "version": "1.1",
        "data": [
            {"title": "Eiffel_Tower", "paragraphs": [eiffel_paragraph_0, eiffel_paragraph_1]},
            {"title": "Python", "paragraphs": [python_paragraph_0]},
        ],
    }


# ===========================================================================
# Building the dataset from SQuAD
# ===========================================================================


def test_every_paragraph_becomes_a_document() -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=2, seed=1)

    # All 3 paragraphs are searchable, even though we only picked 2 questions.
    assert len(dataset.documents) == 3
    assert dataset.documents[0].doc_id == "doc-000-000"
    assert dataset.documents[0].title == "Eiffel_Tower"
    assert dataset.documents[2].doc_id == "doc-001-000"  # article 1, paragraph 0


def test_each_question_points_to_its_own_paragraph() -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=4, seed=1)

    answer_key = dataset.qrels_as_dict()
    assert answer_key["q1"] == {"doc-000-000": 1}  # Eiffel paragraph 0
    assert answer_key["q3"] == {"doc-000-001": 1}  # Eiffel paragraph 1
    assert answer_key["q4"] == {"doc-001-000": 1}  # Python paragraph


def test_ambiguous_duplicate_questions_are_dropped() -> None:
    # 6 questions, but "What is it?" appears twice, so only 4 are usable.
    dataset = build_dataset(make_fake_squad(), num_questions=4, seed=1)

    query_ids = {query.query_id for query in dataset.queries}
    assert query_ids == {"q1", "q3", "q4", "q5"}

    with pytest.raises(ValueError, match="only 4 are usable"):
        build_dataset(make_fake_squad(), num_questions=5, seed=1)


def test_duplicate_answers_are_removed_but_different_ones_kept() -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=4, seed=1)

    answers = {ref.query_id: ref.answers for ref in dataset.references}
    assert answers["q1"] == ["1889", "in 1889"]  # "1889" was there twice


def test_same_seed_gives_same_questions() -> None:
    first = build_dataset(make_fake_squad(), num_questions=2, seed=7)
    second = build_dataset(make_fake_squad(), num_questions=2, seed=7)

    assert first == second  # identical, every time: this is "reproducible"


def test_different_seeds_can_give_different_questions() -> None:
    picks = set()
    for seed in range(10):
        dataset = build_dataset(make_fake_squad(), num_questions=2, seed=seed)
        picks.add(tuple(query.query_id for query in dataset.queries))

    assert len(picks) > 1


def test_dataset_name_records_size_and_seed() -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=3, seed=42)

    assert dataset.name == "squad-dev-3q-seed42"


def test_answer_key_works_with_the_phase2_metrics() -> None:
    # If our "search" returned exactly the right paragraph for every question,
    # every metric must be 1.0. This connects Phase 3 data to Phase 2 metrics.
    dataset = build_dataset(make_fake_squad(), num_questions=4, seed=1)
    answer_key = dataset.qrels_as_dict()

    perfect_run = {}
    for query_id, documents in answer_key.items():
        perfect_run[query_id] = list(documents)

    result = compute_retrieval_metrics(answer_key, perfect_run, k_values=[1])
    assert result.aggregate["recall@1"] == 1.0
    assert result.aggregate["mrr"] == 1.0


# ===========================================================================
# The EvalDataset checks that all parts fit together
# ===========================================================================


def small_valid_parts() -> dict[str, Any]:
    return {
        "name": "tiny",
        "documents": [Document(doc_id="d1", title="T", text="some text")],
        "queries": [Query(query_id="q1", text="a question?")],
        "qrels": [Qrel(query_id="q1", doc_id="d1")],
        "references": [Reference(query_id="q1", answers=["an answer"])],
    }


def test_valid_parts_make_a_dataset() -> None:
    EvalDataset(**small_valid_parts())  # should not raise any error


def test_error_when_answer_key_points_to_missing_document() -> None:
    parts = small_valid_parts()
    parts["qrels"] = [Qrel(query_id="q1", doc_id="does-not-exist")]

    with pytest.raises(ValidationError, match="unknown document"):
        EvalDataset(**parts)


def test_error_when_a_question_has_no_answer_key() -> None:
    parts = small_valid_parts()
    parts["qrels"] = []

    with pytest.raises(ValidationError, match="no relevant document"):
        EvalDataset(**parts)


def test_error_when_a_question_has_no_reference_answer() -> None:
    parts = small_valid_parts()
    parts["references"] = []

    with pytest.raises(ValidationError, match="no reference answer"):
        EvalDataset(**parts)


def test_error_when_a_document_id_is_used_twice() -> None:
    parts = small_valid_parts()
    parts["documents"] = parts["documents"] * 2

    with pytest.raises(ValidationError, match="duplicate doc_id"):
        EvalDataset(**parts)


# ===========================================================================
# Saving and loading files
# ===========================================================================


def test_save_then_load_gives_back_the_same_dataset(tmp_path: Path) -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=3, seed=1)

    save_dataset(dataset, tmp_path, source_url="http://example", source_sha256="abc")
    loaded = load_dataset(tmp_path)

    assert loaded == dataset


def test_manifest_describes_the_dataset(tmp_path: Path) -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=3, seed=1)

    save_dataset(dataset, tmp_path, source_url="http://example", source_sha256="abc")
    manifest = json.loads((tmp_path / "manifest.json").read_text())

    assert manifest["name"] == "squad-dev-3q-seed1"
    assert manifest["counts"] == {"documents": 3, "queries": 3, "qrels": 3, "references": 3}
    assert manifest["files_sha256"]["queries.jsonl"] == file_sha256(tmp_path / "queries.jsonl")


def test_saving_twice_gives_identical_files(tmp_path: Path) -> None:
    # Same input -> byte-for-byte identical files. Needed for reliable fingerprints.
    dataset = build_dataset(make_fake_squad(), num_questions=3, seed=1)
    save_dataset(dataset, tmp_path / "a", source_url="u", source_sha256="s")
    save_dataset(dataset, tmp_path / "b", source_url="u", source_sha256="s")

    for file_name in ["documents.jsonl", "queries.jsonl", "qrels.jsonl", "references.jsonl"]:
        assert file_sha256(tmp_path / "a" / file_name) == file_sha256(tmp_path / "b" / file_name)


def test_error_when_a_file_was_edited_by_hand(tmp_path: Path) -> None:
    dataset = build_dataset(make_fake_squad(), num_questions=3, seed=1)
    save_dataset(dataset, tmp_path, source_url="u", source_sha256="s")

    # Someone "fixes" a question by hand...
    queries_file = tmp_path / "queries.jsonl"
    queries_file.write_text(queries_file.read_text().replace("?", "??"))

    # ...and loading refuses, because the fingerprint no longer matches.
    with pytest.raises(ValueError, match="modified after the dataset was built"):
        load_dataset(tmp_path)


def test_error_when_dataset_folder_has_no_manifest(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="make dataset"):
        load_dataset(tmp_path)
