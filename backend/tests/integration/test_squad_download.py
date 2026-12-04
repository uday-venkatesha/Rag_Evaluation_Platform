"""
Integration test: downloads the REAL SQuAD file from the internet (about 5 MB).

It is marked `integration`, so the normal `make test` skips it.
Run it with:   make test-integration
"""

import json
from pathlib import Path

import pytest

from rag_eval.data.squad_loader import build_dataset, download_squad


@pytest.mark.integration
def test_real_squad_download_and_build(tmp_path: Path) -> None:
    squad_file = download_squad(tmp_path)  # also checks the SHA-256 fingerprint
    squad = json.loads(squad_file.read_text(encoding="utf-8"))

    dataset = build_dataset(squad, num_questions=200, seed=42)

    assert len(dataset.documents) == 2067  # every paragraph of SQuAD dev v1.1
    assert len(dataset.queries) == 200
    assert len(dataset.qrels) == 200
    assert dataset.name == "squad-dev-200q-seed42"
