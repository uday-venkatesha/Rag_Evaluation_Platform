"""
Save and load evaluation datasets as files.

WHAT THIS FILE DOES
-------------------
A dataset is saved as a folder with 5 files:

    data/datasets/squad-dev-200q-seed42/
        documents.jsonl    one document per line
        queries.jsonl      one question per line
        qrels.jsonl        one answer-key line per line
        references.jsonl   one set of correct answers per line
        manifest.json      a "label" describing the dataset (see below)

"JSONL" = JSON Lines: each line is one complete JSON object. It's easy to read,
easy to append to, and you can open it in any text editor.

THE MANIFEST
------------
manifest.json records WHERE the data came from (source URL + fingerprint),
HOW MANY items there are, and a FINGERPRINT (SHA-256) of every file.
When we load the dataset, we re-check the fingerprints. If someone edited a file
by hand, we notice. This is "data versioning": every evaluation result can be
traced back to the exact data it was computed on.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from rag_eval.data.schemas import Document, EvalDataset, Qrel, Query, Reference

# The four data files, and which class each line in them is.
DATA_FILES: dict[str, type[BaseModel]] = {
    "documents.jsonl": Document,
    "queries.jsonl": Query,
    "qrels.jsonl": Qrel,
    "references.jsonl": Reference,
}


def _write_jsonl(path: Path, items: list[BaseModel]) -> None:
    """Write a list of items to a file, one JSON object per line."""
    lines = []
    for item in items:
        lines.append(item.model_dump_json())  # turn the object into a JSON string
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    """The SHA-256 fingerprint of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_dataset(
    dataset: EvalDataset, output_dir: Path, source_url: str, source_sha256: str
) -> None:
    """Save the dataset as JSONL files plus a manifest.json, in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_jsonl(output_dir / "documents.jsonl", list(dataset.documents))
    _write_jsonl(output_dir / "queries.jsonl", list(dataset.queries))
    _write_jsonl(output_dir / "qrels.jsonl", list(dataset.qrels))
    _write_jsonl(output_dir / "references.jsonl", list(dataset.references))

    # Fingerprint each file we just wrote.
    file_fingerprints = {}
    for file_name in DATA_FILES:
        file_fingerprints[file_name] = _sha256(output_dir / file_name)

    manifest = {
        "name": dataset.name,
        "source_url": source_url,
        "source_sha256": source_sha256,
        "counts": {
            "documents": len(dataset.documents),
            "queries": len(dataset.queries),
            "qrels": len(dataset.qrels),
            "references": len(dataset.references),
        },
        "files_sha256": file_fingerprints,
    }
    # indent=2 makes the JSON readable for humans.
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_dataset(dataset_dir: Path) -> EvalDataset:
    """
    Load a dataset folder back into an EvalDataset.

    Checks the file fingerprints against manifest.json first, and the EvalDataset
    class then checks that all the parts fit together.
    """
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"no manifest.json in {dataset_dir}. Run `make dataset` first.")
    manifest = json.loads(manifest_path.read_text())

    # Step 1: make sure no file was changed since it was saved.
    for file_name, expected_fingerprint in manifest["files_sha256"].items():
        actual_fingerprint = _sha256(dataset_dir / file_name)
        if actual_fingerprint != expected_fingerprint:
            raise ValueError(
                f"{dataset_dir / file_name} was modified after the dataset was built "
                "(its fingerprint does not match manifest.json). Rebuild it with `make dataset`."
            )

    # Step 2: read every line of every file back into objects.
    loaded: dict[str, list[Any]] = {}
    for file_name, item_class in DATA_FILES.items():
        items = []
        for line in (dataset_dir / file_name).read_text(encoding="utf-8").splitlines():
            if line.strip():  # skip empty lines
                items.append(item_class.model_validate_json(line))
        loaded[file_name] = items

    # Step 3: build the dataset (this also runs all the "is it connected?" checks).
    return EvalDataset(
        name=manifest["name"],
        documents=loaded["documents.jsonl"],
        queries=loaded["queries.jsonl"],
        qrels=loaded["qrels.jsonl"],
        references=loaded["references.jsonl"],
    )
