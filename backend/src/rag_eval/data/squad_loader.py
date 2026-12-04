"""
Build our evaluation dataset from SQuAD.

WHAT IS SQuAD?
--------------
SQuAD (Stanford Question Answering Dataset) is a famous public dataset.
People read Wikipedia paragraphs and wrote questions about them, together with
the exact answer. So for every question we already know:
    - which paragraph contains the answer  -> our answer key (qrels)
    - what the correct answer is           -> our reference answers
That means we get a trustworthy answer key for free.

We use the "dev v1.1" file: 48 articles, 2,067 paragraphs, 10,570 questions.

WHAT THIS FILE DOES
-------------------
1. download_squad():  download the file once, and check its fingerprint (SHA-256).
2. build_dataset():   turn it into our format (Documents, Queries, Qrels, References):
      - ALL 2,067 paragraphs become searchable documents (so the search is realistic:
        the right paragraph is hidden among ~2,000 others)
      - a RANDOM but REPEATABLE sample of questions is chosen (default 200)

HOW TO RUN
----------
    make dataset                     # 200 questions, seed 42
    cd backend && uv run python -m rag_eval.data.squad_loader --num-questions 50
"""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

from rag_eval.data.dataset_files import save_dataset
from rag_eval.data.schemas import Document, EvalDataset, Qrel, Query, Reference

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"

# The "fingerprint" of the exact file we expect. If even one byte of the download
# differs (corrupted, or changed by someone), the fingerprint will not match and we stop.
SQUAD_SHA256 = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"


# ---------------------------------------------------------------------------
# Step 1: Download (only once) and verify
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    """Compute the SHA-256 fingerprint of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_squad(raw_dir: Path) -> Path:
    """
    Download the SQuAD file into `raw_dir` (if it isn't there already) and verify it.
    Returns the path to the file.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    file_path = raw_dir / "squad-dev-v1.1.json"

    # Only download if we don't already have it. (Saves time, and works offline later.)
    if not file_path.exists():
        print(f"Downloading {SQUAD_URL} ...")
        urllib.request.urlretrieve(SQUAD_URL, file_path)

    # Always check the fingerprint, even for a file we downloaded before.
    actual = file_sha256(file_path)
    if actual != SQUAD_SHA256:
        raise ValueError(
            f"{file_path} has the wrong SHA-256 fingerprint.\n"
            f"  expected: {SQUAD_SHA256}\n  got:      {actual}\n"
            "Delete the file and run again to re-download it."
        )
    return file_path


# ---------------------------------------------------------------------------
# Step 2: Convert SQuAD into our format
# ---------------------------------------------------------------------------


def build_dataset(squad: dict[str, Any], num_questions: int = 200, seed: int = 42) -> EvalDataset:
    """
    Turn the raw SQuAD data into an EvalDataset.

    squad:          the parsed SQuAD JSON file
    num_questions:  how many questions to pick for the evaluation
    seed:           the random seed. The SAME seed always picks the SAME questions,
                    so results are comparable between runs ("reproducible").
    """
    documents = []
    all_questions = []  # every usable question, with the info we need about it

    # SQuAD's structure:  data -> articles -> paragraphs -> questions ("qas")
    for article_number, article in enumerate(squad["data"]):
        for paragraph_number, paragraph in enumerate(article["paragraphs"]):
            # Give each paragraph a stable id such as "doc-000-003".
            # (:03d means "write the number with 3 digits": 3 -> "003")
            doc_id = f"doc-{article_number:03d}-{paragraph_number:03d}"

            documents.append(
                Document(doc_id=doc_id, title=article["title"], text=paragraph["context"])
            )

            for question in paragraph["qas"]:
                all_questions.append(
                    {
                        "query_id": question["id"],
                        "text": question["question"].strip(),
                        "doc_id": doc_id,  # the paragraph this question was written about
                        "answers": [answer["text"] for answer in question["answers"]],
                    }
                )

    # --- Clean-up: drop ambiguous questions ---------------------------------
    # Some question texts appear more than once, about DIFFERENT paragraphs
    # (e.g. the same "What is the name of ...?" asked about two different topics).
    # No search system could know which paragraph is meant, so we remove them.
    times_seen: dict[str, int] = {}
    for question in all_questions:
        text = question["text"].lower()
        times_seen[text] = times_seen.get(text, 0) + 1

    usable_questions = []
    for question in all_questions:
        if times_seen[question["text"].lower()] == 1:
            usable_questions.append(question)

    if num_questions > len(usable_questions):
        raise ValueError(
            f"asked for {num_questions} questions, but only {len(usable_questions)} are usable"
        )

    # --- Pick a random sample, the same one every time for the same seed -------
    # We sort first so the starting order is always identical, then shuffle with a
    # private random generator that uses our seed.
    usable_questions.sort(key=lambda question: question["query_id"])
    random_generator = random.Random(seed)
    sample = random_generator.sample(usable_questions, num_questions)

    # --- Build the queries, answer key and reference answers ------------------
    queries = []
    qrels = []
    references = []
    for question in sample:
        queries.append(Query(query_id=question["query_id"], text=question["text"]))

        # The paragraph the question was written about is the one correct document.
        qrels.append(Qrel(query_id=question["query_id"], doc_id=question["doc_id"], relevance=1))

        # SQuAD has up to 3 human answers per question, often identical.
        # Keep each distinct answer once, in the original order.
        distinct_answers = []
        for answer in question["answers"]:
            if answer not in distinct_answers:
                distinct_answers.append(answer)
        references.append(Reference(query_id=question["query_id"], answers=distinct_answers))

    return EvalDataset(
        name=f"squad-dev-{num_questions}q-seed{seed}",
        documents=documents,
        queries=queries,
        qrels=qrels,
        references=references,
    )


# ---------------------------------------------------------------------------
# Command line: download + build + save
# ---------------------------------------------------------------------------


def main() -> None:
    # argparse reads options typed after the command, e.g. --num-questions 50
    parser = argparse.ArgumentParser(description="Build the SQuAD evaluation dataset.")
    parser.add_argument("--num-questions", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../data"),  # the repo's data/ folder, when run from backend/
        help="where to keep the raw download and the built datasets",
    )
    args = parser.parse_args()

    squad_file = download_squad(args.data_dir / "raw")
    squad = json.loads(squad_file.read_text(encoding="utf-8"))

    dataset = build_dataset(squad, num_questions=args.num_questions, seed=args.seed)

    output_dir = args.data_dir / "datasets" / dataset.name
    save_dataset(dataset, output_dir, source_url=SQUAD_URL, source_sha256=SQUAD_SHA256)

    print(f"Saved dataset '{dataset.name}' to {output_dir}")
    print(f"  documents:  {len(dataset.documents)}")
    print(f"  questions:  {len(dataset.queries)}")
    print(f"  qrels:      {len(dataset.qrels)}")
    print(f"  references: {len(dataset.references)}")


if __name__ == "__main__":
    main()
