# Phase 3: The Evaluation Dataset (SQuAD)

> **Goal:** turn a famous public dataset into our own format: documents, questions, an answer key and correct answers.
> **Why:** an evaluation is only as good as its answer key. If the answer key is wrong, every score is wrong. So we start from data where humans already wrote the right answers.

---

## The simple version

A teacher can't grade an exam without an **answer sheet**. Our "exam" is a set of questions we'll ask the RAG system, and the answer sheet tells us:
1. **which paragraph** holds the answer, to grade the *search* (Recall, MRR, nDCG from Phase 2), and
2. **what the answer is**, to grade the *written answer* later (Phase 8).

Writing 200 questions and answers by hand would take days. **SQuAD** already did it. Stanford paid people to read Wikipedia paragraphs and write questions with exact answers. We download it and convert it to our format.

---

## What we built

```
backend/src/rag_eval/data/
├── schemas.py        ← the SHAPES of our data (Document, Query, Qrel, Reference, EvalDataset)
├── squad_loader.py   ← download SQuAD, check it, convert it, pick 200 questions
└── dataset_files.py  ← save to files / load from files, with fingerprints

backend/tests/
├── unit/test_squad_dataset.py          ← 18 tests using a tiny FAKE SQuAD (no internet)
└── integration/test_squad_download.py  ← 1 test using the REAL download

data/                                   (not in git: rebuilt with `make dataset`)
├── raw/squad-dev-v1.1.json             ← the original download (5 MB)
└── datasets/squad-dev-200q-seed42/
    ├── documents.jsonl   2,067 paragraphs  (what we search through)
    ├── queries.jsonl       200 questions
    ├── qrels.jsonl         200 answer-key lines (question → correct paragraph)
    ├── references.jsonl    200 correct answers
    └── manifest.json     where it came from + counts + fingerprints
```

**Run it:**
```bash
make dataset            # download (once) + build + save
make test               # 43 fast tests
make test-integration   # the slow test with the real download
```

---

## What the data looks like (real lines from our files)

```json
queries.jsonl     {"query_id": "56e7770037bdd419002c3fe1", "text": "How much does a Probationer earn, after 6 years of service?"}
qrels.jsonl       {"query_id": "56e7770037bdd419002c3fe1", "doc_id": "doc-005-048", "relevance": 1}
references.jsonl  {"query_id": "56e7770037bdd419002c3fe1", "answers": ["32,583", "£32,583"]}
```
Reading it: *"For this question, the correct paragraph is doc-005-048 (article 5, paragraph 48), and the correct answer is £32,583."*

Everything is joined by **IDs**. That's why Phase 2 was so strict about ID typos.

---

## The concepts

### 1. Schemas = a contract
`schemas.py` describes exactly what each piece of data looks like:
```python
class Qrel(BaseModel):
    query_id: str
    doc_id: str
    relevance: int = Field(default=1, ge=0)   # must be 0 or more
```
Pydantic checks every item automatically. And `EvalDataset` checks that **all parts fit together**:
- every answer-key line points to a real question **and** a real document,
- every question has a correct document **and** a reference answer,
- no ID is used twice.

If anything is broken, you get an error that names the exact problem, like `qrel points to unknown document: doc-999-000`.

### 2. A realistic search: 2,067 documents, not 200
We picked 200 questions, but we keep **all 2,067 paragraphs** as searchable documents. The right paragraph is hidden among ~2,000 others, many about the *same topic* (same Wikipedia article). That makes the search a real test.

If we only kept the 200 "correct" paragraphs, finding the right one would be far too easy, and the scores would look much better than reality.

### 3. Data cleaning: remove questions no one could answer
While exploring the data we found **37 questions whose text appears more than once**, asked about *different* paragraphs. For a question like "What is it?" no search system could know which paragraph is meant. Keeping those questions would punish the system for something impossible, so we drop them.

> 💡 **Lesson:** always **look at your data** before using it. We found the duplicates with a 10-line script, before writing any real code.

### 4. Reproducible = same seed, same questions
```python
random_generator = random.Random(seed)            # seed = 42
sample = random_generator.sample(usable_questions, 200)
```
A **seed** makes "random" repeatable: seed 42 picks the **same 200 questions every time**, on every computer. Why that matters: in Phase 6 we'll change something (e.g. chunk size) and compare scores. If the questions changed too, we couldn't tell whether the score moved because of our change or because of different questions.

(We also **sort** the questions before sampling, so the starting order is always the same.)

### 5. Fingerprints (SHA-256) = proof nothing changed
A **SHA-256 fingerprint** is a 64-character code computed from a file's bytes. Change one character in the file and the fingerprint changes completely.

We use fingerprints twice:
| Where | What it protects against |
|---|---|
| The download (`SQUAD_SHA256` in `squad_loader.py`) | A corrupted or changed download |
| Each saved file (`manifest.json`) | Someone editing a dataset file by hand, so old and new results secretly use different data |

### 6. Data versioning: the manifest
`manifest.json` is the dataset's **label**: name, source URL, source fingerprint, counts and file fingerprints. Later, every evaluation run will record which dataset it used (`squad-dev-200q-seed42`), so any score can be traced back to the exact data behind it.

The dataset files are **not stored in git** (`data/datasets/` is in `.gitignore`). They can be rebuilt exactly from the source + seed with `make dataset`, and the fingerprints prove the rebuild is identical.

### 7. Unit tests vs. integration tests
| | Unit tests | Integration tests |
|---|---|---|
| Data | Tiny **fake** SQuAD written in the test | The **real** 5 MB download |
| Needs internet? | No | Yes |
| Speed | Milliseconds | Seconds |
| Runs with | `make test` (always) | `make test-integration` (sometimes) |

The fake data is designed to contain each tricky case on purpose: a duplicate question ("What is it?" twice), duplicate answers ("1889" twice), and several paragraphs per article.

---

## ⚠️ A known weakness of SQuAD (good to understand)

Our very first sampled question is:
> "What is sometimes impossible to model?"

The people who wrote it were **looking at the paragraph**, so to them it was clear. Asked on its own, it's very vague. Many SQuAD questions are like this, so **retrieval scores on SQuAD are lower than in a real product**, where users ask complete questions.

That's fine for learning, because we care about **comparing** settings ("is chunk size 300 better than 500?"), not the absolute number. It's still worth knowing: a benchmark is never exactly the same as real users.

---

## Try these

1. Open `data/datasets/squad-dev-200q-seed42/queries.jsonl` in VS Code. Read 10 questions. How many are vague without their paragraph?
2. Build a second dataset: `cd backend && uv run python -m rag_eval.data.squad_loader --num-questions 50 --seed 7`. Look at its folder name and manifest.
3. Break it on purpose: edit one character in `queries.jsonl`, then load it:
   ```bash
   cd backend && uv run python -c "from pathlib import Path; from rag_eval.data.dataset_files import load_dataset; load_dataset(Path('../data/datasets/squad-dev-200q-seed42'))"
   ```
   You'll get "modified after the dataset was built". Fix it with `make dataset`.

---

## ✅ Phase 3 checklist
- [ ] I can explain what qrels and references are, with a real example.
- [ ] I know why we keep all 2,067 paragraphs, not just the 200 correct ones.
- [ ] I can explain what a seed is and why reproducibility matters for comparing experiments.
- [ ] I know what a SHA-256 fingerprint is used for here.
- [ ] `make dataset` and `make check` work on my machine.

**Next: Phase 4.** We start Postgres (with the pgvector add-on) and Redis in Docker and create database tables. That's where documents, their embeddings and evaluation results will live.
