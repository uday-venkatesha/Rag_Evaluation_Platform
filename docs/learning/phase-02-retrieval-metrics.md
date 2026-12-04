# Phase 2: Retrieval Metrics with `ir-measures`

> **Goal:** have code compute Recall@K, MRR and nDCG@K, and **prove** it's correct by matching the numbers we worked out by hand in Phase 0.
> **Why before any RAG?** On a 2-question toy example we *know* the right answers. On 200 real questions we wouldn't. So we confirm the measuring tool on simple data first, then trust it on hard data.

Analogy: before weighing gold, you put a known 1 kg weight on the scale to check it reads 1 kg.

---

## What we built

```
backend/
├── src/rag_eval/evaluation/
│   ├── __init__.py
│   └── retrieval_metrics.py      ← NEW: our wrapper around ir-measures
└── tests/unit/
    └── test_retrieval_metrics.py ← NEW: 17 tests (Phase 0 numbers + edge cases)
```
Plus one new dependency, `ir-measures` (added with `uv add ir-measures`, which updated `pyproject.toml` and `uv.lock`).

---

## How to use it

```python
from rag_eval.evaluation.retrieval_metrics import compute_retrieval_metrics

qrels = {"Q1": {"D2": 1}, "Q2": {"D3": 1, "D4": 1}}      # the answer key
run   = {"Q1": ["D5", "D2", "D1"], "Q2": ["D3", "D6", "D1"]}  # what our system returned, best first

result = compute_retrieval_metrics(qrels, run, k_values=[1, 3])

result.aggregate
# {'recall@1': 0.25, 'recall@3': 0.75, 'mrr': 0.75, 'ndcg@1': 0.5, 'ndcg@3': 0.622}

result.per_query["Q1"]
# {'recall@1': 0.0, 'recall@3': 1.0, 'mrr': 0.5, 'ndcg@1': 0.0, 'ndcg@3': 0.6309}
```
Those are exactly the numbers from `phase-00-metrics.md`. ✅

Try it yourself:
```bash
cd backend && uv run python
>>> from rag_eval.evaluation.retrieval_metrics import compute_retrieval_metrics
>>> compute_retrieval_metrics({"Q": {"A": 1}}, {"Q": ["X", "A"]}).aggregate
```

---

## Concept 1: Why a "wrapper" instead of calling the library directly?

A **wrapper** is our own small function that sits between the app and the library:

```
dashboard / API / runner  ──►  compute_retrieval_metrics()  ──►  ir_measures
     (our code)                   (our wrapper)                  (someone else's code)
```

Three reasons this is standard practice in production code:

| Reason | Without the wrapper | With the wrapper |
|---|---|---|
| **Simpler inputs** | Every caller builds `ScoredDoc("Q1", "D5", 3.0)` objects and invents scores | Callers pass a plain ranked list: `["D5", "D2", "D1"]` |
| **Stable names** | The database stores the library's spelling (`R@5`, `RR`, `nDCG@10`), and a library update could change it | We always store `recall@5`, `mrr`, `ndcg@10` |
| **Replaceable** | Switching libraries means editing code everywhere | Only this one file changes |

---

## Concept 2: Probe the library before trusting it

Before writing the wrapper I ran small experiments on `ir-measures` (a "probe"). It found three surprises, and each is now handled by the wrapper and checked by a test:

### Surprise 1: unknown query IDs are silently ignored
If the run contains `"q1"` (lowercase) but the answer key has `"Q1"`, the library just skips it with no error. In a real project, one ID typo could quietly change your scores, and nobody would notice.
➡️ **Our fix:** raise an error: `run has query ids that are not in qrels (id mismatch?)`.

### Surprise 2: ranking comes from scores, and ties are broken alphabetically
The library doesn't look at list order. It sorts by score, and when two docs have the **same** score it orders them by **doc ID**, not by what your system intended.
➡️ **Our fix:** callers pass a ranked list, and we assign strictly decreasing scores (3, 2, 1…), so the evaluated order is *exactly* the list order.

### Surprise 3: duplicates make numbers meaningless
In RAG we retrieve *chunks* (pieces of documents), and two chunks can come from the same document. If `D2` appears twice in a ranking, the metrics become nonsense.
➡️ **Our fix:** reject duplicates with a clear message. In Phase 6 the retriever will merge chunks into documents *before* evaluation.

> 💡 **Lesson:** never assume a library behaves the way you think. Test it on tiny inputs where you know the answer. This habit saves days of debugging later.

---

## Concept 3: "Fail loudly" vs. "fail silently"

Look at `_validate()` in `retrieval_metrics.py`. It raises errors for:
- an empty answer key,
- a question with **no** relevant documents (Recall = found / 0 is undefined),
- unknown query IDs,
- duplicate doc IDs,
- K values that are 0 or negative.

**Why so strict?** A wrong number that *looks* plausible (say, MRR = 0.71 instead of 0.64) is the most dangerous bug in an evaluation system. People make decisions based on it. A crash with a clear message is annoying for 2 minutes. A silently wrong metric can mislead a team for months.

There's one case where we deliberately **don't** fail: a question where the system returned **nothing** scores **0**. It isn't skipped, because skipping it would make the system look better than it is.

---

## Concept 4: The tests, and why they're written this way

`test_retrieval_metrics.py` has 3 groups:

| Group | Example | Purpose |
|---|---|---|
| **Hand-calculated numbers** | Phase 0 toy: MRR = 0.75, nDCG@3 = 0.6220; Exercise 1: nDCG@3 = 0.6934 | Proves the math is right |
| **Behaviour that teaches** | "Order matters for MRR/nDCG but not Recall"; "graded relevance: nDCG = 0.8597"; "relevance 0 doesn't count" | Documents *how the metrics behave*: the tests double as a lesson |
| **Guard rails** | ID typo, duplicates, bad K → `ValueError` | Proves the wrapper refuses bad input |

Notice the `pytest.approx(..., abs=1e-4)`. Decimals in computers aren't exact (`0.1 + 0.2 = 0.30000000000000004`), so we compare to 4 decimal places, like our hand calculations.

`@pytest.mark.parametrize` runs one test function with 6 different inputs, which is cleaner than writing 6 near-identical functions.

---

## Try these experiments

1. **Break the math on purpose.** In `retrieval_metrics.py`, change `float(len(ranked) - position)` to `float(position)` (which reverses the ranking). Run `make test`. Which tests fail, and why? Then undo it (`git checkout backend/src`).
2. **Your own example.** Make up a 3-question example, compute Recall@3 and MRR on paper, then check with the Python snippet above.
3. **Graded relevance.** In the REPL: `compute_retrieval_metrics({"Q": {"A": 2, "B": 1}}, {"Q": ["A", "B"]}).aggregate`. Compare nDCG with the `["B", "A"]` version (0.8597). Why is it higher?

---

## ✅ Phase 2 checklist
- [ ] I can explain what a wrapper is and give two reasons to use one.
- [ ] I know the three surprises we found in `ir-measures` and how we handle each.
- [ ] I understand why a missing answer scores 0 instead of being skipped.
- [ ] `make check` passes (25 tests).

**Next: Phase 3.** We download a real dataset (SQuAD) and turn it into the same shape we used here: a corpus, questions, and an answer key (qrels), plus the correct answers for later.
