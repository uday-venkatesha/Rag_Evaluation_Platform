# Phase 6: The Retriever and Our First Real Evaluation 🎯

> **Goal:** search for all 200 questions, score the results with Recall@K, MRR and nDCG, and use the numbers to make a decision.
> **Why:** this is what the whole project is about: **evaluation-driven development**. Change one thing, measure, keep it only if the numbers improve.

---

## The simple version

```
200 questions ──search──> top 10 documents each ──compare with answer key──> Recall@K, MRR, nDCG
                 (the "run")                     (qrels, from Phase 3)       (Phase 2 code)
```

We compared **two kinds of search** and **four chunk sizes**. Result: small chunks (200 characters) with vector search did best, so 200 is now the default.

---

## What we built

```
backend/src/rag_eval/
├── rag/retriever.py              ← VectorRetriever: semantic search, chunks merged into documents
├── rag/bm25.py                   ← BM25Retriever: classic keyword search (our baseline)
└── evaluation/retrieval_eval.py  ← the evaluation command: search → score → report → save
data/results/                     ← one JSON file per experiment (git-ignored)
```

New commands:
```bash
make eval-retrieval                                  # vector search, default chunks (200/20)
make eval-retrieval CHUNK_SIZE=500 CHUNK_OVERLAP=50  # another collection (ingest it first)
make eval-retrieval RETRIEVER=bm25                   # keyword baseline (free, 0.6 seconds)
make results                                         # compare all experiments
```

---

## Concept 1: From chunks back to documents

We search **chunks**, but the answer key lists **documents**. One document can show up several times (once per matching chunk). So each document is scored by its **best** chunk, and duplicates are removed. Postgres does it in one query:

```sql
SELECT doc_id, MIN(embedding <=> :question) AS best_distance   -- <=> = cosine distance
FROM chunks WHERE collection_id = :collection
GROUP BY doc_id                    -- one row per document
ORDER BY best_distance, doc_id     -- best first; ties broken by doc_id (repeatable!)
LIMIT 10
```
Without merging, one document could take 3 of the top-10 places and push the right answer out. The metrics would be wrong, and we'd never notice.

The retriever also refuses to run when something is off, with a helpful message:
- the collection doesn't exist → "run `make ingest`",
- some chunks have no embedding,
- the question would be embedded with a **different model** than the chunks (their numbers would be in different "languages").

---

## Concept 2: Baselines (BM25)

"Recall@5 = 0.92" means nothing on its own. A **baseline** is a simple, well-known method to compare against. If the fancy method can't beat it, the fancy method isn't worth its cost.

**BM25** is the classic keyword search (Elasticsearch's default). For each question word found in a document it adds points:
1. **Rare words count more** ("Beyoncé" ≫ "the"),
2. **repeats help, with diminishing returns** (the 10th "Paris" adds little),
3. **long documents are penalised a bit** (they contain many words just by being long).

It costs nothing (no OpenAI, no database) and ran in 0.6 seconds. Its weakness: it only matches **the same words**. "car" ≠ "automobile".

---

## Concept 3: The results

| Experiment | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | Missed (not in top 10) |
|---|---|---|---|---|---|---|
| **vector, chunks 200** | **0.775** | **0.945** | **0.970** | **0.854** | **0.883** | **6** |
| BM25 (keywords) | 0.750 | 0.915 | 0.940 | 0.826 | 0.854 | 12 |
| vector, chunks 500 | 0.740 | 0.920 | 0.940 | 0.818 | 0.848 | 12 |
| vector, chunks 1000 | 0.690 | 0.880 | 0.930 | 0.776 | 0.813 | 14 |
| vector, whole paragraphs | 0.665 | 0.880 | 0.930 | 0.759 | 0.801 | 14 |

Cost: about $0.007 to ingest each chunk size, and $0.00005 to embed the 200 questions per evaluation.

### What we learn
1. **Smaller chunks → better retrieval, here.** Each chunk's embedding is "sharper" (about one idea), so it matches a specific question better. Whole paragraphs were worst.
2. **The free baseline was hard to beat.** BM25 beat vector search at 500 characters! Why? SQuAD questions were written by people *looking at the paragraph*, so they reuse its exact words, which is BM25's favourite situation. Real users' questions usually use different words, and there vector search tends to win. **Always measure on data like your real use case.**

---

## Concept 4: Is the difference real, or luck?

With only 200 questions, small differences can be chance. So we compared experiments **question by question**: for how many questions did the MRR go up, and for how many did it go down?

| From → to | Better | Worse | Same | Verdict |
|---|---|---|---|---|
| chunks 500 → chunks 200 | 33 | 16 | 151 | real improvement (about 2:1) |
| whole paragraphs → chunks 200 | 49 | 15 | 136 | clearly real |
| BM25 → vector chunks 200 | 38 | 31 | 131 | **basically a tie** |
| BM25 → vector chunks 500 | 33 | 30 | 137 | a tie |

If two methods were truly equal, "better" and "worse" would be about the same. 33 vs 16 is convincing. 38 vs 31 isn't.

**Another hint in that table:** BM25 and vector search get *different* questions right (30+ each way). Combining them ("hybrid search") would probably beat both. That's a stretch goal.

> **Rule of thumb:** a difference in the 2nd decimal place (0.826 vs 0.818) on 200 questions is usually noise. Look at per-question wins/losses before believing it.

---

## Concept 5: Reading the misses

The report prints questions whose correct document wasn't found at all. This is where you actually learn things:

```
- In the range between 1980 and 1990, what did demand for grow?       (BM25 and vector both missed)
- Who came up with the theory of relativity?
      correct: doc-047-026   got: doc-047-027, doc-047-000, ...
```
- The first question is **broken**. The paragraph says "demand for *a Scottish Parliament* grew", and the question lost exactly those words, which are also the answer. Real datasets contain mistakes, and no retriever can fix that.
- The second found the **right article** (047, "Force") but the neighbouring paragraph, which discusses general relativity without naming Einstein. A near miss: right topic, wrong paragraph. (In other cases, a neighbouring paragraph really does contain the answer too, but SQuAD counts only one paragraph as correct. Then our metrics are **stricter than reality**.)

**Never trust a metric you haven't looked behind.**

---

## Concept 6: Decision, with a caveat

We changed the default to **chunk size 200, overlap 20** because the numbers said so. But this was measured for **retrieval only**. Smaller chunks give the LLM less surrounding context when it writes answers, and that could hurt answer quality. Phases 7–9 measure the **whole pipeline**, and the decision may change. Measuring one stage at a time and then end-to-end is how real teams work.

---

## Try these
```bash
make results                                    # the comparison table
make eval-retrieval RETRIEVER=bm25              # free
make ingest CHUNK_SIZE=100 CHUNK_OVERLAP=10     # ~$0.008: does even smaller keep winning?
make eval-retrieval CHUNK_SIZE=100 CHUNK_OVERLAP=10
```
Then open the newest file in `data/results/` and look at `missed`.

## ✅ Phase 6 checklist
- [ ] I can explain why chunk results must be merged into documents before scoring.
- [ ] I know what a baseline is, and how BM25 scores documents.
- [ ] I can read the results table and say which setup won.
- [ ] I know why 0.826 vs 0.818 on 200 questions isn't a real difference.
- [ ] I looked at some missed questions and understood why they were missed.

**Next: Phase 7.** Generation: give the retrieved chunks to GPT to write an answer, and trace every step in LangSmith (free account needed).
