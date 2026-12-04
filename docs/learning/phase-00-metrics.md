# Phase 0: The Metrics, by Hand

> **Goal:** compute every metric in this project with a pencil before any library computes it for us.
> **Why:** if you can calculate a number by hand, you can trust it and debug it. In Phase 2 these exact numbers become our unit tests: the code must reproduce them.

---

## 1. The mental model: a RAG system has two jobs

```
          ┌──────────────┐  top-K chunks  ┌──────────────┐
question ─►  RETRIEVER   ├────────────────►  GENERATOR   ├──► answer
          │ (search)     │                │  (LLM)       │
          └──────────────┘                └──────────────┘
           Measured with:                  Measured with:
           Recall@K, MRR, nDCG              Faithfulness, Answer Relevance
           (ir-measures)                    (Ragas)
```

Each job can fail independently, so each gets its own metrics:

- **The retriever** is a search engine. Search quality has been studied for decades in a field called **Information Retrieval (IR)**. That's where Recall@K, MRR and nDCG come from, and why the library is called `ir-measures`.
- **The generator** writes text. There's no single correct string to compare it to, so we ask *another* LLM to grade it. That is called **LLM-as-judge**, and it's what Ragas does.

---

## 2. Vocabulary you'll see everywhere

| Term | Meaning | Toy example |
|---|---|---|
| **Corpus** | All the documents we can search | D1 … D6 |
| **Query** | A question | Q1 |
| **Qrels** ("query relevance judgments") | The **answer key**: which documents are actually relevant for each query | Q1 → {D2} |
| **Run** | What *our system* returned for each query, in ranked order (with scores) | Q1 → [D5, D2, D1] |
| **Rank** | Position in the result list, starting at **1** | D2 is at rank 2 |
| **@K** | Only look at the top K results | @3 means the top 3 |

Every retrieval metric works the same way: **compare the run against the qrels.**

---

## 3. Our toy example (memorise this, the tests will use it)

**Qrels (the answer key):**
| Query | Relevant docs |
|---|---|
| Q1 | D2 |
| Q2 | D3, D4 |

**Run (what our system returned, top 3):**
| Query | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|
| Q1 | D5 ✗ | **D2 ✓** | D1 ✗ |
| Q2 | **D3 ✓** | D6 ✗ | D1 ✗ |

(Q2 never found D4.)

---

## 4. Recall@K: "Did we find the relevant stuff?"

$$\text{Recall@K} = \frac{\text{relevant docs in the top K}}{\text{total relevant docs}}$$

| Query | Recall@1 | Recall@3 |
|---|---|---|
| Q1 | 0 / 1 = **0.0** (rank 1 is D5) | 1 / 1 = **1.0** |
| Q2 | 1 / 2 = **0.5** | 1 / 2 = **0.5** (D4 missing) |
| **Mean** | **0.25** | **0.75** |

**Intuition:** Recall@K is the most important retrieval metric for RAG. If the right chunk isn't in the top K, **the LLM never sees it** and cannot answer correctly, however smart it is.

**Blind spot:** it ignores *order*. Finding D2 at rank 1 or rank 3 gives the same Recall@3.

---

## 5. MRR (Mean Reciprocal Rank): "How soon did we find the first good one?"

For each query, find the rank of the **first** relevant doc and take `1 / rank`. That is the **Reciprocal Rank (RR)**. Average RR over all queries to get **MRR**.

| Rank of first relevant | 1 | 2 | 3 | 4 | none |
|---|---|---|---|---|---|
| RR | 1.0 | 0.5 | 0.333 | 0.25 | 0 |

| Query | First relevant at | RR |
|---|---|---|
| Q1 | rank 2 (D2) | 1/2 = **0.5** |
| Q2 | rank 1 (D3) | 1/1 = **1.0** |
| **MRR** | | (0.5 + 1.0) / 2 = **0.75** |

**Intuition:** it rewards putting a correct result **at the very top**. It drops quickly: dropping from rank 1 to rank 2 halves the score.

**Blind spot:** it only cares about the *first* hit. Q2's missing D4 doesn't affect it at all.

> In `ir-measures` the measure is called `RR`. "MRR" is simply RR averaged over queries, which is what the library's aggregate gives you.

---

## 6. nDCG@K: "Is the whole ranking good?"

This one has more steps, but the idea is simple: **every relevant doc earns points, and the points shrink the further down the list it appears.** Then we compare against the best possible ranking.

**Step 1: DCG (Discounted Cumulative Gain)**

$$\text{DCG@K} = \sum_{\text{rank}=1}^{K} \frac{\text{relevance}}{\log_2(\text{rank}+1)}$$

The discount `1 / log2(rank + 1)` per position:

| Rank | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Discount | 1.000 | 0.631 | 0.500 | 0.431 |

**Step 2: IDCG (Ideal DCG).** This is the DCG of the *perfect* ranking: all relevant docs at the top.

**Step 3: nDCG = DCG / IDCG.** The result is always between 0 and 1, so queries with different numbers of relevant docs can be compared fairly.

**Q1** (relevant: D2, found at rank 2):
- DCG@3 = 1 × 0.631 = **0.6309**
- Ideal: D2 at rank 1 → IDCG@3 = 1 × 1.000 = **1.0**
- nDCG@3 = 0.6309 / 1.0 = **0.6309**

**Q2** (relevant: D3, D4; found D3 at rank 1 and missed D4):
- DCG@3 = 1 × 1.000 = **1.0**
- Ideal: D3 and D4 at ranks 1 and 2 → IDCG@3 = 1.000 + 0.631 = **1.6309**
- nDCG@3 = 1.0 / 1.6309 = **0.6131**

**Mean nDCG@3 = (0.6309 + 0.6131) / 2 = 0.6220**

**Intuition:** this is the most complete of the three. It cares about *how many* relevant docs you found **and** *where* they appear. It also supports **graded relevance** (for example 2 = perfect, 1 = partially useful): just plug the grade into the numerator. We use binary relevance (0 or 1) in this project, but now you know why nDCG exists.

---

## 7. Summary of the retrieval numbers (these become Phase 2 tests)

| Metric | Q1 | Q2 | Mean |
|---|---|---|---|
| Recall@1 | 0.0 | 0.5 | **0.25** |
| Recall@3 | 1.0 | 0.5 | **0.75** |
| RR / MRR | 0.5 | 1.0 | **0.75** |
| nDCG@3 | 0.6309 | 0.6131 | **0.6220** |

**Which metric tells you what:**
| Symptom | What you see |
|---|---|
| Right chunk never retrieved | Low **Recall@K** → fix chunking, embeddings, or raise K |
| Right chunk retrieved but buried | Recall OK, low **MRR / nDCG** → add a reranker |
| Everything good | All high → look at the generator instead |

---

## 8. Faithfulness: "Is every claim backed by the retrieved context?"

Now the generator. Ragas computes faithfulness like this:

1. An LLM **splits the answer into individual claims**.
2. For each claim, an LLM checks: **can this be inferred from the retrieved context?**
3. Faithfulness = supported claims / total claims.

**Toy example**

- **Question:** "When was the Eiffel Tower completed, and where is it?"
- **Retrieved context:** "The Eiffel Tower is in Paris. It was completed in 1889. It is 330 metres tall."
- **Generated answer:** "The Eiffel Tower, located in Paris, was completed in 1889 and was designed by Gustave Eiffel."

| # | Claim | In the context? |
|---|---|---|
| 1 | The Eiffel Tower is located in Paris | ✓ |
| 2 | It was completed in 1889 | ✓ |
| 3 | It was designed by Gustave Eiffel | ✗ (not in the context) |

**Faithfulness = 2 / 3 = 0.667**

> ⚠️ **The most important lesson in this file:** claim 3 is *true in the real world*, yet it lowers the score. **Faithfulness is not correctness.** It measures whether the model stuck to the evidence it was given. In production that matters a lot: a model that freely adds "facts" from memory will eventually add wrong ones, and you can't trace where they came from. Low faithfulness means hallucination risk.

---

## 9. Answer Relevance: "Does the answer actually address the question?"

An answer can be 100% faithful and still useless. For example, the answer "The Eiffel Tower is 330 metres tall." is fully supported by the context, but it doesn't answer *when* or *where*.

How Ragas computes it (`ResponseRelevancy`):
1. An LLM reads **only the answer** and generates a few questions that the answer would be a good reply to.
2. Each generated question is converted to an embedding (a vector of numbers that captures meaning).
3. Score = average **cosine similarity** between those questions and the original question.

| Answer | Questions the LLM would reverse-engineer | Relevance |
|---|---|---|
| "Completed in 1889, it's in Paris." | "When was the Eiffel Tower built and where is it?" | **High** (≈ original question) |
| "It is 330 metres tall." | "How tall is the Eiffel Tower?" | **Lower** (a different question) |

**Intuition:** if you can't recover the original question from the answer, the answer went off-topic. Evasive, vague or padded answers also score lower.

You **can't compute this exactly by hand**, because it depends on an LLM and on embeddings. That's fine: the point is to understand *what* it measures. In Phase 8 you'll hand-check a few real Ragas scores to see whether you agree with the judge.

---

## 10. Putting it together: the diagnosis table

This is the table the dashboard ultimately helps you fill in for each failing question:

| Retrieval (Recall@K) | Faithfulness | Answer Relevance | Diagnosis | Fix |
|---|---|---|---|---|
| Low | – | – | Search didn't find the evidence | Chunking, embeddings, K, hybrid search |
| High | Low | – | LLM ignored or embellished the evidence | Stricter prompt, lower temperature, better model |
| High | High | Low | Answer is grounded but off-target | Prompt: "answer the question directly" |
| High | High | High | 🎉 Working as intended | – |

---

## ✏️ Exercises (try them before opening the answers)

**Exercise 1.** Qrels: Q3 → {D1, D4}. Run: Q3 → [D2, D4, D1]. Compute Recall@1, Recall@3, RR and nDCG@3.

<details><summary>Answer</summary>

- Recall@1 = 0/2 = **0.0** · Recall@3 = 2/2 = **1.0**
- First relevant at rank 2 → RR = **0.5**
- DCG@3 = 0.631 (rank 2) + 0.500 (rank 3) = **1.1309**
- IDCG@3 = 1.000 + 0.631 = **1.6309**
- nDCG@3 = 1.1309 / 1.6309 = **0.6934**

Notice: perfect recall, but nDCG is only 0.69 because the relevant docs aren't at the top.
</details>

**Exercise 2.** Context: "Python was created by Guido van Rossum and first released in 1991."
Answer: "Python was created by Guido van Rossum in 1991. It is the most popular language in the world." What is the faithfulness?

<details><summary>Answer</summary>

The claims are: (1) created by Guido van Rossum ✓, (2) released in 1991 ✓, (3) most popular language in the world ✗. Faithfulness = **2/3 ≈ 0.667**. (Depending on how the judge splits claims, 1 and 2 might be merged into one, giving 1/2. This is one reason LLM-judge scores have some variance.)
</details>

**Exercise 3.** Your dashboard shows Recall@5 = 0.95, but faithfulness = 0.55. Where do you look first?

<details><summary>Answer</summary>

At the **generator**, not the retriever. The evidence is being found, but the LLM is adding things not in the context. Check the prompt (does it say "use only the provided context"?), the temperature, and open a few LangSmith traces to see the actual prompt and answer.
</details>

---

## ✅ Phase 0 checklist
- [ ] I can explain qrels vs. run in one sentence.
- [ ] I can compute Recall@K, RR and nDCG@K for a 3-result list by hand.
- [ ] I can explain why faithfulness is not the same as correctness.
- [ ] I can use the diagnosis table to decide whether a problem is in retrieval or generation.

**Next: Phase 1.** We set up the project skeleton (git, `uv`, config, linting, tests), the engineering foundation everything else stands on.
