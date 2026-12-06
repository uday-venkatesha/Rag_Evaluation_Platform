# Phase 8: Judging the Answers with Ragas ⚖️

> **Goal:** score the AI's *answers*: are they supported by the context (faithfulness), and do they address the question (answer relevancy)?
> **Why:** search can be perfect and the answer can still be made up. Phase 6 measured the search. This phase measures what the user actually reads.

---

## The simple version

```
question ──RAG pipeline──> answer + the 5 chunks it read
                                    │
                                    ▼
                    a SECOND LLM, the "judge" (Ragas)
                    ├── faithfulness:     is every claim backed by the chunks?
                    └── answer relevancy: does it answer THIS question?
```
There's no answer key for "is this sentence supported?", so we let another LLM judge. This is called **LLM-as-judge**. It's cheap and fast, but **it makes mistakes too**, and this phase shows you some.

---

## What we built

```
backend/src/rag_eval/
├── evaluation/generation_metrics.py   ← the judge: Ragas + refusal handling + cost counting
└── evaluation/generation_eval.py      ← the command: answer → judge → report → save
data/results/generation/               ← one JSON file per run (git-ignored)
```

```bash
make eval-generation                                  # 20 questions, about $0.01
make eval-generation N=5                              # fewer, while experimenting
make eval-generation CHUNK_SIZE=500 CHUNK_OVERLAP=50  # another chunk size
```

---

## Concept 1: How the two metrics work

**Faithfulness** (did it make things up?)
1. The judge splits the answer into small claims: *"ARPANET became operational in 1969"* and *"SITA became operational in 1969"*.
2. For each claim it votes: does the context support it? 1 = yes, 0 = no.
3. Score = yes votes / all claims, so 1 of 2 supported gives 0.5.

**Answer relevancy** (did it answer the question?)
1. The judge reads **only the answer** and guesses the question behind it, 3 times.
2. We compare the guessed questions with the real one (embeddings, cosine similarity, like Phase 6).
3. Score = average similarity. An answer the judge calls "noncommittal" (vague) scores **0**.

**Why both?** Our first experiment, with one question and three made-up answers:

| Answer | Faithfulness | Relevancy |
|---|---|---|
| "£32,583 after 6 years" (true) | 1.0 | 0.87 |
| "£50,000 and a free car" (invented) | **0.0** | **0.87** ← relevancy doesn't check truth! |
| "I don't know…" | 0.0 | 0.0 |

A confident lie is perfectly *relevant*. Only faithfulness catches it.

---

## Concept 2: Refusals are counted separately

The last row is unfair: an honest "I don't know" isn't a hallucination. So we **don't send refusals to the judge** (that's free, too), and report a separate number: the **refusal rate**. Faithfulness and relevancy are averaged over *answered* questions only.

Why it matters: a system that refuses everything would otherwise get a perfect "no hallucinations" score. Always look at the refusal rate **next to** faithfulness.

We also added a free check, **"contains gold answer"**: SQuAD tells us the right answer ("32,583"), and we check whether the AI's answer contains it (ignoring capitals, punctuation and £). It needs no LLM and gives us a sanity check on the judge.

---

## Concept 3: Our results (20 questions)

| Chunks | Refusal rate | Faithfulness | Relevancy | Contains gold | Cost |
|---|---|---|---|---|---|
| 200 / 20 | 20% (4) | 0.91 | 0.77 | 0.80 | $0.012 |
| 500 / 50 | 15% (3) | 0.88 | 0.79 | 0.85 | $0.014 |

Notice that **the judge costs about 10× more than answering** (about 5 judge calls per answer). Evaluation isn't free, which is why we use 20 questions while developing.

### Why did it refuse? We checked all 4 refusals with 200-character chunks
In **all 4**, the right *document* was found. But the AI only reads 5 small *pieces*:

| Question | Answer piece among the 5 chunks? | Kind of problem |
|---|---|---|
| What did Sasse proclaim Luther to be? | ❌ no | **retrieval**: the pieces were too small |
| Was the LM test on Apollo 5 a success? | ❌ no | **retrieval**: the pieces were too small |
| Where is corporal punishment no longer practiced? | ✅ yes ("…have now **banned** it") | **generation**: GPT was too cautious |
| What would create a conflict between X and C…? | ✅ yes | **generation**: oddly worded question, GPT gave up |

**This answers the open question from Phase 6.** Small chunks won the *search* test, but they can starve the LLM of context. With 500-character chunks the Apollo question was answered correctly. Measuring one stage at a time **and** end-to-end matters.

> ⚠️ **But careful:** on 20 questions, 20% vs 15% is **one question**. It points in a direction; it doesn't prove it. Phase 9 runs the full set so we can decide properly.

---

## Concept 4: Hand-checking the judge (don't trust it blindly)

We read the judge's actual reasoning in LangSmith (every judge call is traced) and checked it ourselves:

**1. "How much does a Probationer earn, after 6 years?"**
Answer "£32,583 after 6 years" got **faithfulness 0.0**. The judge said the context mentions "£20,427 for a Probationer, **up to £32,583 after 6 years** teaching", so after 6 years you're not a probationer anymore.
→ **The judge is technically right.** The *question* has a hidden mistake, and the AI copied it. A human grader would probably accept the answer, but the judge spotted something real.

**2. "What is sometimes impossible to model?"**
Answer: "…it is sometimes impossible to model forces as being due to gradient of potentials."
- Faithfulness: **0.5 in one run, 1.0 in the next, for exactly the same answer and context.** In the first run the judge invented the claim "Certain physical scenarios exist" and then voted it unsupported.
- Relevancy: **0.0**, because the judge called the answer "noncommittal" (probably because of the word "sometimes", which was in the question!).

→ **The judge was wrong both times, and it's not even consistent.** Even at temperature 0, the LLM can split claims differently each run.

**3. "When did ARPANET and SITA become operational?"** (500 chunks)
Answer: "ARPANET and SITA became operational in 1969." The judge said 1 of 2 claims was supported, because the context says "SITA **HLN**", not "SITA".
→ **Too strict.** A human would accept it.

**Also correct:** "In early 1961, direct ascent was the **primary mission focus**" got 0.5. The context only says it was "generally the mode **in favor**". The AI copied the question's wording and overstated the context. That's a fair catch.

### Lessons
- The judge's average (0.91) is **useful for comparing runs**. Individual scores are **noisy**: read them, don't worship them.
- Judges are often **stricter than humans** on wording.
- Always keep a way to **see the reasoning** (for us, LangSmith traces). A score without a reason can't be debugged.
- In production, teams check their judge against a small set of **human-graded** answers before trusting it.

---

## Concept 5: Small engineering details worth knowing

- **Cost counting:** Ragas hides the token counts, so we put a thin counting layer around the OpenAI client (`UsageCounter`). Every run reports what the judge cost.
- **Async:** Ragas uses `async` code (it can wait for many OpenAI replies at once). We hide that behind a normal function, `score_many()`.
- **Privacy:** Ragas sends anonymous usage statistics by default. We switch it off (`RAGAS_DO_NOT_TRACK`).
- **Library versions change:** Ragas 0.4 has a new API (`ragas.metrics.collections`). Most tutorials online show the old one. Check the version you actually have installed.

---

## Try these
```bash
make eval-generation N=5
```
Then open LangSmith, find a `judge` trace, and read the `ChatOpenAI` steps: the claims the judge found, and how it voted on each. Do you agree?

## ✅ Phase 8 checklist
- [ ] I can explain faithfulness (split into claims, check each) and answer relevancy (guess the question back).
- [ ] I know why a hallucinated answer can still score high on relevancy.
- [ ] I know why refusals are counted separately.
- [ ] I can tell a retrieval failure from a generation failure by looking at the chunks.
- [ ] I've seen the judge be wrong, and I know not to trust single scores blindly.

**Next: Phase 9.** The evaluation runner: one config file runs retrieval *and* generation metrics on the full dataset, saves everything to the database, and lets us compare runs properly.
