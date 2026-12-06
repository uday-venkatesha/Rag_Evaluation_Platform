# Phase 9: The Evaluation Runner (experiments as data) 🏭

> **Goal:** one config file in, one complete evaluation run out, with all 5 metrics, saved in the database, comparable with any other run.
> **Why:** until now, search scores (Phase 6) and answer scores (Phase 8) came from separate commands and landed in loose JSON files. A real team needs every number tied to the **exact settings** that produced it, stored safely, and easy to compare.

---

## The simple version

```
configs/baseline.yaml ──make eval──> 1 row in eval_runs      (settings + averages + cost + status)
                                     200 rows in eval_results (answer, chunks, all scores, per question)

make runs                ──> table of all runs
make compare A=.. B=..   ──> averages side by side + "better on N / worse on M questions"
```

---

## What we built

```
configs/
├── baseline.yaml       ← 200-character chunks (Phase 6 winner for search)
├── chunks-500.yaml     ← the SAME, only the chunk size changed
└── smoke.yaml          ← 5 questions, a quick "does it all work?" check (~$0.004)
backend/src/rag_eval/evaluation/
├── run_config.py       ← what a config may contain (typos are errors!)
└── runner.py           ← create → answer → judge → score → finish; list; compare
backend/alembic/versions/..._add_run_name_costs_contexts_trace_ids_.py   ← new columns
```

```bash
make eval CONFIG=configs/baseline.yaml   # a full run on all 200 questions (~$0.13)
make eval                                # the smoke config
make runs                                # all runs
make compare A=0d58 B=0fa3               # the start of the ids is enough
make resume RUN=0d58                     # continue an interrupted run
```

---

## Concept 1: Experiments as data

A score is only meaningful next to the settings that produced it. So:
- **Each experiment is a file.** To test an idea, copy `baseline.yaml` and change **one** setting. A test checks that `chunks-500.yaml` really differs only in chunking.
- **Typos are errors.** `chunk_sise: 500` is refused. Without this rule it would be silently ignored, and you'd evaluate the wrong thing without noticing.
- **The whole config is saved with the run** (the `config` column). Months later you can still see how every number was made.

---

## Concept 2: The run's life: queued → running → completed / failed

```
create_run()   → "queued"     (nothing computed yet)
execute_run()  → "running"
               → "completed"  (all averages stored)
               → "failed"     (with the reason in `error`)
```
**Why are creating and executing separate functions?** In Phase 10 the **API** will create the run (instant) and a **background worker** will execute it (minutes). The runner is already shaped for that.

---

## Concept 3: Three production habits (each one has a test)

**1. One bad question doesn't kill the run.**
If OpenAI times out on question 137, that question's row gets the error, and the run continues. For **search** scores a failed question counts as **0**, not skipped: skipping failures would flatter the system.

**2. Save as you go, so you can resume.**
Each answer is saved in the database **immediately**. If the run stops halfway (crash, Ctrl+C, laptop closed), `make resume` skips the questions already answered: **nothing is paid twice**. The test `test_a_crash_is_recorded_and_the_run_can_be_resumed` crashes the judge on purpose and then resumes.

**3. Know what it cost.** Every run stores its OpenAI cost (answering + judging).

**A SQLAlchemy gotcha we avoided:** changing a JSONB dictionary *in place* (`result.metrics["x"] = 1`) is **not noticed** and never saved. We always build a new dictionary and assign it. A silent bug like that would cost hours to find.

---

## Concept 4: Doing several things at once, with a limit

Judging 200 answers one after another takes about 13 minutes. Now the judge works on **8 at a time** (`judge_concurrency: 8`), roughly 8 times faster.

Why not all 200 at once? OpenAI would answer "slow down" (rate limit). A **semaphore** is like a car park with 8 spaces: a task waits for a free space before calling OpenAI.

---

## Concept 5: The result, 200 vs 500 characters on ALL 200 questions

| Metric | baseline (200) | chunks-500 | Change |
|---|---|---|---|
| Recall@5 | **0.945** | 0.920 | −0.025 |
| MRR | **0.854** | 0.818 | −0.036 |
| nDCG@10 | **0.883** | 0.848 | −0.035 |
| Faithfulness | 0.886 | **0.914** | +0.029 |
| Answer relevancy | 0.769 | **0.786** | +0.017 |
| Refusal rate | 15.5% | **12.5%** | −3 points |
| Contains gold answer | 77.5% | **81.0%** | +3.5 points |
| Cost | $0.127 | $0.146 | |

(The search numbers are **identical** to Phase 6, which is a nice check that the new runner computes the same thing.)

**It's a trade-off:** small chunks **find** the right document better, and big chunks give the LLM enough text to **answer** better.

### Is it real, or luck? (question by question)

| Metric | 500 better on | 500 worse on | Could this be luck? |
|---|---|---|---|
| MRR (search) | 16 | 32 | unlikely (about 1 in 35) → **real: 200 searches better** |
| Contains gold answer | 17 | 10 | quite possible (about 1 in 4) |
| Refusals | 13 fixed | 7 new | quite possible (about 1 in 4) |
| Faithfulness | 19 | 15 | very possible (about 3 in 5): a tie |

("Could this be luck" is the **sign test**: if both setups were truly equal, how often would a split at least this uneven happen by chance?)

### Decision
- The search advantage of 200 is **convincing**.
- The answer advantage of 500 **points the same way on every answer metric**, but each one alone could still be luck.
- **What the user sees is the answer**, so 500 is the more promising end-to-end setup. But the evidence isn't strong enough to call it settled, so the default **stays at 200 for now**.

**The really interesting idea it suggests:** why choose? *Search* with small chunks (precise) but *give the LLM* the bigger surrounding text (enough context). This is a known technique called **"small-to-big"** or **"parent document" retrieval**, and it's a good future experiment: one new config, one run, compare.

---

## Try these
```bash
make runs
make compare A=<baseline id> B=<chunks-500 id>
cp configs/baseline.yaml configs/top3.yaml      # then set context_chunks: 3 and name: top3
make eval CONFIG=configs/top3.yaml               # fewer chunks: cheaper, but more refusals?
```
And in `make db-shell`:
```sql
SELECT name, status, aggregate_metrics->>'faithfulness', cost_usd FROM eval_runs;
```

## ✅ Phase 9 checklist
- [ ] I can explain why every run stores its full config.
- [ ] I know the run statuses and why create and execute are separate.
- [ ] I can explain the three habits: per-question errors, save-as-you-go + resume, cost tracking.
- [ ] I can read `make compare` and say which differences are real.
- [ ] I understand the trade-off: small chunks for search, bigger context for answers.

**Next: Phase 10.** A FastAPI backend and a background worker: start a run with one HTTP request, watch its status move from queued to completed, and fetch the results, ready for the dashboard.
