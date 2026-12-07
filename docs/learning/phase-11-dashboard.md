# Phase 11: The Dashboard 📊

> **Goal:** a web page where anyone can start runs, read the results, and find out *why* a question went wrong, without typing a single command.
> **Why:** numbers in a terminal only help the person who ran them. A dashboard makes the evaluation **readable by the whole team**, and the drill-down into one question is where real debugging happens.

---

## The simple version

The API from Phase 10 is the **kitchen**. The dashboard is the **dining room**: it shows the menu (presets), takes orders (new run), shows what's cooking (progress bar), and serves the result (metrics, charts, questions).

```
browser (React, :5173) ──fetch──> API (:8001) ──> Postgres / Redis / worker
       ▲                                │
       └──── JSON (the Phase 10 schemas)┘
```

The dashboard **never touches the database**. It only talks to the API, so the API stays the single front door. Everything the dashboard shows, `/docs` can show too.

Run it in three terminals (after `make up`):
```bash
make api              # terminal 1
make worker           # terminal 2
make dashboard        # terminal 3 → http://localhost:5173
```
(`make dashboard-install` once first, to download the JavaScript packages.)

---

## The four pages

| Page | Address | What it's for |
|---|---|---|
| **Runs** | `/` | All runs with the 7 headline numbers. Tick two → **Compare**. |
| **Run detail** | `/runs/<id>` | Progress bar while running, metric cards, a score chart, every question. **Click a question to drill down.** |
| **Compare** | `/compare?a=..&b=..` | Averages with B − A (green/red), better/worse per question, the questions that changed. |
| **New run** | `/new` | Pick a preset (`configs/*.yaml`), change one setting, press Start. |

### The drill-down: debugging one question
Click a question and you see, from top to bottom:
1. the question, the **gold answer**, and **our answer**,
2. its scores,
3. **the 5 chunks the LLM read**, with chunks from the correct document in **green**,
4. a link to its **LangSmith trace**.

That green highlighting answers the most important debugging question at a glance:

| What you see | Diagnosis | Fix to try |
|---|---|---|
| No green chunk | **Retrieval** problem: the LLM never saw the answer | chunk size, top-K, hybrid search |
| Green chunk, wrong answer or refusal | **Generation** problem | prompt, model |
| Green chunk, right answer, low faithfulness | Maybe the **judge** is wrong | read it yourself (Phase 8) |

We tried it on *"How much does a Probationer earn?"*: two green chunks, a correct answer (£32,583), yet faithfulness 0.0. That's the judge being too strict, the same case we found by hand in Phase 8. Now it takes one click to find.

---

## Concept 1: React in one paragraph

A page is built from **components**: functions that return what to show. `<StatusBadge status="running" />` calls `StatusBadge({status: "running"})`. When data changes (**state**, via `useState`), React redraws only what changed. Our code lives in:

```
frontend/src/
├── main.tsx            ← start: wraps the app in the query cache + router
├── App.tsx             ← which page for which address
├── api/
│   ├── types.ts        ← the API's answer shapes, in TypeScript (mirror of schemas.py)
│   ├── client.ts       ← one function per endpoint (fetch + error handling)
│   └── hooks.ts        ← TanStack Query: caching + polling
├── metrics.ts          ← metric names, explanations, number formatting
├── components/         ← building blocks: cards, charts, badges, the drill-down
└── pages/              ← the 4 pages
```

## Concept 2: TypeScript = the contract, checked

`types.ts` copies the field names from the API's `schemas.py`. If you write `run.metrics.faithfulnes` (typo), TypeScript refuses to build, **before** anyone sees a broken page. It's the same idea as `extra="forbid"` on our RunConfig: catch mistakes as early as possible.

## Concept 3: Server state with TanStack Query

Fetching data needs loading states, errors, caching, and **polling**. TanStack Query handles all of it:

```ts
const { data: run, isPending, error } = useRun(runId)
```

- **Cache by key:** `['run', '47434c8c']`. Visit a page twice and it's instant the second time.
- **Polling:** `useRun` asks again every 2 s **until the status is completed or failed**, then stops. That's the progress bar you saw move from 0/5 to 5/5.
- **Mutations:** starting a run *changes* server data, so afterwards we mark the run list as out of date ("invalidate"), and it refreshes.

### 🐛 A real bug we found by using it
The first version stopped polling the questions table the moment a run finished. But the final per-question scores (Recall, MRR...) are written at the **very end** of a run. The table kept its last copy, from just before, so it was full of "–" even though the cards showed scores.

The fix: put the run's **status in the cache key**: `['questions', runId, status]`. When the status changes to `completed`, the key changes, and the questions are fetched once more. Lesson: **with polling, think about the *last* fetch, not just the repeated ones.** We only found this by clicking through the real app; type checks and lint were all green.

## Concept 4: Charts that tell you something

- **Histogram (run page):** an average faithfulness of 0.85 can mean "all pretty good" or "most perfect, a few terrible". The histogram shows which, and the terrible ones are the questions to open.
- **Side-by-side bars (compare page):** two colours (blue = A, orange = B), chosen from a palette that colour-blind readers can tell apart. Every number is also in the table, so colour is never the only way to read it.

One chart rule we followed: **one axis only**. Every metric here is 0–1, so they share one scale honestly. (Cost and latency are on different scales, so they're shown as numbers, never squeezed onto the same chart.)

## Concept 5: Small things that make it production-like

- **The API address is configurable:** `VITE_API_URL` (default `http://localhost:8001`), so the same code works in Docker later (Phase 12).
- **Errors are readable:** the API's 400/422 messages are shown as sentences. Try chunk size 777 on the New run page: *"Collection ... not found. Create it first with `make ingest`"*.
- **Health light:** the dot in the top bar is green only if the API, Postgres **and** Redis answer.
- **Shareable links:** the compare page keeps both run ids in the address, so you can bookmark or send a comparison.
- **One small backend addition:** `GET /tracing` gives the dashboard the LangSmith link pattern (organisation + project). It's looked up once, and it stays `null` (no link, just the id) if tracing is off.

---

## What we saw for real
- Started a 5-question run from the form: the progress bar moved, and it was **completed in 17 s**, costing **$0.003**.
- Ran baseline vs chunks-500 through the compare page: **MRR 16 better / 32 worse**, identical to `make compare` in Phase 9.
- 🎲 In one run GPT refused the Newcastle question ("I don't know"); in the next run, same settings, it answered it. **Even at temperature 0, LLMs are not perfectly repeatable.** That's why we judge changes over 200 questions with a sign test, never on one question.

## Try these
1. Start `make api` and `make dashboard` but **not** the worker. Start a run: it waits as **queued** with a hint. Then start the worker and watch it go.
2. On a run, click **Faithfulness < 1** and open each one. Is it the system or the judge?
3. Click **Search missed** on the baseline run: every one of those is a retrieval failure. Do the chunks look close?
4. Stop Redis (`docker compose stop redis`): the top-bar dot turns red within 10 s. Hover over it.

## ✅ Phase 11 checklist
- [ ] I can start a run from the dashboard and watch it finish.
- [ ] I can tell a retrieval failure from a generation failure using the green chunks.
- [ ] I know why the dashboard talks only to the API, never to the database.
- [ ] I can explain polling, and the "last fetch" bug we fixed.
- [ ] I know where the TypeScript types come from (`schemas.py`) and why they matter.

**Next: Phase 12, production.** Docker images for the API, worker and dashboard (one `docker compose up` for everything), GitHub Actions CI, and an **evaluation quality gate**: CI fails if faithfulness or Recall@5 drop below a threshold.
