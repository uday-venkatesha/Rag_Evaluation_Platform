# Phase 7: Generation (GPT Writes the Answer) + Tracing (LangSmith)

> **Goal:** complete the RAG pipeline (question → search → GPT → answer) and record every step of every question in LangSmith.
> **Why:** this is the "G" in RAG. And once an LLM is involved you need to **see inside** each request, because when an answer is wrong you must know *which step* failed.

---

## The simple version

```
question ──> retrieve ──> 5 best chunks ──> GPT (with strict rules) ──> answer
                 │                                                      + sources, time, tokens, cost
                 └──> 10 best documents (for grading, Phase 6)
```

```bash
make ask Q="Who won Super Bowl 50?"
make ask-sample N=5                         # dataset questions, shows the gold answer too
LANGSMITH_TRACING=true make ask-sample N=5  # same, recorded in LangSmith (or set it in .env)
```

Real output:
```
Q: How many other contestants did the company, that had their ad shown for free, beat out?
A: The company beat out nine other contestants.
   gold answer: nine
   sources: doc-000-037, doc-000-036, doc-024-093
   time: 1143 ms (search 482 + LLM 661)   tokens: 271+8   cost: $0.00005
```
All 5 sample questions were answered correctly, for a total cost of **$0.00025**.

---

## What we built

```
backend/src/rag_eval/
├── openai_utils.py      ← shared retry rules + prices (used by embedder AND generator)
├── tracing.py           ← turns LangSmith on/off from our settings
└── rag/
    ├── prompts.py       ← versioned prompt templates ("v1")
    ├── generator.py     ← Generator: GPT call, temperature 0, tokens + cost
    ├── retriever.py     ← + retrieve_chunks_by_vector(): chunk TEXT for GPT
    └── pipeline.py      ← RagPipeline: retrieve → generate, traced; `make ask`
```

---

## Concept 1: The prompt, and its one key rule

GPT receives two messages:
```
system: You answer questions using ONLY the context below. If the context does not
        contain the answer, reply exactly: "I don't know based on the provided context."
        Keep the answer short: one sentence.

user:   Context:
        [1] QuickBooks sponsored a "Small Business Big Game" contest, in which ...
        [2] CBS set the base rate for a 30-second advertisement at $5,000,000 ...

        Question: How many other contestants did the company ... beat out?
```

**Why "ONLY the context"?** GPT already knows a lot. If it used that knowledge, we couldn't tell whether a good answer came from our *search* or from GPT's *memory*, and we couldn't catch invented facts ("hallucinations").

**We tested it:**
| Question | In our documents? | GPT's answer | Verdict |
|---|---|---|---|
| Who painted the Mona Lisa? | No (we checked) | "I don't know based on the provided context." | ✅ followed the rule, even though GPT knows it's Leonardo |
| What is the capital of Australia? | Only *implied*: "Melbourne served as capital … until the construction of Canberra in 1927" | "Canberra." | 🤔 a reasonable **inference**, but the text never says "Canberra is the capital" |

That second case is a grey area: is an inference "supported by the context"? This is exactly what **faithfulness** (Phase 8) measures, with an LLM judge checking each claim against the context.

### Prompt versions
Prompts are treated like code: `"v1"` is never edited. A change becomes `"v2"`. Every answer records its `prompt_version`, so later you can *measure* whether v2 beats v1 instead of guessing.

---

## Concept 2: Settings that make evaluation fair

| Setting | Value | Why |
|---|---|---|
| `temperature` | 0 | GPT picks its most likely words → the same question gives (almost always) the same answer. We want repeatable scores, not creativity. |
| model | `gpt-4o-mini` | cheap and good: ~$0.00005 per question here |
| context chunks | 5 | how much text GPT reads (~1,000 characters at chunk size 200) |

Every answer also records **time** (search vs LLM), **tokens** (read vs written) and **cost**. In production these numbers matter as much as quality: a perfect answer that takes 30 seconds or costs $1 is still a problem.

---

## Concept 3: Tracing, seeing inside each request

A **log** says "something happened". A **trace** shows the whole journey of *one* request, with each step's input, output and time. Here is one of our real traces (verified in LangSmith):

```
rag_pipeline        1.22s   input: "WHen did ARPNET and SITA become operational"
├── retrieve        0.36s   output: 5 chunks (readable text + doc_id + distance)
└── generate        0.85s
    └── ChatOpenAI  0.84s   the exact messages sent to GPT, the reply, 245 tokens
```

When an answer is wrong, you open its trace and see **why**:
- Wrong chunks in `retrieve`? → a **retrieval** problem (chunking, embeddings).
- Right chunks, wrong answer? → a **generation** problem (prompt, model).

That split is the single most useful debugging question in RAG.

**How it's wired:**
- `@traceable` on `answer`, `retrieve` and `generate` records those steps.
- `wrap_openai(...)` records the actual GPT call (messages + tokens).
- With tracing **off**, both do nothing. The same code runs, and tests never send data anywhere.
- `tracing.py` copies our settings (from `.env`) into the variables the LangSmith library reads.

To turn it on permanently, set `LANGSMITH_TRACING=true` in `.env`. Your traces are under the project **rag-eval-dashboard** at https://smith.langchain.com.

> ⚠️ **Privacy:** traces contain the full questions, documents and answers. With real company data, check what you're allowed to send to an outside service.

---

## Concept 4: Small refactor, shared retry rules

The embedder (Phase 5) and the new generator both call OpenAI, so both need the same retry rules and price table. Instead of copying them, they now live in one place: `openai_utils.py`. Copy-pasted rules drift apart over time; shared ones can't.

---

## Things we noticed
- **Cold start:** the very first question took 11 seconds (search 9.7s) because the program was still opening connections. The next ones took about 1 second. In production, measure the *typical* (median) time, not just the first.
- **Answers are full sentences** ("A Probationer earns £32,583…") while the gold answers are short ("32,583"). An exact text comparison would call them wrong, which is why Phase 8 uses an LLM judge rather than exact matching.

---

## Try these
```bash
make ask Q="Who won Super Bowl 50?"
make ask Q="What is the best pizza topping?"      # should be "I don't know..."
LANGSMITH_TRACING=true make ask-sample N=3
```
Then in LangSmith, open a trace and click `retrieve` (read the chunks) and `ChatOpenAI` (read the exact prompt).

## ✅ Phase 7 checklist
- [ ] I can explain the two messages GPT receives, and why "ONLY the context" matters.
- [ ] I know why temperature is 0 and why prompts get versions.
- [ ] I can explain the difference between a log and a trace.
- [ ] Given a wrong answer, I know how to use the trace to tell a retrieval failure from a generation failure.

**Next: Phase 8.** Ragas: an LLM judge scores every answer for **faithfulness** (is every claim supported by the chunks?) and **answer relevance** (does it actually answer the question?).
