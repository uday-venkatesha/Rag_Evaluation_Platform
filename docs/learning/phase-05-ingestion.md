# Phase 5: Ingestion (Chunking + Embeddings)

> **Goal:** fill the database with searchable pieces of text, each with an embedding.
> **Why:** semantic search (Phase 6) compares a question's embedding with the embeddings of stored text. No embeddings stored → nothing to search.

---

## The simple version

```
2,067 paragraphs ──cut──> 4,524 chunks ──OpenAI──> 4,524 embeddings ──> Postgres (chunks table)
     (Step 1)              (Step 3)               (Step 4)
```

| Word | Meaning |
|---|---|
| **Ingestion** | Loading data into a system so it can be used. Here: documents → chunks → embeddings → database |
| **Chunk** | A piece of a document, at most `chunk_size` characters (500 here; Phase 6 measured 200 as better and made it the default) |
| **Overlap** | Characters shared by neighbouring chunks (default 50), so a sentence cut at a border is still whole somewhere |
| **Embedding** | 1,536 numbers capturing the meaning of a chunk |
| **Token** | The unit OpenAI counts and charges for (~4 characters of English) |
| **Idempotent** | Running it again changes nothing. Safe to repeat. |

---

## What we built

```
backend/src/rag_eval/rag/
├── chunking.py     ← chunk_text(): cut text into overlapping pieces, never mid-word
├── embedder.py     ← Embedder: OpenAI embeddings, batched, with retries + cost tracking
└── ingest.py       ← the 4 steps + the command line (make ingest / make ingest-dry-run)
backend/tests/
├── fakes.py                        ← FakeOpenAI: pretends to be OpenAI (free, offline)
├── unit/test_chunking.py           ← 16 tests
├── unit/test_embedder.py           ← 9 tests (batching, retries, wrong sizes, cost)
└── integration/
    ├── conftest.py                 ← db_session fixture (shared, rolls everything back)
    └── test_ingest.py              ← 4 tests: real database + fake OpenAI
```

New commands:
```bash
make ingest-dry-run                 # predict chunks / tokens / cost (free)
make ingest                         # do it (~$0.01, ~35 seconds)
make ingest CHUNK_SIZE=300 CHUNK_OVERLAP=30   # a different chunking = a new collection
```

**Our real run:**
```
Collection: squad-dev-200q-seed42__size500-overlap50__text-embedding-3-small
  documents added:  2067
  chunks added:     4524
  chunks embedded:  4524
  tokens used:      361,667
  cost:             $0.0072
  time:             35.3s
```
Running it a second time: everything 0, cost $0.0000, 0.2 seconds.

---

## Concept 1: Why chunk?

An embedding is **one** list of numbers for a **whole** text. A long paragraph about five things gets a blurry "average" embedding that matches no single question sharply. Smaller chunks give sharper embeddings. But chunks that are too small lose context ("He was born there": who? where?).

There's no universally right size. **That is exactly what an evaluation system is for:** in Phase 6 we'll measure Recall/MRR/nDCG for different chunk sizes and let the numbers decide.

Our data: paragraphs average 774 characters (shortest 157, longest 4,063). With `chunk_size=500`, most paragraphs become 2 chunks, and 201 stay as one.

### Overlap and word boundaries
```
chunk_text("one two three four five", chunk_size=10, chunk_overlap=4)
→ ["one two", "two three", "three four", "four five"]
```
Each chunk repeats the last word of the previous one (the overlap). Borders are always moved to a space, so no word is cut in half.

> **A bug the tests caught:** the first version moved the overlap start *forward* when it landed inside a word, which skipped "three four" completely. Fixed: it now steps *back* to the start of that word.

---

## Concept 2: Three production habits in the embedder

**1. Batching.** 4,524 texts sent 100 at a time = 46 requests instead of 4,524. Far faster.

**2. Retries with exponential backoff.** Over the internet, things fail temporarily: "too many requests" (rate limits), network hiccups, server errors. We wait and retry: 1s, 2s, 4s, 8s, up to 5 attempts. **Permanent** errors (like a wrong API key) are *not* retried, because trying again can never help. Tests check both.

We switched off the OpenAI library's own hidden retries (`max_retries=0`) so there is exactly **one** retry policy, and it's visible in our code.

**3. Cost awareness.** OpenAI reports the tokens it used, and we add them up and print the dollars. The dry run predicts the cost *before* spending anything (~4 characters per token). The estimate (432k) was a bit higher than reality (362k): estimating on the safe side is fine.

---

## Concept 3: Idempotent and resumable

Each step only does what is **missing**:

| Step | Skips |
|---|---|
| 1. Save documents | documents already in the table |
| 2. Find/create collection | reuses the collection with the same name |
| 3. Create chunks | (document, chunk number) pairs already saved |
| 4. Embed | chunks that already have an embedding |

And step 4 **commits after every batch of 100**. If the laptop dies after 3,000 chunks, the next run embeds only the last 1,524. You never pay twice.

Why it matters in production: jobs crash, get restarted, get run twice by accident. Code that is safe to repeat turns all of those into non-events.

---

## Concept 4: Collections, one per setup

The collection name records the exact settings:
```
squad-dev-200q-seed42__size500-overlap50__text-embedding-3-small
  dataset               chunking            embedding model
```
`make ingest CHUNK_SIZE=300` creates a **second** collection next to the first. Documents are shared, chunks are separate. Phase 6 can then compare them fairly.

---

## Concept 5: Testing with fakes

Real OpenAI in tests would be slow, cost money, need a key and return slightly different results. So `tests/fakes.py` has a `FakeOpenAI` with the same method (`embeddings.create`) and the same response shape. The `Embedder` accepts a `client=` argument, and tests pass the fake. This is called **dependency injection**: the code *receives* its dependencies instead of creating them, so tests can swap them.

The fake can also be told to fail ("raise a connection error twice, then work"), which is how we test retries without waiting for a real outage.

### Tests that commit, but leave no trace
Ingestion calls `session.commit()`. Normally that would make test data permanent. The `db_session` fixture (in `tests/integration/conftest.py`) wraps everything in an outer transaction; `commit()` only ends an inner **savepoint**, and the outer transaction is rolled back at the end. After all the tests, the database is exactly as before.

---

## A peek at Phase 6

We embedded 3 real questions and asked for the closest chunks:

```
Q: How much does a Probationer earn, after 6 years of service?
   ✅ doc-005-048 dist=0.570  For the salary year beginning April 2008, unpromoted teachers in Scotl...
      doc-005-042 dist=0.619  years experience and several qualifications ...

Q: How many other contestants did the company, that had their ad shown for free, beat out?
      doc-000-036 dist=0.544  CBS set the base rate for a 30-second advertisement ...
   ✅ doc-000-037 dist=0.556  QuickBooks sponsored a "Small Business Big Game" contest ...
      doc-000-036 dist=0.581  would be the final year in a multi-year contract ...
```
Semantic search works. And notice `doc-000-036` appears **twice** (two of its chunks). Our metrics score *documents*, so Phase 6 must merge chunks back into a ranked list of unique documents.

---

## Try these

```bash
make ingest-dry-run CHUNK_SIZE=300 CHUNK_OVERLAP=30   # how many chunks / dollars?
make db-shell
```
```sql
SELECT name FROM collections;
SELECT doc_id, chunk_index, left(text, 60) FROM chunks ORDER BY id LIMIT 5;
SELECT count(*) FROM chunks WHERE embedding IS NULL;   -- should be 0
\q
```

## ✅ Phase 5 checklist
- [ ] I can explain why documents are chunked, and the trade-off of chunk size.
- [ ] I know what overlap is for.
- [ ] I can name the 3 production habits in the embedder (batching, retries, cost).
- [ ] I can explain "idempotent" and why ingestion commits every batch.
- [ ] I understand why tests use a fake OpenAI client.

**Next: Phase 6.** The retriever: embed each of the 200 questions, find the closest chunks, merge them into documents, and compute our first real Recall@K, MRR and nDCG.
