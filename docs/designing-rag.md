# Designing a RAG — Thought Process and Things to Consider

A working document on how to think about building a Retrieval-Augmented
Generation system. Written in the context of BenchRag (which exists to
benchmark different RAG choices against a dataset), but the framing applies
to any project where an LLM has to answer questions grounded in a private
corpus.

The goal of this document is not to prescribe an architecture. It is to make
the **decisions** visible — the ones that drive quality, cost, and latency —
and to flag the things that go wrong silently if you skip them.

---

## 1 — Start with the question, not the architecture

Before any code, the most important question is:

> **What does it mean for the system to answer correctly?**

Without a clear answer, everything else is guesswork. Variants of this
question:

- Who is asking? A subject-matter expert who knows the answer already and is
  testing the system? A novice trying to learn? An automated downstream
  consumer?
- What kind of question is it? Factoid lookup ("what's the deadline?")
  Synthesis ("how do A and B relate?") Judgment ("does the policy support
  this case?")
- What does a wrong answer cost? Embarrassing the user is one thing; misleading
  a doctor or a lawyer is another. The acceptable hallucination rate depends
  on the cost.
- Is the answer in the corpus at all? If not, the correct behavior is
  **refusal** — "I don't have evidence for this" — which most RAG systems do
  badly by default.

If you can't write down 5-10 example questions plus the answers you'd accept,
you're not ready to pick a chunker. Start there.

> **In BenchRag terms:** this corresponds to defining the **golden set** for a
> Dataset. The reason BenchRag treats the golden set as part of the Dataset
> definition (not an afterthought) is that no leaderboard means anything
> without it.

---

## 2 — Decide whether RAG is the right tool at all

RAG isn't always the answer. The reasonable alternatives:

| Approach | When it wins | When it loses |
|---|---|---|
| **Prompt engineering only** | Corpus fits in context (~< 100 KB) | Corpus is large, grows, or has access controls |
| **Fine-tuning** | The *style* of the answer matters more than the facts | The facts change; you need provenance |
| **Long context** (200K+ tokens) | Modest corpora, latency tolerant, cost insensitive | Cost scales linearly; "lost in the middle" hurts quality |
| **RAG** | Large or evolving corpus, citations needed, cost matters | Questions need reasoning across the *whole* corpus simultaneously |
| **Hybrid (RAG + fine-tune)** | Style + facts both matter | Complexity of two models to maintain |

Common over-application of RAG:
- A FAQ with 30 entries doesn't need a vector DB. Put it in the prompt.
- "Chat with your codebase" often needs to traverse symbols and call graphs,
  not retrieve text chunks. Tooling > RAG.
- Aggregation questions ("how many of my documents mention X?") are SQL
  problems, not RAG problems. Retrieval gives you a sample, not a count.

---

## 3 — The pipeline as a thought-frame

RAG decomposes into five stages. Each stage has trade-offs that compound
through the pipeline.

```
INGEST → CHUNK → EMBED → RETRIEVE → GENERATE
   ↓        ↓       ↓        ↓          ↓
parsing  splits  vectors  top-K     answer
```

A bad early decision (e.g., chunks that split sentences across boundaries)
propagates: embeddings of those chunks are noisy, retrieval surfaces the
wrong ones, the LLM generates citations that don't quite say what the
chunk claims they do.

**Design rule:** each stage's output is the next stage's input. Look at the
intermediate output before tuning anything downstream.

### 3.1 Ingestion

**Question:** how do source documents become text that downstream stages can
work with?

What matters:

- **Layout fidelity.** A PDF is a typeset document; flat text extraction
  loses headers, columns, tables, footnotes. Layout-aware parsers (Docling,
  Unstructured, marker) preserve structure that later stages can use for
  chunking by section.
- **Tables and figures.** Often the most information-dense parts of a
  document and the easiest to lose. Decide explicitly: extract as
  structured rows? Caption with a vision model? Drop entirely? (BenchRag
  dropped figures for purpose-fit reasons — see ADR 0001.)
- **Metadata.** Every chunk needs to know its source: document id, page
  number, section heading, paragraph, author, date. Citations live or die by
  this metadata.
- **Update strategy.** Does the corpus grow? How are stale documents
  removed? Versioning at the document level (not the chunk level) is usually
  the right granularity.
- **Determinism.** Two ingestions of the same PDF should produce identical
  chunks. If they don't, your eval results aren't reproducible.

**Pitfall:** treating ingestion as "extract the text" instead of "produce
chunkable, citable units." Spend time here. It's the cheapest stage to fix
and the most expensive to ignore.

### 3.2 Chunking

**Question:** what unit of text gets stored, embedded, and retrieved?

The fundamental tension:

- **Smaller chunks** → more precise relevance signal, but each chunk has
  less context for the LLM to reason from.
- **Larger chunks** → richer context, but dilutes the embedding (the
  vector represents an averaged meaning that may not match the query).

The four common strategies:

| Strategy | What it does | Best for |
|---|---|---|
| **Fixed-token** | Split every N tokens with M overlap | Uniform corpora; baseline |
| **Structure-aware** | Split on document structure (headings, paragraphs) | Books, articles, well-formatted docs |
| **Semantic** | Use embedding-similarity to find natural boundaries | Prose without clean structure |
| **Hierarchical** | Multi-resolution (sentences nested in paragraphs nested in sections) | Long documents with sub-questions |

Things people miss:

- **Overlap matters.** Without overlap, an answer that straddles a chunk
  boundary is unretrievable. ~10-20% overlap is usually enough.
- **Sentence boundaries.** Splitting mid-sentence is almost always a bug;
  use a sentence-aware tokenizer.
- **Section headers as context.** Prepending the section title to each
  chunk (e.g., `## Chapter 3 > Section 3.2\n\nThe text...`) consistently
  improves retrieval — the chunk now self-describes its location.
- **Per-document tuning is rarely worth it.** Pick one chunker per corpus.
  Variance from per-document tuning swamps the gains.

### 3.3 Embedding

**Question:** how does text become a vector that retrieval can search?

Decisions:

- **Model choice.** Local (BGE, E5, GTE) vs API (OpenAI text-embedding-3,
  Cohere embed-v3, Voyage). Local is free; API models often have a small
  edge on benchmarks.
- **Dimension.** 384-d is cheap; 1024-d or higher captures more nuance but
  costs more disk, RAM, and search time. For most corpora, 768-1024 is
  enough.
- **Asymmetric vs symmetric.** Some models are tuned for asymmetric search
  (short query → long doc) which matches RAG; others are symmetric
  (similar sentences match similar sentences). Check the model card.
- **Domain match.** A model trained on the open web may underperform on
  medical/legal/code corpora. Domain-tuned models can help.
- **Multilingual.** If your corpus or queries are non-English, pick a model
  that explicitly supports them.

Things people miss:

- **Re-embedding is expensive.** Changing the embedder means re-ingesting
  the entire corpus. Choose carefully or design for swapability (BenchRag's
  content-addressed collections — ADR 0002).
- **Embeddings drift between model versions.** "text-embedding-3-small v1"
  and "v2" are not interchangeable. Pin versions.
- **The chunk that gets embedded should be the chunk that gets returned to
  the LLM.** If you embed `chunk + section header` but return just the
  chunk, the LLM doesn't see the context that made it retrievable.

### 3.4 Retrieval

**Question:** given a query, which chunks do we hand to the LLM?

The three regimes:

- **Dense (vector) retrieval.** Cosine/dot-product similarity in embedding
  space. Captures paraphrases, synonyms, semantic relatedness. Bad at
  exact-string match (names, acronyms, numbers).
- **Sparse (BM25) retrieval.** Keyword frequency over inverse document
  frequency. Excellent at exact-string match. Misses paraphrases.
- **Hybrid.** Run both, fuse the rankings (Reciprocal Rank Fusion is the
  standard). Usually beats either alone.
- **Reranking.** Take the top-N (say, top-50) from retrieval, score every
  (query, chunk) pair with a cross-encoder, return the top-K (say, top-5).
  Adds latency but often the biggest single quality lever in RAG.

Decisions:

- **k.** How many chunks do you return? Too few → relevant chunk missed
  (low recall). Too many → LLM context is diluted with noise. 3-10 is
  typical.
- **Query transformation.** Rewriting the user query before retrieval
  (HyDE: have the LLM hallucinate an answer, then embed that; multi-query:
  generate variant phrasings; decomposition: split a compound query into
  parts). Expensive but powerful for hard queries.
- **Filters.** Metadata constraints (date range, document type, author)
  applied before/during retrieval. Cheap and often dramatically improves
  precision.

Things people miss:

- **Retrieval is the highest-leverage stage.** The best LLM cannot answer
  from chunks it didn't receive. If recall@k is bad, nothing downstream
  fixes it.
- **The query is not the question.** Users ask "what was the policy change
  in 2023?" — but the corpus phrases it as "amendment effective FY24."
  Query transformation closes that gap.
- **Reranking is usually worth it.** A cheap-to-load cross-encoder
  (BGE-reranker, ms-marco-MiniLM) on top of cheap hybrid retrieval often
  outperforms a heavy embedder alone.

### 3.5 Generation

**Question:** how does the LLM turn retrieved chunks into an answer?

Decisions:

- **Which LLM.** Local (Llama, Qwen, Mistral via Ollama or vLLM) vs cloud
  (Claude, GPT, Gemini). Local is free per-call but you pay in setup and
  VRAM. Cloud is pay-per-token but generally smarter at synthesis.
- **Context budget.** How many chunks (and how much each chunk) fits in the
  prompt? Modern LLMs have 100K+ token windows but performance degrades
  past ~10-20K of relevant content ("lost in the middle").
- **Prompt design.**
  - Instruction style: "Answer using only the provided context. If the
    context does not contain the answer, say 'no evidence.'"
  - Citation format: inline `[1]` markers tied to chunk indices? Section/page
    references? Both?
  - Refusal cues: explicit prompts to refuse outperform implicit ones.
- **Temperature.** Low (0.0-0.3) for factual QA; higher only when you want
  variation. For RAG, default to low.

Things people miss:

- **The LLM will hallucinate confidently if you let it.** Faithfulness
  comes from instructions, not from politeness. "Use only the provided
  context" + a refusal example in the system prompt is non-negotiable.
- **Citations get faked.** The LLM will produce plausible-looking citations
  to chunks that don't actually support the claim. **Citation accuracy is a
  metric, not a feature** — measure it.
- **Lost in the middle is real.** Chunks at the start and end of the
  context window are weighted more in practice than chunks in the middle.
  If recall@k looks good but answer quality is bad, try reordering.
- **Long context isn't free.** Doubling the context doubles cost and
  latency; quality plateaus or even drops. Retrieve aggressively, not
  exhaustively.

---

## 4 — Cross-cutting concerns

Decisions that don't fit one stage but determine whether the whole system is
trustworthy.

### Evaluation

You can't improve what you can't measure. Without an eval suite, every
"improvement" is a guess.

What to measure:

- **Retrieval metrics** (deterministic, no LLM judge):
  - **Recall@k:** fraction of golden chunks present in top-k. Most useful.
  - **MRR:** mean reciprocal rank of the first golden chunk. Captures
    "is the right answer near the top?"
  - **nDCG@k:** rank-weighted relevance. Useful when multiple chunks are
    relevant at different relevance levels.
- **Generation metrics** (LLM-as-judge):
  - **Faithfulness:** for each claim in the answer, is it supported by the
    retrieved chunks?
  - **Answer relevancy:** does the answer address the question?
  - **Citation accuracy:** does each citation actually support its claim?
- **Behavioral metrics:**
  - **Refusal rate** on out-of-corpus questions. Should be high.
  - **Hallucination rate** measured manually on a sample.

Things people miss:

- **LLM-as-judge has self-preference bias.** A Llama judge prefers Llama
  outputs. A GPT judge prefers GPT outputs. If your generator and judge
  share a family, scores are inflated. Use a cloud judge against local
  generators (and vice versa) for trustworthy numbers — and flag the bias
  case in the UI when you can't.
- **Synthetic golden data has bias.** If you ask GPT-4 to generate Q&A from
  your corpus, the questions inherit GPT-4's reading of the corpus. Mix in
  hand-curated adversarial questions; otherwise your eval favors LLM-shaped
  questions.
- **Evaluate against fixed golden data.** Re-generating questions on every
  run makes scores incomparable. Commit the golden set; treat it as a
  contract.
- **Eval needs to cover refusal.** Half your golden questions should be
  "not in the corpus." If your system answers them anyway, your
  hallucination rate is high regardless of how good the in-corpus scores
  look.

### Cost

A surprise bill is the most common cause of "we paused that project."

- **Per-call cost dominates.** Embedding 100K chunks at $0.02/1M tokens is
  ~$2 once. Calling GPT-4 for each of 100K queries is $hundreds-to-thousands
  per evaluation pass. Embedder cost is forgettable; generator cost is not.
- **Reranking is cheap.** Local cross-encoders are essentially free
  per-query.
- **Sweeps multiply cost.** A 72-cell sweep with 200 eval questions = 14,400
  LLM calls. At $0.001 each, that's $14. At $0.05 each, that's $720.
  Estimate before running (BenchRag does this explicitly).

### Latency

The user's tolerance budget is usually 5-10 seconds end-to-end for chat.

- **Stage budgets:**
  - Query embed: 5-50 ms (local) or 50-500 ms (API).
  - Retrieval (Qdrant, etc.): 10-50 ms even at 10M vectors.
  - Reranking: 50-500 ms depending on N.
  - Generation: 1-10s depending on model and answer length. Dominates.
- **Watch the cold-start.** A reranker that loads on demand can add 5-10s
  to its first call.
- **Streaming.** Stream tokens from the generator so the user sees output
  immediately; perceived latency is much better.

### Observability

Without per-query traces, "why is this answer wrong?" is unanswerable.

A useful trace records:
- The original query and any transformations of it
- Every retrieval call: candidates, scores, what made the top-k
- The assembled prompt (the actual text sent to the LLM)
- Token counts (input/output) and cost
- Per-stage durations
- The final answer and its citations

Make this **mandatory per query**, not optional. The cost is negligible; the
debugging value is enormous.

### Refusal and "I don't know"

The hardest behavior to get right and the most often skipped.

- A system that always answers will eventually answer wrong.
- "No evidence in corpus" is a valid, valuable response.
- Measure refusal rate on a hold-out of out-of-corpus questions.
- Test with adversarial questions designed to look in-domain but aren't.

---

## 5 — Failure modes (the ones that bite silently)

These don't show up in normal use but devastate users' trust when they
surface.

| Failure | Symptom | Likely cause | Fix |
|---|---|---|---|
| **Confabulated citations** | Answer cites chunk that doesn't say what the answer claims | LLM cited from memory, not retrieval | Stronger system prompt; measure citation_accuracy |
| **Lost in the middle** | Right chunk retrieved but ignored | Long context, important chunk in middle | Reorder so top-relevance is at start/end; or rerank to fewer |
| **Hallucinated answers on out-of-corpus** | Confident answer with no support | No refusal mechanism | "Use only the provided context" + refusal examples + measure refusal rate |
| **Stale answers** | Outdated information returned | No ingestion update strategy | Document versioning; date-filter at retrieval |
| **Query/corpus language mismatch** | Low recall on paraphrased queries | Embedder doesn't see synonym | Hybrid retrieval; query transformation (HyDE, multi-query) |
| **Splitting mid-evidence** | Right document retrieved, wrong chunk | Chunk boundary cuts the answer in half | Chunk with overlap; structure-aware splitting |
| **Self-preference scoring** | Local generator + local judge both prefer each other | Same model family | Cross-family judge; flag bias in UI |
| **Drift in retrieval** | Same query, different chunks tomorrow | Embedder version bump | Pin embedder version |
| **Adversarial query collapse** | Out-of-domain question gets a confident answer | Top-k always returns *something* | Score threshold on retrieval; refusal when below |

---

## 6 — Anti-patterns

Things teams do that look productive but aren't.

- **Tuning everything at once.** Changing chunker + embedder + retriever +
  prompt simultaneously and looking at a single number tells you nothing.
  Change one variable at a time.
- **Trusting one query.** "It answered my test question correctly" is
  noise, not signal. You need at least 50-100 questions to see a real
  delta.
- **Skipping eval until "later".** By the time you have a working system,
  every choice you made is now load-bearing and impossible to revisit
  without an eval suite. Build it on day one.
- **Trusting RAGAS (or any single tool) blindly.** Metric implementations
  vary; judge prompts are opinionated; library versions matter. Read the
  source of whatever metric you report.
- **Optimizing for the leaderboard, not the user.** If recall@5 goes up by
  3% but the answer cites the wrong page, recall@5 is lying to you. Spot-
  check real answers regularly.
- **Ignoring cost until production.** Quality benchmarks that cost $50 per
  run get run once. Latency benchmarks that take 4 hours get run once. Make
  evaluation cheap enough to run nightly.
- **"It's hybrid, so it must be good."** Hybrid retrieval is a default,
  not a magic word. RRF fusion has a `k` constant that matters; ranking
  weights for dense vs sparse matter; measure before declaring victory.
- **Vector DB as a hammer.** Not every problem in your corpus is a similarity
  search. Date filters, tag filters, structured queries should run before
  the vector search, not after.

---

## 7 — A suggested process

If you're designing a RAG today, this order has worked well:

1. **Define the golden set first.** 30-50 questions, mostly synthetic from
   chunks but with 10-15 hand-curated adversarial / refusal / multi-hop
   entries. This is your project's contract.
2. **Build a walking skeleton.** Simplest possible end-to-end: layout
   parser, fixed-512 chunks, off-the-shelf embedder (BGE-small or
   text-embedding-3-small), dense top-5, default LLM, basic prompt.
   Goal: get a number on the golden set, even a bad one.
3. **Eval. Look at failures, not aggregates.** Take the 10 worst-scoring
   questions and read the traces. The dominant failure mode (chunking?
   retrieval? generation?) tells you which stage to tune first.
4. **Tune one stage at a time.** Hold everything else fixed. Re-run eval.
   Did the score move? In which direction on which metric? Don't continue
   until you understand why.
5. **Add reranking before tuning embedder.** Reranking is almost always
   the highest-ROI single change you can make.
6. **Add hybrid retrieval before tuning the LLM.** BM25 + dense + RRF
   beats either alone for keyword-heavy corpora at trivial cost.
7. **Don't change the chunker after you've optimized everything else.**
   Re-chunking invalidates the embedder, invalidates retrieval, invalidates
   the cached eval results. Decide chunking early, then leave it.
8. **Measure cost and latency in parallel with quality.** Quality alone
   gives you the most expensive system that scores best.
9. **Spot-check weekly.** The eval numbers can rise while real behavior
   gets weirder. Read 10 answers a week.
10. **Ship behind a feature flag with refusal on by default.** Better to
    refuse and recover than to confidently mislead.

---

## 8 — How BenchRag operationalizes this

BenchRag's design is shaped by the considerations above:

- **Eval is mandatory and per-Dataset** (golden set bundled, not optional).
- **All five stages are first-class axes** so the "tune one stage at a time"
  discipline is enforced by the UI (you compare two cells differing only on
  one axis).
- **Reranking is a retriever variant** so it's measured, not assumed.
- **LLM-as-judge bias is flagged on the leaderboard** when judge and
  generator share a family.
- **Cost is a leaderboard column** alongside quality so the "most expensive
  system that scores best" trap is visible.
- **Traces are mandatory** for every query — eval or spot-check — so
  failure investigation is always one click away.
- **Refusal isn't yet a first-class metric** — it should be. Adding a
  "refusal accuracy" sub-metric to the QA dimension is a natural extension.

See [`../prd.md`](../prd.md), [`./design-notes.md`](./design-notes.md), and
[`./adr/`](./adr/) for how each principle here is encoded in BenchRag's
specific design.
