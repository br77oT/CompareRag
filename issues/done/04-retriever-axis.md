# 04 — Retriever axis: Dense, BM25, Hybrid, HybridRerank

**Status:** done
**Type:** AFK

## What to build

Refactor retrieval behind a `Retriever` strategy interface and implement four
variants. Chat page lets the operator pick which retriever to use per query.

- `Retriever` interface: `retrieve(query, k) -> RetrievalResult`
  (scores, chunk, timing, provenance).
- Implementations:
  - `DenseRetriever` — extracted from slice 01
  - `BM25Retriever` — uses Qdrant sparse vectors
  - `HybridRetriever` — RRF fusion of dense + BM25
  - `HybridRerankRetriever` — Hybrid retrieves top-20, BGE cross-encoder
    reranks, returns top-k (rerank model loaded on demand)
- Ingestion now writes both dense and sparse vectors to Qdrant.
- `POST /datasets/:id/query` accepts a `retriever` parameter.
- Chat page: dropdown to choose retriever; Trace shows the retriever used and
  its per-stage timings (including rerank when used).
- Unit tests for each Retriever against a fake in-memory vector store.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [x] All four retrievers are selectable and return results
- [x] Ingestion produces both dense and sparse vectors in Qdrant
- [x] Rerank cross-encoder loads on demand, not at startup
- [x] `RetrievalResult` shape is identical across all four implementations
- [x] Unit tests cover ranking and fusion behavior using a fake vector store

## Blocked by

- 01-walking-skeleton.md

## Implementation notes

- Retriever lives in `benchrag/retrieval/` as separate modules: `base`
  (Hit / StageTiming / RetrievalResult / Retriever Protocol + `time_stage`
  context manager), `dense`, `bm25`, `fusion` (pure RRF function), `hybrid`,
  `rerank`, `sparse` (HashedBM25Encoder + SparseVector). All four retrievers
  return the same `RetrievalResult` shape.
- Sparse encoder is a **tokenise → hash → TF** approximation in
  `benchrag/retrieval/sparse.py`. It is honest about what it is: a TF-only
  bag-of-buckets encoder, adequate for exercising Qdrant's sparse search
  path + the strategy architecture, but not a faithful BM25 ranker.
  Replacing it with a corpus-IDF encoder (fastembed `Qdrant/bm25` or
  hand-rolled) is a future improvement; the Retriever layer above does not
  need to change.
- Qdrant collections are now created with both a named `"dense"` vector
  and a named `"sparse"` vector. The dense search path now uses
  `NamedVector` instead of an unnamed vector; older collections (none in
  prod yet) would need to be rebuilt.
- HybridRerankRetriever takes a `model_factory` rather than an already-
  instantiated reranker. The factory is only called on the first
  `retrieve`, and the loaded model is cached for the retriever's lifetime
  — this satisfies "load on demand, not at startup" without hard-coding
  the BGE choice (slice 06's `Embedder` interface will follow the same
  factory pattern).
- The Trace gets a `retriever` column (migration `0003_traces_add_retriever`,
  default `"dense"` for backwards compatibility). Sub-stage timings
  (embed_query, dense_search, encode_sparse, sparse_search, fuse, rerank)
  are recorded directly as first-class Trace stages; the outer "retrieve"
  envelope from slice 03 is removed because the sub-stages already capture
  the same wall-clock cost without double-counting.
- React: a `<select aria-label="retriever">` in the Chat page, persisted
  in component state (no URL state yet). The Trace page renders the
  retriever next to the stage timeline header.

TDD: 10 retriever unit tests (Dense, BM25, RRF, Hybrid, two for Rerank,
encoder, identical-shape across all four). Smoke tests at the FastAPI
layer cover the new `retriever` param + sparse-vector ingestion (3 new
tests).

Feedback loops: `pytest` → 52/52 green; `npm run typecheck` clean;
`npm run test` → 9/9 green. End-to-end run against live Qdrant /
Ollama not performed in sandbox; the new sparse-collection schema means
existing local Qdrant collections (if any) will need to be dropped on
first run.

Files changed:
- benchrag/retrieval/{__init__,base,dense,bm25,fusion,hybrid,rerank,sparse}.py
  — new package
- benchrag/store/qdrant.py — named dense + sparse vectors, search_sparse
- benchrag/store/db.py — migration 0003_traces_add_retriever
- benchrag/traces/{models,service}.py — Trace.retriever field
- benchrag/api/ingest_query.py — _build_retriever, sparse ingest, retriever
  param, surfaces retriever in response + trace
- tests/test_retrievers.py — new (10 tests)
- tests/test_api_smoke.py — fakes updated; bm25 + hybrid + sparse-ingest
  smoke tests added
- web/src/lib/api.ts — RetrieverName, RETRIEVERS list, retriever in query
  + Trace types
- web/src/pages/Chat.tsx — retriever dropdown
- web/src/pages/Trace.tsx — retriever shown next to stage timeline
- web/src/pages/{Chat,Trace}.test.tsx — updated + new retriever-forwarding test

Next: unblocks 12 (sweep planner needs Retriever to be a benchmark axis).
