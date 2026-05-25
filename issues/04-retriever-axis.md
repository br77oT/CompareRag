# 04 — Retriever axis: Dense, BM25, Hybrid, HybridRerank

**Status:** needs-triage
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

- [ ] All four retrievers are selectable and return results
- [ ] Ingestion produces both dense and sparse vectors in Qdrant
- [ ] Rerank cross-encoder loads on demand, not at startup
- [ ] `RetrievalResult` shape is identical across all four implementations
- [ ] Unit tests cover ranking and fusion behavior using a fake vector store

## Blocked by

- 01-walking-skeleton.md
