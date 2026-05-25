# 15 — Cloud vector store axis (Qdrant Cloud, Pinecone)

**Status:** needs-triage
**Type:** AFK

## What to build

Extract `VectorStore` as an interface and add cloud backends (Qdrant Cloud,
Pinecone) so the vector store becomes a benchmark axis.

- `VectorStore` interface:
  - `upsert(collection, chunks)`
  - `search_dense(...)`
  - `search_sparse(...)`
  - `delete_collection(...)`
- Implementations:
  - `LocalQdrantStore` (extracted from current code)
  - `QdrantCloudStore`
  - `PineconeStore`
- Connection config via env vars (`QDRANT_CLOUD_URL`,
  `QDRANT_CLOUD_API_KEY`, `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`); missing
  config disables that variant.
- Content-addressed collection naming generalized so each `VectorStore` impl
  maps `{dataset_id}__{ingest_config_hash}` to its native collection / index
  identifier.
- Sweep planner exposes `vector_store` as an additional axis selector.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] All three vector stores satisfy the same VectorStore interface
- [ ] Ingest + query round-trips cleanly against each
- [ ] Missing cloud credentials disable the corresponding axis variant
- [ ] Sweep planner includes vector_store in axis selection

## Blocked by

- 01-walking-skeleton.md
