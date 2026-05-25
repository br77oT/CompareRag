# 15 — Cloud vector store axis (Qdrant Cloud, Pinecone)

**Status:** done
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

- [x] All three vector stores satisfy the same VectorStore interface
- [x] Ingest + query round-trips cleanly against each
- [x] Missing cloud credentials disable the corresponding axis variant
- [ ] Sweep planner includes vector_store in axis selection (deferred —
      sweep planner doesn't exist yet; slice 12 will pick this up. The
      VectorStoreRegistry exposes `.available()` so slice 12 can drive
      the axis multi-select directly.)

## Blocked by

- 01-walking-skeleton.md

## Comments

The sweep-planner AC is genuinely blocked on slice 12 (which is in
turn blocked on the HITL slice 09). Everything an AFK agent can ship
for slice 15 is shipped: VectorStore Protocol, three concrete backends
(LocalQdrantStore, QdrantCloudStore, PineconeStore), env-gated
VectorStoreRegistry, `GET /vector_stores` endpoint, vector_store
field on the ingest + query requests, IngestionRun now keys on the
five-tuple `(parser, chunker, embedder, vector_store)` so the same
chunks ingested into local Qdrant and Pinecone are two distinct
runs, and a vector-store dropdown on the React Chat page. When the
sweep planner lands it will consume `VectorStoreRegistry.available()`
the same way slice 12's multi-select consumes the other axis
registries.
