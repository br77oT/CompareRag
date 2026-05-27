# 21 — Ingestion cache should verify the Qdrant collection exists

**Status:** done
**Type:** AFK

## What to build

`POST /datasets/{id}/ingest` short-circuits with `cached: true` when an
`IngestionRun` row for the same `(parser, chunker, embedder, vector_store,
content_hash)` tuple exists in SQLite — but it does **not** verify the
underlying vector-store collection actually exists. When the SQLite row
and the vector-store state get out of sync (container reset, dataset id
collision after a wipe, manual collection delete), the next query call
fails with a `404 Not Found` from Qdrant ("Collection `…` doesn't
exist!").

Reproduction (during this session's sweep run):

1. Ingest a PDF; row written, Qdrant collection `dataset_<id>__<hash>` created.
2. Drop the Qdrant collection (or delete and recreate the dataset row
   under a different id, leaving the old collection orphaned).
3. Re-ingest the same PDF for the same dataset.
   - Server responds `200 {"cached": true, ...}` — even though the
     collection is gone.
4. Query the dataset → `500 UnexpectedResponse: 404 (Not Found)`.

### Fix

`benchrag/api/ingest_query.py` (the `/ingest` handler) checks for a cached
`IngestionRun` and returns immediately on hit. Add a thin
`store.collection_exists(name) -> bool` probe before the early return:

- If row exists **and** collection exists → return cached as today.
- If row exists **but** collection missing → fall through and re-create
  the collection + re-embed the chunks. Update the existing row's
  `created_at` (or insert a fresh row — pick one and document it). Log a
  warning so operators notice the drift.

The fix lives entirely in the `/ingest` path. `VectorStore` already has a
`drop_collection` / `ensure_collection` shape — adding `collection_exists`
fits the same interface and is cheap (single HTTP HEAD-equivalent for
Qdrant; same for Pinecone).

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [x] `VectorStore` protocol gains `collection_exists(name) -> bool`;
      implemented for `LocalQdrantStore`, `QdrantCloudStore`,
      `PineconeStore`, and the test fake
- [x] `/ingest` returns `cached: true` **only** when both the SQLite row
      and the collection are present
- [x] When the row is present but the collection is gone, `/ingest`
      re-embeds and returns `cached: false` with a log warning
- [x] Unit test against a fake store that drops the collection between
      ingest calls
- [x] Smoke test at the FastAPI layer covers the drift case

## Blocked by

- 07-chunker-and-content-addressed-collections.md (done — defined the
  cache key)

## Notes

Discovered during the first real sweep against the `dpr-sweep-demo`
dataset (2026-05-27). Stale Qdrant state from a prior session caused
all retrievers to fail with the 404 mentioned above until the dataset
was recreated under a new id.
