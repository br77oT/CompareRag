# 07 — Chunker registry + content-addressed Qdrant collections

**Status:** needs-triage
**Type:** AFK

## What to build

Add a `Chunker` registry with multiple chunking strategies, and make Qdrant
collections content-addressed so the same `(dataset, parser, chunker,
embedder)` tuple is ingested at most once. See ADR 0002.

- `Chunker` interface + implementations:
  - `StructureAwareChunker` (existing, from slice 01)
  - `FixedTokenChunker(size, overlap)`
  - `SemanticChunker` — splits on paragraph boundaries (double-newline or
    Docling-detected paragraph break), then merges adjacent paragraphs up to
    a token budget. No embedder dependency.
- Add `IngestionRun` model in SQLite: `id`, `dataset_id`, `parser`,
  `chunker_config`, `embedder`, `content_hash`, `collection_name`, `status`,
  per-stage timings.
- Collection naming:
  `{dataset_id}__{sha1(parser + chunker_config + embedder)}` truncated.
- Ingestion request:
  `POST /datasets/:id/ingest { parser, chunker, embedder }`. If an
  `IngestionRun` with matching `content_hash` exists in `done` state, reuse
  the collection and skip re-ingestion; otherwise create a new
  `IngestionRun` and ingest.
- React: ingestion form exposes parser / chunker / embedder selectors; a
  "Cached" indicator appears for combinations that already exist.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Same (parser, chunker, embedder) tuple for the same dataset reuses an
      existing collection without re-ingesting
- [ ] Different chunker_config produces a different collection
- [ ] React shows when an ingestion config is cached vs new
- [ ] `IngestionRun` table tracks per-stage timings
- [ ] Unit tests for chunking strategies (structure-aware splitting, token
      cap, overlap)

## Blocked by

- 02-dataset-noun.md
- 06-embedder-axis.md
