# 06 — Embedder axis: local BGE + OpenAI + Cohere

**Status:** needs-triage
**Type:** AFK

## What to build

Refactor embedding behind an `Embedder` interface and add cloud backends
(OpenAI, Cohere) alongside local BGE variants.

- `Embedder` interface: `embed(texts) -> vectors`, with `dimension` and `id`
  properties.
- Implementations:
  - `BGEEmbedder` — local sentence-transformers
    (BGE-large, BGE-small as configs)
  - `OpenAIEmbedder` — `text-embedding-3-small`, `text-embedding-3-large`
  - `CohereEmbedder` — `embed-v3`
- API keys read from env vars (`OPENAI_API_KEY`, `COHERE_API_KEY`); missing
  key disables.
- Ingestion path takes an `embedder` parameter (selectable per ingestion).
- Querying uses the same embedder the corpus was ingested with (looked up via
  dataset/collection metadata).

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] All three embedder backends embed a known text and produce vectors of
      the expected dimension
- [ ] Ingestion records which embedder was used so query-time embedding
      matches
- [ ] Missing API keys disable cloud embedders gracefully
- [ ] Embedder selection is exposed in the ingestion API

## Blocked by

- 01-walking-skeleton.md
