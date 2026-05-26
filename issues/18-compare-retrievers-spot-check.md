# 18 — Compare retrievers: ad-hoc spot-check in Chat

**Status:** in-progress
**Type:** AFK

## What to build

A Chat-page affordance that runs the same question against all four built-in
retrievers (`dense`, `bm25`, `hybrid`, `hybrid_rerank`) and renders the
results side-by-side. This is a **spot-check workflow**, distinct from the
eval-aggregate comparison the leaderboard (#10) provides — no golden data
required, no generation, just "which retriever found the right chunks for
this one question?"

### Scope (HITL-resolved)

- **Retrieval only, no generation.** Running 4× generation per spot-check
  would ~4× the cost and conflate retrieval quality with generator behavior.
  If a column looks promising, the operator re-Asks with that retriever
  selected to see the answer.
- **Strategy axis only.** "Retrieval techniques" in this slice means the 4
  `RetrieverName` variants. The vector-store sub-axis (local_qdrant /
  qdrant_cloud / pinecone) is **not** fanned out — vector-store comparison
  is a sweep concern, handled by #12/#13.
- **In-Chat toggle**, not its own rail item — same dataset selector, same
  ingestion selector, same question box. Avoids duplicating Chat plumbing
  on a parallel page.

### Backend

- New endpoint: `POST /datasets/:id/retrieve_compare` with body
  `{ question, retrievers: RetrieverName[], chunker?, embedder?, vector_store? }`.
- Server runs each retriever sequentially (cross-encoder reuse: load
  `hybrid_rerank`'s model once if it's in the list) and returns:
  ```json
  {
    "question": "...",
    "results": [
      {
        "retriever": "dense",
        "hits": [{ "chunk_id": "c_42", "score": 0.87, "text": "...",
                   "heading_path": [...], "page": 3,
                   "doc_id": "...", "bbox": [...] }, ...],
        "stage_timings": [{ "stage_name": "embed_query", "duration_ms": 12 }, ...],
        "trace_id": 123
      },
      ...
    ]
  }
  ```
- Each retrieval call still writes its own `Trace` row (with no prompt /
  answer / generation timings — those are null). This keeps Trace as the
  single source of truth for "this query happened" and lets the operator
  drill into any column's trace.

### UI — Chat page

- Add a secondary button next to **Ask**: **Compare retrievers**.
  Same question box, same Ingestion dropdown.
- On click:
  - Shows a 4-column grid below the Ask form. Each column is headered with
    the retriever label (`Dense`, `BM25`, `Hybrid (RRF)`, `Hybrid + Rerank`).
  - Each column lists the top-k hits as compact cards: chunk_id chip
    (existing `CitationChip` — hover-PDF preview reused), score, page +
    heading, snippet.
  - Per-column footer: total retrieval time (sum of stage_timings) + a
    "View trace" link.
- 4 columns on lg+ screens; on md it wraps to 2×2; on sm it stacks.
- Loading state: one skeleton column per retriever, replaced as each
  retriever's result lands (server is sequential; the UI can still progress
  incrementally if we choose streaming later — out of scope here, do a
  single request).

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] `POST /datasets/:id/retrieve_compare` returns one `RetrievalResult`
      per requested retriever, with hits + stage_timings + trace_id
- [ ] Cross-encoder is loaded at most once per request even when
      `hybrid_rerank` is in the list
- [ ] Each retrieval call writes a `Trace` row (no generation fields)
- [ ] Chat page "Compare retrievers" button renders a 4-column result grid
      with chunk_id, score, heading, snippet, citation chip, retrieval time
- [ ] Each column links to its trace via the existing Trace page
- [ ] Grid is responsive: 4 cols (lg) → 2×2 (md) → stacked (sm)
- [ ] Disabled when no dataset is selected or no ingestion is chosen
- [ ] Smoke test at the FastAPI layer covers the new endpoint
- [ ] Frontend test for the Compare button + grid rendering with a stubbed
      response

## Blocked by

- 04-retriever-axis.md (done — provides the 4 retrievers + uniform
  `RetrievalResult` shape this slice composes)

## Notes

- Independent of #19 (IA reorg). The Compare button is additive to whatever
  Chat layout is in place — works on today's Chat *and* on post-#19 Chat.
- Does **not** subsume the leaderboard's retriever comparison: that one is
  aggregate-across-goldens, this one is single-question.
