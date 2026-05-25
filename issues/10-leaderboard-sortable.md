# 10 — Leaderboard with sortable columns

**Status:** needs-triage
**Type:** AFK

## What to build

The per-dataset leaderboard: list all stored `Result` rows for a dataset as a
sortable table. Becomes the headline view.

- `GET /datasets/:id/results` returns all `Result` rows + their approach
  tuples.
- React Leaderboard page:
  - Dataset selector at top
  - Table columns: approach (split into the five axis values), recall@5, MRR,
    nDCG, faithfulness, answer-relevancy, citation-accuracy, p50 ingest, p50
    query (with embed / retrieve / rerank / generate sub-columns), p95 query,
    $/query
  - Sortable on any column
  - Clicking a row navigates to a sample Trace from that approach's eval
- No composite SCORE column yet (that comes in slice 11).

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Leaderboard renders all Results for a selected dataset
- [ ] All columns are sortable
- [ ] Per-stage latency columns show p50 and p95
- [ ] Clicking a row navigates to a Trace from that approach
- [ ] Empty state ("no results yet, run an eval") is handled

## Blocked by

- 09-qa-eval-harness.md
