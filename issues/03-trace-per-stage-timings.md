# 03 — Trace + per-stage timings

**Status:** needs-triage
**Type:** AFK

## What to build

Every query (eval or interactive) emits a structured `Trace` recording
per-stage durations, retrieval scores, the assembled prompt, token counts, and
the generated answer. A React drilldown page renders one trace.

- `Trace` model in SQLite: `id`, `query_id`, `stages` (JSON list of
  `{stage_name, started_at, duration_ms, ...}`), `retrieval_results` (JSON),
  `prompt`, `prompt_tokens`, `completion_tokens`, `created_at`.
- `Tracer` class wraps the query path: starts and stops timers per stage,
  captures retrieval scores and the assembled prompt.
- Query response includes `trace_id`. `GET /traces/:id` returns the full
  Trace.
- React Trace page at `/traces/:id`: stage timeline (Gantt-style), retrieval
  scores table, prompt + tokens + answer.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Every `POST /datasets/:id/query` writes a Trace row and returns its
      `trace_id`
- [ ] Trace records at least the stages: `embed_query`, `retrieve`, `generate`
- [ ] React Trace page renders the per-stage timeline with millisecond
      durations
- [ ] Retrieval scores and chunks are visible in the Trace page
- [ ] Chat page shows a "View Trace" link on each response

## Blocked by

- 01-walking-skeleton.md
