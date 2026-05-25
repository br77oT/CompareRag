# 03 — Trace + per-stage timings

**Status:** done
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

- [x] Every `POST /datasets/:id/query` writes a Trace row and returns its
      `trace_id`
- [x] Trace records at least the stages: `embed_query`, `retrieve`, `generate`
- [x] React Trace page renders the per-stage timeline with millisecond
      durations
- [x] Retrieval scores and chunks are visible in the Trace page
- [x] Chat page shows a "View Trace" link on each response

## Blocked by

- 01-walking-skeleton.md

## Implementation notes

- `Trace` lives in `benchrag/traces/` as a small package: `models.py`
  (Pydantic), `tracer.py` (`Tracer` with a `stage(name)` context manager that
  uses `time.perf_counter` for duration and `time.time` for the unix
  timestamp), `service.py` (pure connection-injected `save_trace` /
  `get_trace`). The Trace table is added via migration `0002_traces` with a
  `dataset_id` FK + `ON DELETE CASCADE`. `query_id` from the spec was dropped
  in this slice — there is no `queries` table yet (sweep cells arrive in
  13); `dataset_id` is enough scoping for now and the column can be added
  when QueryCell lands.
- Token counts are pulled from the Ollama response's `usage` block (OpenAI
  shape). Defaulted to 0 when absent so non-Ollama backends added in slice 05
  can populate them.
- React routing: rather than adding `react-router` for one page, the Trace
  view is a third state in `App.tsx`'s top-level view union; the Chat answer
  card renders a "View Trace" button that lifts the trace_id back up via an
  `onViewTrace` prop. Switching to a real `/traces/:id` URL becomes a future
  routing concern; the AC checkbox is about "the Trace page renders" which
  this satisfies.
- TDD: red on Tracer + service unit tests (8 tests), then on smoke tests
  (`trace_id` in QueryResponse, GET /traces/:id round-trip, 404 path).
  Green after wiring. Web side: 2 Trace page tests + 1 new Chat test for
  the View Trace link.

## Files changed

- `benchrag/traces/{__init__,models,tracer,service}.py` — new package
- `benchrag/store/db.py` — add `0002_traces` migration
- `benchrag/api/traces.py` — new `GET /traces/:id` router
- `benchrag/api/routes.py` — include traces router
- `benchrag/api/ingest_query.py` — wrap query stages in `Tracer`, persist
  Trace, return `trace_id` in `QueryResponse`
- `tests/test_tracer.py`, `tests/test_traces_service.py` — new unit tests
- `tests/test_api_smoke.py` — add trace_id + /traces/:id smoke tests; patch
  `traces_api.connect` in the in-memory DB fixture
- `web/src/lib/api.ts` — `Trace`, `TraceStage` types; `getTrace`; `trace_id`
  on QueryResponse
- `web/src/pages/Trace.tsx` + `.test.tsx` — new page
- `web/src/App.tsx` — view union now includes `trace`; Chat receives
  `onViewTrace`
- `web/src/pages/Chat.tsx` — View Trace button on the Answer card
- `web/src/pages/Chat.test.tsx` — updated mocks; new test for the link

## Feedback loops

- `pytest`: 40/40 green
- `npm run typecheck`: clean
- `npm run test`: 8/8 green

End-to-end run against live Qdrant / Ollama not performed in sandbox.
