# 13 — Sweep executor + SSE live updates + cancel

**Status:** needs-triage
**Type:** AFK

## What to build

Execute a queued Sweep: a background asyncio worker runs ingestions and query
cells, ordering work to maximize Ollama's VRAM cache hits. The React app shows
live progress via SSE; cancellation is supported.

- `SweepExecutor`: state machine per cell
  (`queued → running → done | failed | cancelled`); cells in `running` on
  FastAPI restart are reaped and re-queued.
- Cell ordering: group consecutive cells by generator model so Ollama reuses
  its in-VRAM cache rather than reloading from disk. Cloud-generator cells
  can be interleaved with local-GPU cells via asyncio (cloud API calls don't
  contend for VRAM).
- `POST /sweeps/:id/run` kicks off execution.
- `POST /sweeps/:id/cancel` sets status to `cancelling`.
- `GET /sweeps/:id/events` SSE stream emits events as JSON payloads:
  - `cell_started`: `{cell_id, approach: {ingest, chunk, embed, retrieve,
    generate}, started_at}`
  - `stage_completed`: `{cell_id, stage_name, duration_ms, completed_at}`
  - `cell_done`: `{cell_id, result_summary: {qa_score, connection_score,
    claim_score, total_latency_ms, cost_usd}, completed_at}`
  - `cell_failed`: `{cell_id, error_class, error_message, completed_at}`
  - `sweep_done`: `{sweep_id, total_cells, succeeded, failed,
    total_runtime_ms, total_cost_usd, completed_at}`
- React: Sweep Run page renders the cells as a live timeline (colored by
  status, per-stage durations shown as they accumulate); "Cancel" button.
- Cells write `Result` rows just like single-approach evals do, so the
  leaderboard fills in live.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Worker executes queued cells and updates SQLite state
- [ ] Cells using the same generator model run consecutively (verifiable from
      `Result.started_at` ordering)
- [ ] SSE stream emits cell lifecycle events; React app updates live
- [ ] Cancel button stops the sweep after the current cell completes
- [ ] On FastAPI restart, running cells are reaped and re-queued without
      manual intervention
- [ ] State machine is unit-tested with fake cells

## Blocked by

- 12-sweep-planner-and-estimate.md
