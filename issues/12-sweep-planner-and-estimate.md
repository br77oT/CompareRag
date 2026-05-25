# 12 — Sweep planner + pre-run estimate

**Status:** needs-triage
**Type:** AFK

## What to build

Define a "sweep" as a cross-product of axis variants against a dataset. The
planner deduplicates ingestion, computes runtime and cost estimates, and
presents them for confirmation before any work runs.

- `Sweep`, `QueryCell` models in SQLite.
- `SweepPlanner.plan(spec, dataset) -> Plan`:
  - enumerates the cross-product of selected axis values
  - groups cells by `(parser, chunker, embedder)` into unique
    `IngestionRun`s; checks which are cached vs new
  - estimates runtime per cell from prior `Trace` data (or runs a small
    calibration if none exists)
  - estimates cost per cell from cloud token usage and the static price table
- `POST /sweeps/plan { dataset_id, axes: {parser:[...], chunker:[...],
  embedder:[...], retriever:[...], generator:[...]} }` returns the Plan
  without executing.
- React: New Sweep page with multi-select per axis. On "Plan" click, shows:
  cells × unique ingestions, total runtime estimate, total cost estimate,
  breakdown by axis. "Confirm and run" creates the Sweep + its QueryCells in
  `queued` state (execution comes in slice 13).

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Planner deduplicates ingestion configs correctly (unit-tested)
- [ ] Estimate breakdown shows: unique ingestions, total cells, cached cells,
      runtime estimate, cost estimate
- [ ] New Sweep page renders the estimate before confirmation
- [ ] Confirming creates a Sweep with all QueryCells in `queued` state

## Blocked by

- 04-retriever-axis.md
- 05-generator-axis.md
- 06-embedder-axis.md
- 07-chunker-and-content-addressed-collections.md
- 08-cost-tracking.md
- 09-qa-eval-harness.md
