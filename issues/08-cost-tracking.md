# 08 — Cost tracking via static price table

**Status:** needs-triage
**Type:** AFK

## What to build

Capture per-API-call token counts at the `Generator` and `Embedder` interface
boundaries and convert to dollar cost via a checked-in static price table.

- `data/prices.json` (checked in): list of
  `{provider, model, input_per_1m, output_per_1m, dated_as_of}`.
- Generator and Embedder interface contracts updated to return token counts
  per call.
- Per-query cost computed and stored on the Trace (and later on QueryCell).
- React Trace page displays cost with the "prices as of <date>" disclaimer.
- Local generators / embedders have cost = $0.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Each call to OpenAI / Anthropic / Cohere records input + output token
      counts
- [ ] Cost in USD computed and stored per Trace
- [ ] Local pipelines record cost as $0
- [ ] Static price table covers all enabled cloud models
- [ ] Trace page shows cost with the "prices as of <date>" disclaimer

## Blocked by

- 03-trace-per-stage-timings.md
- 05-generator-axis.md
- 06-embedder-axis.md
