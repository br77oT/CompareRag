# 22 — Sweep executor should accept a `judge` override

**Status:** in-progress
**Type:** AFK

## What to build

Issue #09's HITL-resolved spec says the judge LLM is *"configurable per
eval run"*. The eval endpoint honours this — `EvalRunRequest.judge` is
optional and falls back to `DEFAULT_JUDGE_ID`. The **sweep** executor
does not: `_build_cell_runner` in `benchrag/api/sweeps.py` (~line 413)
constructs `EvalRunRequest` with **no** `judge` field, so every cell
silently uses `ollama:qwen2.5:14b-instruct` regardless of what the
operator might want.

This bites in two real ways:

1. Operators who don't have `qwen2.5:14b-instruct` pulled locally see
   every cell fail with `OllamaModelMissingError`. There's no way to
   pick a different judge through the API short of pulling the 14b
   model or editing source.
2. Operators who want to deliberately **introduce or break** the
   judge-bias flag (e.g. run with `ollama:qwen2.5:7b-instruct` as both
   judge and generator to see the ⚠ on every row, or with
   `openai:gpt-4o-mini` as judge to clear the flag) can't.

### Fix

- Add an optional `judge: str | None` field to `SweepPlanRequest`
  (planner ignores it; the value is just stored on the `Sweep` row).
- Add `judge: str | None` to the `Sweep` SQLite schema (migration).
- `_build_cell_runner` reads the sweep row's `judge` and forwards it
  into every `EvalRunRequest`. `None` keeps today's behaviour
  (default).
- React Sweep page: a "Judge" select alongside the axis selects,
  pre-populated from `/generators` (judge is a `Generator`; the
  dropdown reuses the existing list). Default `None` → "default judge".

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] `Sweep` SQLite row gains a nullable `judge` column (migration
      ships with this slice)
- [ ] `POST /datasets/{id}/sweeps/plan` and `POST /datasets/{id}/sweeps`
      accept an optional `judge` and the latter persists it on the row
- [ ] Cell runner forwards the sweep's `judge` into every
      `EvalRunRequest`; `None` falls back to `DEFAULT_JUDGE_ID`
- [ ] React Sweep page renders a Judge select; selection round-trips
      via the API
- [ ] Unit test for the cell runner: judge propagates from sweep row
      to `EvalRunRequest`
- [ ] Smoke test for the sweep create + run path with an explicit judge

## Blocked by

- 09-qa-eval-harness.md (done — defines `EvalRunRequest.judge` already)
- 12-sweep-planner-and-estimate.md (done)
- 13-sweep-executor-sse-cancel.md (done)

## Notes

Discovered during the first real sweep against the `dpr-sweep-demo`
dataset (2026-05-27). Initial cells failed because the 14b judge
wasn't pulled locally; pulling unblocked the run, but the inability
to pick the judge per sweep is still a real gap.
