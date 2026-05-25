# 17 — Datasets UI: view and edit golden data

**Status:** needs-triage
**Type:** AFK

## What to build

React surfaces for viewing and editing the golden eval data (QA, Connections,
Claims) per dataset, and a button to trigger synthetic QA generation.

- Datasets page gains a "Golden Data" tab per dataset.
- Three sub-tabs: QA, Connections, Claims. Each shows the list of golden
  entries with inline edit / add / delete.
- "Generate synthetic QA" button calls the existing CLI generator via an API
  endpoint, with a configurable `n` parameter.
- Edits persist to the on-disk golden JSON files
  (`data/datasets/<name>/golden/*.json`).

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Operator can view all golden entries per dataset across the three
      dimensions
- [ ] Operator can add, edit, and delete entries in each dimension
- [ ] Synthetic QA generation is triggerable from the UI (with `n` parameter)
- [ ] Edits round-trip to the on-disk JSON files

## Blocked by

- 09-qa-eval-harness.md
- 14-connections-and-claims-dimensions.md
