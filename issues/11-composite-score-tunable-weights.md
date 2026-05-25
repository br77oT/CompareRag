# 11 — Composite SCORE with tunable weights

**Status:** needs-triage
**Type:** AFK

## What to build

Add a composite SCORE column on the leaderboard, computed as a weighted sum of
normalized metric scores, with operator-tunable weight sliders.

- Score formula: `sum(weight_i × normalize(metric_i))` over the visible
  metrics + latency and cost penalties.
- Default weights (operator can re-tune via sliders; persisted per dataset
  in localStorage):
  - `recall@5`: 0.15
  - `MRR`: 0.10
  - `nDCG@5`: 0.10
  - `faithfulness`: 0.15
  - `answer_relevancy`: 0.10
  - `citation_accuracy`: 0.10
  - `connection_score`: 0.10
  - `claim_score`: 0.10
  - `latency_penalty`: -0.05 (normalized; higher latency reduces SCORE)
  - `cost_penalty`: -0.05 (normalized; higher cost reduces SCORE)
- React: "Weights" panel on the Leaderboard page with one slider per metric +
  latency + cost.
- Sliding any weight re-ranks the table live (client-side computation; no
  server round-trip).
- Weights persist in localStorage per dataset.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] SCORE column appears as the leftmost data column on the leaderboard
- [ ] Sliders change weights and re-rank immediately
- [ ] Reset button restores default weights
- [ ] Weight choices persist across reloads (per dataset)

## Blocked by

- 10-leaderboard-sortable.md
