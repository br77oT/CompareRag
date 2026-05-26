# Issues

Per-slice implementation tickets for BenchRag. Designed to be picked up by an
autonomous loop (Ralph) or by a human one at a time.

Source of truth for *what* to build is in [`../prd.md`](../prd.md); for *why*
in [`../docs/design-notes.md`](../docs/design-notes.md) and
[`../docs/adr/`](../docs/adr/).

## Status field

Each ticket has a `Status:` line near the top. Allowed values:

| Status | Meaning |
|---|---|
| `needs-triage` | Newly created; not yet reviewed. Agents may still pick it up if there is no human gating step. |
| `ready` | Triaged, no blockers, agent should pick this next. |
| `in-progress` | Agent has started this ticket. Do not pick up. |
| `done` | Acceptance criteria all checked. Merged. |
| `blocked` | Agent could not complete; see the `## Comments` section for what's needed. |

## Pick-next rule

The agent (or loop) picks the **lowest-numbered ticket** where:

1. `Status` is not `done` or `in-progress`.
2. Every "Blocked by" reference resolves to a ticket with `Status: done`.

If no such ticket exists, the loop is finished (or every remaining ticket is
genuinely blocked).

## Status transitions

- **On pick-up:** change `Status` to `in-progress`. Commit this change as
  the first commit of the ticket's branch so concurrent loops can see it.
- **On completion:** change `Status` to `done` and tick every acceptance
  criterion in the file.
- **On block:** change `Status` to `blocked` and append a `## Comments`
  section explaining what's needed (missing decision, broken dependency,
  unclear spec).

## Ticket structure

Each ticket has these sections:

- **What to build** — the spec, end-to-end behavior.
- **Approach** — TDD red-green-refactor; tests-first for deterministic
  logic. See PRD §Testing Decisions for what to test and what to leave
  alone.
- **Acceptance criteria** — what "done" looks like, as a checklist.
- **Blocked by** — prior tickets that must be `done` first.

## Dependency graph at a glance

Critical path (longest chain): `01 → (02 ∥ 03) → 09 → 10 → 11 → 12 → 13`.

Parallel branches:
- Once **01** is done: 02, 03, 04, 05, 06, 15 can all start in parallel.
- Once **03** is done: 16 (hover-PDF) opens.
- Once **02 + 06** are done: 07 opens.
- Once **03 + 05 + 06** are done: 08 opens.
- Once **09** is done: 14 opens.
- Once **09 + 14** are done: 17 opens.
- Once all of 04, 05, 06, 07, 08, 09 are done: 12 opens.

## Code-review note

Slices 01, 09, 14 made architecturally load-bearing choices (golden schemas,
metric math, judge-bias rules). They are now `Type: AFK` because all design
decisions are baked into the ticket text, but human code review on their
PRs should be extra careful — these contracts are expensive to change once
goldens or `Result` rows exist on disk.
