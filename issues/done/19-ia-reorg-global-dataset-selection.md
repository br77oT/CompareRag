# 19 — IA reorg: global dataset selection + Ingest / Goldens rail items

**Status:** done
**Type:** AFK

## What to build

Restructure the app shell so a **selected dataset** is global state shared
across the rail, the page header, and the browser title. Split the
monolithic Chat page into separate **Ingest** and **Chat** rail items, and
add a **Goldens** rail item (gated placeholder until #17 lands).

### Why

Today's Chat page is a wall of two unrelated workflows — "ingest a PDF" and
"ask a question" — that happen to share the same chunker / embedder /
vector_store selects. The selects exist twice in spirit (once for ingest,
once to find the cached ingestion at query time). Splitting them clarifies
the verb (ingest *vs* ask) and replaces the three-select dance with a
single "Ingestion" dropdown listing actual done ingestions.

The dataset is also implicitly the unit of work — every dataset-scoped page
should know which dataset is active without re-selecting. Promoting it to
global state is what makes the split feasible.

### Global selected dataset

- New piece of app state: `selectedDataset: Dataset | null`.
- Persisted in `localStorage` under `benchrag.dataset.selected`
  (just the dataset id; the row is fetched on boot).
- Set by the **Select** button on the Datasets list. After setting:
  - Auto-navigate to **Ingest** if the dataset has zero done ingestions,
    else to **Chat**. (Avoids the dead-end of landing on a Chat page that
    can't ask anything yet.)
- Cleared by:
  - Deleting the selected dataset.
  - A new "Clear selection" affordance in the rail header (small × on the
    dataset chip).

### Rail layout

```
[BenchRagMark]                      ← brand (existing)

[dataset name chip]   ← when selected; empty/placeholder otherwise
Datasets              ← always enabled
─────
Ingest                ← dataset-scoped: disabled if no dataset
Goldens               ← dataset-scoped: disabled if no dataset
Chat                  ← dataset-scoped: disabled if no dataset *or* no ingestion
Trace                 ← existing: disabled if no trace has been viewed
─────
Settings              ← bottom (existing)
```

- **Disabled vs hidden**: dataset-scoped rail items always render but are
  visually muted + non-clickable until a dataset is selected. (Mirrors the
  existing Trace-when-no-trace pattern.)
- **Rail header dataset chip**: shows the dataset name when selected. When
  the rail is collapsed (64 px), it shrinks to just the dataset's first
  letter in a small `primary-soft` pill; tooltip on hover shows the full
  name. When expanded (208 px), shows the full name truncated to width.
- **Window title**: `{dataset name} · {page} — BenchRag` when a dataset is
  selected; `BenchRag — {page}` otherwise. Page is "Datasets", "Ingest",
  "Goldens", "Chat", or "Trace #N".

### Ingest page

Move today's Chat "1. Ingest a PDF" section into its own page.

- Chunker / Embedder / Vector store selects (existing semantics).
- PDF path input.
- "Ingest" button + status line.
- Cached-tuple badge stays — flags when the chosen tuple has already been
  ingested for this dataset.
- Below: a list of existing done ingestions for the dataset, with the same
  per-run stat grid the Datasets page already shows (factor out
  `DatasetIngestionStats` into a shared component).

### Chat page (post-reorg)

- Question input + Ask button (existing).
- **Ingestion** dropdown replacing the three ingest-config selects. Lists
  done ingestions for the dataset as `{chunker} · {embedder} · {vector_store}`.
  Defaults to the most recent. Disabled with "Ingest something first →"
  link when there are no done ingestions.
- Retriever + Generator selects (existing semantics).
- Answer + Sources block (existing).
- **Disabled state**: if no ingestion exists, the whole "Ask" form is
  disabled and a callout points to Ingest.

### Goldens page

- New rail item, dataset-scoped.
- For this slice: a placeholder with the empty state described in #17 —
  "No goldens yet. The QA generator (slice 09) will populate these.
  See #09 / #17."
- The actual viewer + editor stays as #17 (now updated to "rail item, not
  sub-tab").

### Browser title hook

A small hook in `App.tsx` that sets `document.title` reactively as
`{dataset name} · {page} — BenchRag` based on the current view +
selected dataset.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

Backend: **no API changes needed.** All endpoints already accept the
required params (dataset id in the URL; chunker / embedder / vector_store
as optional body fields). The "list done ingestions" data is already
served by `GET /datasets/:id/ingestions`.

## Acceptance criteria

- [x] Selecting a dataset persists to localStorage and survives reload
- [x] Rail header chip shows the selected dataset name; collapsed-rail
      first-letter pill is deferred (see Notes — the rail is not
      collapsible in this slice)
- [x] Clicking Select auto-navigates to Ingest (no ingestions) or Chat
      (has ingestions)
- [x] Ingest is its own rail item; today's "1. Ingest a PDF" section is
      removed from Chat
- [x] Chat shows a single "Ingestion" dropdown listing existing done
      ingestions; defaults to the most recent
- [x] When the dataset has zero done ingestions, the Chat Ask form is
      disabled with a callout linking to Ingest
- [x] Goldens rail item exists, dataset-scoped, renders the documented
      placeholder pending #17
- [x] Ingest / Goldens / Chat are disabled (not hidden) when no dataset
      is selected; Trace's disabled rules are unchanged
- [x] Document title reflects `{dataset} · {page} — BenchRag`
- [x] Deleting the selected dataset clears the global selection
- [x] Datasets-page tests (existing 2 → 4) and Chat-page tests (existing
      11 → 9 + 4 in Ingest.test.tsx) updated for the new structure; the
      three ingest-on-Chat scenarios were moved into the new Ingest test
      file rather than deleted

## Blocked by

(none — pure frontend reshuffle on existing endpoints)

## Notes

- The Goldens *content* (list of QA / Connections / Claims, add / edit /
  delete) is still #17. This slice just creates the rail item + empty
  state so #17 can fill it in without a second IA conversation.
- #18 (Compare retrievers) is independent — works before or after this
  slice. If #18 lands first, #19 just preserves the Compare button in the
  reorganised Chat page.
- The retriever / generator selects stay on Chat. They are query-time
  choices, not ingest-time choices.
