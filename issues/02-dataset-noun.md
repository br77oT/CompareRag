# 02 — Dataset noun + CRUD

**Status:** needs-triage
**Type:** AFK

## What to build

Introduce `Dataset` as the unit of corpus organization. SQLite-backed CRUD with
a React page to list and create datasets. Ingestion and querying become scoped
to a dataset.

- `Dataset` model in SQLite: `id`, `name`, `corpus_path`, `created_at`.
- REST: `GET /datasets`, `POST /datasets`, `GET /datasets/:id`,
  `DELETE /datasets/:id`.
- Ingestion moves from `POST /ingest` to `POST /datasets/:id/ingest`. Querying
  moves to `POST /datasets/:id/query`. Each dataset gets its own Qdrant
  collection (for now — content-addressing comes in slice 07).
- React Datasets page: list datasets, add a new one (form: name + corpus
  folder path).
- Chat page (from slice 01) is updated to require a dataset selection before
  querying.

Golden eval set storage is a placeholder for now (empty directory per dataset);
editing happens in slice 17.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] SQLite migration creates the `datasets` table
- [ ] React Datasets page lists existing datasets and supports adding one
- [ ] Ingesting a dataset creates a Qdrant collection (one per dataset)
- [ ] Queries require a dataset_id; cross-dataset queries are not possible
- [ ] Chat page (from slice 01) is updated to select a dataset before submit

## Blocked by

- 01-walking-skeleton.md
