# 02 — Dataset noun + CRUD

**Status:** done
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

- [x] SQLite migration creates the `datasets` table
- [x] React Datasets page lists existing datasets and supports adding one
- [x] Ingesting a dataset creates a Qdrant collection (one per dataset)
- [x] Queries require a dataset_id; cross-dataset queries are not possible
- [x] Chat page (from slice 01) is updated to select a dataset before submit

## Blocked by

- 01-walking-skeleton.md

## Notes from implementation

- SQLite layer lives at `benchrag/store/db.py` with a numbered-migration
  registry so subsequent slices append their tables. `data/benchrag.db` is the
  default file (under the gitignored `data/` directory). Settings exposes it as
  `BENCHRAG_DB_PATH`.
- `Dataset` CRUD is a pure, connection-injected service
  (`benchrag/datasets/service.py`) so it tests cleanly against
  `:memory:` SQLite. 13 unit tests cover create / list / get / delete +
  duplicate-name rejection + empty-field rejection.
- Each dataset maps 1:1 to a Qdrant collection named `dataset_{id}` via
  `collection_name_for()`. Slice 07 generalises this to
  `{dataset_id}__{ingest_config_hash}`.
- Deleting a dataset best-effort drops its Qdrant collection
  (`qdrant.delete_collection`), but the SQLite row removal is the source of
  truth — Qdrant being down does not block the delete.
- The walking-skeleton single-collection `BENCHRAG_COLLECTION` setting was
  removed since every collection name is now derived from a dataset id.
- Smoke-tested at the route boundary: `tests/test_api_smoke.py` exercises the
  full /datasets CRUD + /datasets/:id/{ingest,query} round trip with stubbed
  PDF parser / embedder / Qdrant / Ollama (8 tests, plus the existing
  healthz).
- React: `pages/Datasets.tsx` (list + create + delete + optional onSelect
  callback), `pages/Chat.tsx` updated with a dataset dropdown that gates the
  Ingest and Ask buttons, and a top-level tab switcher in `App.tsx`. Web tests
  cover both pages.
- End-to-end execution against live Qdrant / Ollama not performed in this
  sandbox (same caveat as slice 01).
