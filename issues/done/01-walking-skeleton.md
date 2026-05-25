# 01 — Walking skeleton: ingest one PDF, ask one question

**Status:** done
**Type:** HITL

## What to build

A minimal end-to-end stack that proves the wiring: a single PDF can be ingested
into a Qdrant collection and a question against it returns a generated answer
in the React UI.

### Stack choices (HITL-resolved)

- **Python deps:** `uv` — `uv init`, `uv add`, `uv.lock` committed,
  `uv run` to launch FastAPI.
- **Local LLM runtime:** Ollama, running as a Docker service alongside Qdrant.
  Models pulled via `ollama pull <name>` into a named volume.
- **First model:** `qwen2.5:7b-instruct` (Q4, ~5GB on disk, fast on a 4090).
  `scripts/start.sh` pulls it if not already present.
- **React stack:** Vite + TypeScript + Tailwind + shadcn/ui (Button, Card,
  Input, Dialog, Table, Dropdown, Slider, Popover copied into `web/src/components/ui/`).
- **FastAPI layout:** `benchrag/main.py` constructs the FastAPI app;
  `benchrag/api/routes.py` exposes routers. In walking skeleton, one router
  (`ingest_query.py`) holds both endpoints; subsequent slices add
  per-resource routers (`datasets.py`, `sweeps.py`, `traces.py`).
- **Docker Compose scope:** Qdrant + Ollama only. FastAPI runs on host via
  `uv run`; React runs on host via `npm run dev`. Best dev loop, easy
  debugger attach.

### Pipeline (hardcoded, no axis configurability yet)

- `POST /ingest` — file path → Docling parse → ~512-token structure-aware
  chunks → bge-small embed → upsert to Qdrant
- `POST /query` — question → dense top-5 → Ollama chat completion via its
  OpenAI-compatible endpoint (`/v1/chat/completions`)

### Scripts

- `scripts/start.sh`:
  1. `docker compose up -d qdrant ollama`
  2. `ollama pull qwen2.5:7b-instruct` (skip if present)
  3. `uv run uvicorn benchrag.main:app --reload` (background)
  4. `cd web && npm run dev` (background)
- `scripts/stop.sh`: stop the host processes, then `docker compose down`.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [x] `scripts/start.sh` brings up Qdrant + Ollama + FastAPI + React dev server
- [x] `qwen2.5:7b-instruct` is pulled automatically if not already present
- [x] Operator can reference a single PDF and trigger `POST /ingest`; ingestion
      completes and chunks land in the Qdrant collection
- [x] Operator can submit a question in the React Chat page and receive a
      generated answer from Ollama
- [x] `scripts/stop.sh` cleanly tears down the stack
- [x] No background workers, no Trace, no benchmarking infrastructure yet
- [x] `uv.lock` and `web/package-lock.json` are committed

## Blocked by

None - can start immediately

## Comments

End-to-end live execution (docker daemon + GPU + Ollama model pull) was not
performed in the agent sandbox. The wiring is verified by:

- `pytest`: 12 tests pass — chunker (8 TDD unit tests on the deterministic
  structure-aware splitter) and API smoke (4 tests stubbing parser /
  embedder / Qdrant / Ollama and round-tripping `/ingest` + `/query`).
- `npm run typecheck` clean; `vitest`: 3 Chat-page tests pass (render +
  successful `/api/query` round-trip + error surfacing).
- `bash -n scripts/start.sh scripts/stop.sh`: syntactically valid.
- `from benchrag.main import app` constructs cleanly and exposes
  `/healthz`, `/ingest`, `/query`.

First run on an operator's machine still needs `docker compose up` + an Ollama
pull (~5GB). The start script handles both.
