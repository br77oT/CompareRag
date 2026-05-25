# BenchRag

Local-first benchmarking harness for RAG approaches.

See [`prd.md`](./prd.md) for the product spec, [`docs/design-notes.md`](./docs/design-notes.md) for design rationale, and [`docs/adr/`](./docs/adr/) for architecture decisions.

## Quick start

Prerequisites: Docker, `uv`, Node.js 20+, npm.

```bash
./scripts/start.sh   # qdrant + ollama + fastapi + react dev server
./scripts/stop.sh    # tear down
```

The Chat UI is at <http://localhost:5173>, the API at <http://localhost:8000>.

## Walking skeleton (slice 01)

The current scope: ingest one PDF, ask one question. Hardcoded pipeline —
Docling parse → ~512-token structure-aware chunks → bge-small embeddings →
Qdrant dense retrieval (top-5) → `qwen2.5:7b-instruct` chat completion via
Ollama's OpenAI-compatible endpoint.

API:

```
POST /ingest  { "path": "/abs/path/to/file.pdf" }
POST /query   { "question": "…" }
```

Subsequent slices break the pipeline into config-swappable axes (parser,
chunker, embedder, retriever, generator), introduce datasets, traces, sweeps,
and the leaderboard. See [`issues/`](./issues/).

## Tests

```bash
uv run pytest
cd web && npm run typecheck && npm run test
```
