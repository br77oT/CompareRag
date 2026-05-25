# PRD — BenchRag

## Purpose

BenchRag's primary purpose is to answer one question for a given dataset:
**which combination of ingestion, chunking, embedding, retrieval, and generation
produces the best results?** "Best" is multi-dimensional (quality, latency,
cost) and the operator defines the trade-off they care about via tunable
weights.

A secondary purpose, derivative of the first, is to serve as a portfolio piece
for AI/RAG engineering work: a senior IC reviewer cloning the repo should see
the same rigor and observable benchmarking that the primary user benefits from.
The portfolio framing is a side benefit, not a design driver.

The **headline output** is a per-dataset leaderboard ranking RAG approaches.
Each row is an approach `(ingest, chunk, embed, retrieve, generate)`; each
column is a metric or per-stage timing. A tunable composite SCORE re-ranks the
table to reflect the operator's priority weighting. The leaderboard answers the
comparison question above the fold.

BenchRag runs **local-first to save money** — local Qdrant, Ollama for the
LLM, local embedders. But local-vs-cloud is itself a benchmark axis: cloud
vector DBs, cloud embedding APIs, and cloud generation LLMs are first-class
axis variants. The leaderboard answers "is paying for cloud worth the
quality/latency win?" head-to-head.

## Personas

- **Benchmark operator (primary)** — runs sweeps, reads leaderboards, drills
  into traces, tunes weight sliders, authors golden eval data for their
  corpora. Every architectural choice is justified by what it tells them about
  comparing approaches.
- **Senior IC engineer (secondary)** — clones the repo to evaluate the code.
  Benefits from the operator-facing rigor (Trace per query, content-addressed
  ingestion, structured outputs, tests on logic-heavy core). Not the
  optimization target — design decisions are not made for them.
- **Hiring manager skimming a README (tertiary)** — gets a competent README and
  screenshots but is not the optimization target.

## Solution

BenchRag is a local-first benchmarking harness for RAG approaches. The operator
defines datasets (corpus + bundled golden eval set), submits **sweeps** that
cross-product the values they want to compare across the five RAG axes, and
watches results stream into a per-dataset leaderboard.

The five axes:

1. **Ingest** — parser (Docling layout-aware, naive PyMuPDF, …) and
   pre-chunking transforms.
2. **Chunk** — strategy (structure-aware, fixed-N tokens, semantic, …), size,
   overlap.
3. **Embed** — local (BGE-large, BGE-small, …) or cloud (OpenAI
   text-embedding-3, Cohere embed-v3).
4. **Retrieve** — dense, BM25, hybrid (RRF), hybrid+rerank; vector store
   backend (local Qdrant, Qdrant Cloud, Pinecone).
5. **Generate** — LLM (Ollama models, OpenAI, Anthropic) + prompt template
   + decoding params.

An "approach" is a tuple across these five. The sweep planner deduplicates
ingestion: many cells share the same `(parser, chunker, embedder)` and reuse a
single Qdrant collection content-addressed by that tuple plus the dataset.

Three benchmarked dimensions:

- **QA** — recall@k, MRR, nDCG, faithfulness, answer relevancy, citation
  accuracy.
- **Connections** — given two ideas in the corpus, how well does the approach
  surface real links between them? Per-link precision/recall vs hand-curated
  golden links + LLM-judge quality score.
- **Claims** — given a claim, how accurately does the approach return stance
  (supports / refutes / neutral) + evidence chunks? Stance accuracy + evidence
  recall vs hand-curated golden claims.

Other surfaces:

- **Chat (with Ask / Connect / Claim modes)** — spot-check a specific approach
  by asking ad-hoc questions, posing connections, or submitting claims. Same
  Trace + citations as eval queries; useful for "why did this approach win?"
  investigation.
- **Datasets** — manage corpora and golden eval data (view, add, edit).
- **Trace drilldown** — every query (eval or spot-check) emits a structured
  Trace: retrieval steps with scores, assembled prompt, token counts, per-stage
  latency, cost. Linked from leaderboard cells and Chat answers.
- **Hover-to-source PDF crops** — citations in Trace and Chat surfaces show a
  cropped image of the cited PDF page region on hover, so the operator can
  visually confirm "is this score real?" without leaving the app.

## User Stories

1. As an operator, I want to define a dataset as a corpus folder + golden eval
   set (QA / connections / claims), so I have a stable target to rank
   approaches against.
2. As an operator, I want to generate QA golden data synthetically from my
   corpus, so I can bootstrap an eval set without manual labeling.
3. As an operator, I want to hand-curate Connection and Claim golden data via a
   simple file format, so my Connection/Claim benchmarks have trustworthy
   ground truth.
4. As an operator, I want to define a sweep by selecting values per axis
   (ingest, chunk, embed, retrieve, generate), so I can cross-product the
   comparisons I care about.
5. As an operator, I want a pre-run estimate showing unique ingestions,
   estimated runtime, and estimated cost, so I can decide whether to commit to
   a sweep before burning compute.
6. As an operator, I want sweeps to dedupe ingestion (one Qdrant collection per
   unique parser+chunker+embedder+dataset), so I don't waste GPU re-ingesting
   the same corpus 20 times.
7. As an operator, I want sweep cells to stream into the leaderboard live as
   they finish, so I can see results accumulate during a long run.
8. As an operator, I want to cancel a running sweep, so I can stop a run I no
   longer want to wait for.
9. As an operator, I want a per-dataset leaderboard ranking every approach by a
   composite SCORE, with key metrics and per-stage p50/p95 latency and cost
   visible per row, so I can see "which is best" above the fold.
10. As an operator, I want to tune metric weights via sliders, with the
    leaderboard re-ranking live, so I can encode my own quality/cost trade-off.
11. As an operator, I want to sort by any individual metric column, so I can
    answer narrow questions like "which is fastest at retrieval?" or "which is
    most faithful?"
12. As an operator, I want to click a leaderboard row to see the Trace for any
    of its eval queries, so I can spot-check whether a high-scoring approach
    actually retrieves the right thing.
13. As an operator, I want hover-to-source PDF crops on citations in the Trace
    and Chat surfaces, so I can visually confirm "is this score real?" without
    leaving the app.
14. As an operator, I want to spot-check an approach by asking ad-hoc questions
    in a Chat surface, so I can stress-test it beyond the golden eval set.
15. As an operator, I want the Chat surface to support Connection and Claim
    modes too, so I can investigate those dimensions interactively, not just
    via the sweep.
16. As an operator, I want cloud services (OpenAI / Anthropic / Cohere / Qdrant
    Cloud / Pinecone) to appear as axis variants on the leaderboard, so I can
    compare local-vs-cloud head to head.
17. As an operator, I want cost tracking that captures per-API-call token
    counts and dollar cost, so the leaderboard's cost column is real, not
    estimated.
18. As an operator, I want the sweep planner to order cells by generator model
    so Ollama keeps recently-used models hot in VRAM, minimizing model reload
    time across a long sweep.
19. As an operator, I want clear, structured error messages when an ingestion
    or query cell fails, so I can diagnose and re-run only the affected cells.
20. As a portfolio reviewer, I want to inspect the internals of any query —
    retrieval steps, scores, prompt, token counts, per-stage latency, cost —
    so I can see how the system works.
21. As a developer, I want embedder, chunker, retriever, reranker, and LLM to
    be config-swappable behind clean interfaces, so I can add new axis variants
    without touching the sweep harness.
22. As a developer, I want quick start/stop scripts, so I can run the system
    without memorizing commands.

## Implementation Decisions

**Architecture & deployment**
- Single Python package + a sibling React app. Run locally via Docker Compose:
  Qdrant + Ollama + BenchRag (FastAPI + asyncio worker in one process).
  BenchRag talks to Ollama via its OpenAI-compatible HTTP API.
- Cloud is not a deployment mode. Cloud services are axis variants accessed
  from local BenchRag via API.
- Assumed local hardware: NVIDIA 4090 (24 GB VRAM) for local embedding +
  Ollama models.

**Project structure (flat, one-package)**

```
BenchRag/
├─ benchrag/              # Python pkg
│  ├─ api/                # FastAPI routes (datasets, sweeps, results, SSE)
│  ├─ ingestion/          # parsers, chunkers
│  ├─ embedding/          # embedder backends (local + cloud)
│  ├─ retrieval/          # retriever strategies + vector store backends
│  ├─ generation/         # LLM clients (Ollama, OpenAI, Anthropic)
│  ├─ evals/              # metrics + harness (custom LLM-as-judge)
│  ├─ connections/        # service + metric
│  ├─ claims/             # service + metric
│  ├─ sweep/              # planner + executor + estimator
│  ├─ store/              # sqlite + qdrant
│  ├─ models/             # pydantic
│  ├─ worker.py           # asyncio worker entry point
│  └─ main.py             # FastAPI entry
├─ web/                   # React app (Vite + TypeScript)
├─ data/                  # corpora + eval sets + sqlite (gitignored)
├─ tests/
├─ scripts/               # start/stop
├─ docker-compose.yml     # qdrant + ollama + benchrag
├─ prd.md
└─ README.md
```

**LLM serving**
- Ollama (Docker, OpenAI-compatible API) for local generation. Multiple models
  can coexist in VRAM and Ollama auto-unloads idle models.
- Sweep planner groups cells by generator model to maximize Ollama's VRAM
  cache hits — consecutive cells using the same model avoid reload-from-disk.
- Cloud generators (OpenAI, Anthropic) share the same OpenAI-compatible HTTP
  client — no axis-specific branching in the generation code.
- Models pulled via `ollama pull <name>` ahead of time; sweep planner verifies
  presence and warns if a referenced model is missing.

**Ingestion (text-only)**
- Layout-aware parsing via Docling (fully local). No figure/chart extraction
  and no vision model.
- Chunking: structure-aware (split on Docling headings/sections/paragraphs),
  config-swappable strategies (fixed-N, structure-aware, semantic). Provenance:
  book → section → page.
- Each unique `(dataset, parser, chunker, embedder)` is content-addressed:
  hashed to a Qdrant collection name `{dataset_id}__{ingest_config_hash}`. The
  sweep planner enumerates the required collections, ingests each one only
  once, then runs all dependent query+eval cells against the appropriate
  collection.

**Storage & retrieval**
- Local: Qdrant in Docker, holding dense + sparse vectors + metadata.
- Cloud variants: Qdrant Cloud, Pinecone behind the same `VectorStore`
  interface.
- `Retriever` strategy interface with implementations: `DenseRetriever`,
  `BM25Retriever`, `HybridRetriever` (RRF fusion), `HybridRerankRetriever`
  (hybrid + cross-encoder rerank). All return `RetrievalResult` (scores, chunk,
  timing, provenance).
- Embedders behind an `Embedder` interface: local (BGE class, config-swappable)
  and cloud (OpenAI, Cohere). Reranker: BGE cross-encoder, loaded on demand.

**Connections & claims**
- `ConnectionService.analyze(idea_a, idea_b) → ConnectionReport`
  (Pydantic-validated via Instructor): links between A and B, each with claim,
  cited chunks, confidence.
- `ClaimService.analyze(claim) → ClaimVerdict` (Pydantic-validated via
  Instructor): overall stance, confidence, evidence table labeling each chunk
  support/refute/neutral with a quote.
- Both are benchmarked: per-link precision/recall and per-claim stance accuracy
  against hand-curated golden data per dataset, plus LLM-judge quality scores.

**Sweep model (SQLite-backed)**
- `Dataset`: id, name, corpus_path, eval_set_path.
- `Sweep`: id, dataset_id, axis selections, status, started_at, completed_at,
  estimate_runtime_s, estimate_cost_usd.
- `IngestionRun`: id, dataset_id, parser, chunker, embedder, content_hash,
  status, per-stage timings. Reusable across sweeps via content hash.
- `QueryCell`: id, sweep_id, ingestion_run_id, retriever, generator, status,
  per-query results (scores, timings, cost, trace_id).
- `Result`: aggregated metrics per cell per dimension (QA / connections /
  claims).
- `Trace`: per-query record (retrieval steps with scores, prompt, tokens,
  per-stage latency, cost).
- All of the above lives in a single SQLite file under `data/`. Qdrant holds
  vectors.

**Pre-run estimate**
- On "Plan Sweep" the planner computes:
  - unique ingestions needed vs cached
  - total runtime estimated from per-stage durations of prior runs (or a small
    calibration probe if none exist)
  - total cost summed from cloud-API token estimates
- Shown to the operator before they confirm. Local-only cells contribute $0.

**Worker model**
- In-process asyncio worker shared with FastAPI. GPU-bound local cells run
  serially; cloud-API cells can run in parallel with local-GPU cells.
- Cell state machine in SQLite
  (`queued → running → done | failed | cancelled`). On FastAPI restart,
  `running` cells are reaped and re-queued.
- Cancellation: setting a sweep to `cancelling` causes the worker to stop after
  the current cell.

**Transparency**
- A structured `Trace` is built for every query (eval or Chat): retrieval steps
  with scores, assembled prompt, token counts, model name, per-stage latency,
  estimated cost. Stored in SQLite; React's Trace drilldown renders it.

**Evals**
- Deterministic retrieval metrics (recall@k, MRR, nDCG) computed per
  `Retriever`.
- Generation metrics (faithfulness, answer relevancy, citation accuracy)
  reimplemented in-house as LLM-as-judge calls through the `Generator`
  interface — no `ragas` library dependency. Judge LLM configurable per eval
  run; default `ollama:qwen2.5:14b-instruct`. Cloud judge recommended when
  the generator is local-Qwen to avoid self-preference bias.
- Connection metrics: per-link precision/recall vs golden + LLM-judge link
  quality.
- Claim metrics: stance accuracy + evidence chunk recall vs golden + LLM-judge
  quote quality.
- Known caveat surfaced in the UI: when the judge LLM shares a family with the
  generator, self-preference bias inflates judge scores. The leaderboard row
  flags this condition.
- Composite SCORE: weighted sum of normalized metric scores. Weights are
  operator-tunable via sliders in the React app; defaults are equal weight
  across primary metrics with small negative weights for latency and cost.
- Golden data sourcing per dataset:
  - QA: synthetic (LLM generates Q from chunk; chunk is ground truth) + ~20
    hand-curated adversarial questions.
  - Connections: hand-curated only (~10-20 idea-pairs with expected links).
  - Claims: hand-curated only (~10-20 claims with expected stance + evidence
    chunks).

**Frontend (React + Vite + TypeScript)**
- Pages:
  - **Leaderboard** *(headline)* — per-dataset table + weight sliders +
    sortable columns + drill-down. Per-stage p50/p95 latency on every row.
  - **Datasets** — list, add corpus, view/edit golden data (QA / Connections /
    Claims).
  - **New Sweep** — axis selectors + pre-run estimate + confirm.
  - **Sweep Run** — live cells timeline (SSE), per-cell status, cancel button.
  - **Chat** — select approach + Ask/Connect/Claim mode + question input +
    Trace.
  - **Trace** — linked from leaderboard cells, Chat answers, sweep results.
- The app invests heavily in **timing visualization**: per-stage durations on
  every leaderboard row and Trace; comparison views always show per-stage
  breakdowns side by side. This is a deliberate response to the requirement
  that the React app be "very good at showing times for operation and
  comparison data."
- REST for CRUD; one SSE stream per active sweep for live updates. No
  WebSocket, no polling.

**Cost tracking**
- Per-API-call token counts captured at the `Generator` / `Embedder` interface
  boundary. Multiplied by a checked-in static price table per
  `(provider, model)` with "prices as of <date>". Stored on
  `QueryCell.cost_usd` and aggregated to the leaderboard. Local cells have
  cost = $0.

**Cloud credentials**
- API keys (OpenAI, Anthropic, Cohere, Qdrant Cloud, Pinecone) read from
  environment variables. Missing key → that axis variant is disabled in the
  sweep planner UI.

**Deep modules**
- `DocumentProcessor` — `process(path) → IngestionResult`.
- `VectorStore` (interface) — `upsert(collection, chunks)`,
  `search_dense/sparse(...)`.
- `Embedder` (interface) — `embed(texts) → vectors`.
- `Retriever` (strategy) — `retrieve(query, k) → RetrievalResult`.
- `Generator` (interface, OpenAI-compatible) — `generate(...)`, `chat(...)`.
- `ConnectionService` / `ClaimService` —
  `analyze(...) → ConnectionReport / ClaimVerdict`.
- `EvalHarness` — `score(cell, golden) → Result` per dimension.
- `SweepPlanner` — `plan(sweep_spec, dataset) → Plan` with estimate.
- `SweepExecutor` — executes a plan; emits SSE events; updates SQLite.
- `Tracer` — builds a `Trace` per request.
- `api` and `worker.py` are deliberately thin orchestration layers with no
  business logic.

## Testing Decisions

A good test verifies external, observable behavior through a module's public
interface — not its internal implementation. Tests should be deterministic and
not depend on a live LLM, running Qdrant, or live cloud APIs; use fakes /
fixtures for those boundaries.

Modules to test (the deterministic, logic-heavy core):
- **`Retriever` implementations** — fake in-memory vector store; assert
  ranking, fusion, `RetrievalResult` shape.
- **`EvalHarness` metrics** — pure-function tests for recall@k, MRR, nDCG, plus
  the Connection and Claim metrics against known inputs.
- **`DocumentProcessor` chunking** — structure-aware splitting, token cap,
  overlap, provenance correctness.
- **`SweepPlanner`** — ingestion dedup logic; estimate math given fixture
  history; model-swap ordering.
- **`SweepExecutor`** — state machine (queued → running → done | failed |
  cancelled) with fake cells; cancellation; restart-recovery.
- **`ConnectionService` / `ClaimService` structured-output parsing** — Pydantic
  validation against canned LLM responses, malformed-output error handling.

Not unit-tested (thin layers / external-call wrappers): `api`, `worker`, `web`,
direct Ollama / Qdrant / cloud-API client calls — covered at most by
integration smoke tests.

Tests organized per package under `tests/` using pytest conventions.

## Out of Scope

- Figure/chart extraction and vision captioning.
- Celery / Redis / any external task queue or broker.
- Streamlit or other non-React frontends.
- Lift-and-shift Azure VM IaC; Terraform; deployment dashboard. Cloud is per-
  axis only, not a deployment mode.
- Live cloud pricing API integration — static dated pricing table only.
- Live VRAM / disk / GPU stats endpoint.
- Corpus-wide knowledge-graph construction / GraphRAG.
- Multimodal (CLIP-style) image embeddings.
- Multi-user accounts, auth, collaboration — single-user system.

## Further Notes

- BenchRag is local-first to save money: the entire system runs on the
  operator's machine + Ollama, no recurring cloud spend required. Cloud
  services appear only as axis variants on the leaderboard for head-to-head
  comparison.
- Naming convention for Qdrant collections: `{dataset_id}__{ingest_config_hash}`.
  Sweep planner exposes "X ingestions cached, Y new" in the pre-run estimate.
- Ollama keeps recently-used models in VRAM and auto-unloads idle ones; the
  sweep planner orders cells by generator model to maximize cache hits. Cold-
  loading a 14B-class Q4 model from disk into VRAM is ~5-15s. Cells using
  cloud generators can run interleaved with local-GPU cells.
- Trace and per-stage timings are first-class data in BenchRag, not
  afterthoughts — the React app's "very good at showing times" requirement
  drives the schema (per-stage durations on every cell, p50/p95 on every
  leaderboard row, side-by-side timing breakdowns in comparison views).
- VRAM budget on a 24GB 4090: ~14B LLM 4-bit (≈10 GB) + embedder (≈1.5 GB) +
  reranker (≈1.5 GB) leaves comfortable headroom. No vision model contention
  to manage.
