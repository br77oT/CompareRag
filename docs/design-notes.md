# BenchRag — Design Notes

A reading companion for `prd.md`. This file explains the **vocabulary** the
project uses and the **choices** behind the design — what we picked, what we
considered, and why. The most architecturally surprising calls have their own
ADRs in [`docs/adr/`](./adr/); everything else is recorded here.

If you only have a minute: BenchRag is a local-first harness for **comparing
RAG approaches against a dataset** so you can answer "which combination of
ingestion, chunking, embedding, retrieval, and generation produces the best
results?" — with quality, latency, and cost visible on one leaderboard.

---

## Vocabulary

**Approach**:
A tuple `(ingest, chunk, embed, retrieve, generate)` — one fully-specified
configuration of the RAG pipeline. Every leaderboard row is an Approach.
_Avoid_: "config", "pipeline", "RAG variant".

**Axis**:
One of the five components of an Approach. The benchmark surface always has
five axes; "an axis value" means a specific variant on one of them
(e.g., `BM25` is a retriever-axis value).
_Avoid_: "dimension" (we reserve that for benchmark output dimensions —
QA / Connections / Claims).

**Dataset**:
A corpus + a bundled golden eval set. Identified by a name. Lives at
`data/datasets/<name>/`. The leaderboard is always per-Dataset.
_Avoid_: "corpus" by itself (a corpus has no eval set; a Dataset does).

**Corpus**:
The source documents inside a Dataset (PDFs etc.). At
`data/datasets/<name>/corpus/`.

**Golden set**:
Hand-curated and/or synthetic ground-truth labels used to score an Approach.
Three subsets per Dataset: `qa.json`, `connections.json`, `claims.json`.
_Avoid_: "test set", "labels".

**Sweep**:
An operator-initiated run that cross-products selected axis values against a
Dataset, executes every resulting Cell, and writes results to the
leaderboard.
_Avoid_: "experiment", "batch run".

**Cell**:
One (Approach, Dataset) combination scheduled as part of a Sweep — i.e., one
row of the cross-product. State machine: `queued → running → done | failed |
cancelled`.

**Ingestion Run**:
A content-addressed record of one `(Dataset, parser, chunker, embedder)`
tuple. Owns exactly one Qdrant collection. Reused across Cells (and across
Sweeps) when the tuple matches.
_Avoid_: "ingestion job" (Cells reuse Ingestion Runs; "job" implies they're
per-Cell, which they're not).

**Dimension**:
One of the three things BenchRag scores Approaches on: **QA**, **Connections**,
**Claims**. Each Dimension has its own golden subset and its own metric(s).
_Avoid_: confusing this with "axis" (axes are inputs; Dimensions are outputs).

**Result**:
The aggregated per-Cell, per-Dimension scores + timings + cost. One row per
(Cell × Dimension) on the leaderboard.

**Trace**:
Per-query record: stages with durations, retrieval scores, assembled prompt,
token counts, cost. Linked to every Result Cell and every Chat answer.
_Avoid_: "log", "audit record".

**Composite SCORE**:
The single leaderboard ranking number, computed client-side as
`Σ weight_i × normalize(metric_i)`. Weights are operator-tunable via sliders;
sliding re-ranks live.

**Approach identity**:
A stable hash of the five axis values. Two Cells with identical axis values
are the same Approach; different Approaches differ in at least one value.

**Spot-check**:
Interactive use of an Approach via the Chat page (Ask / Connect / Claim
modes) to investigate behavior beyond the golden set.

**Operator**:
The primary persona — the person running Sweeps and reading the leaderboard.
Drives all UX decisions.

**Judge LLM**:
The LLM used to score the generation, connection-quality, and claim-quality
metrics. Configurable per Sweep; defaults to a local Ollama model. Family
match between the Judge LLM and a Cell's `generate` axis value triggers a
**bias flag** on the affected leaderboard cells.

**Bias flag**:
A visual marker on a leaderboard cell indicating
`judge_family == generator_family` (e.g., both are Qwen family). Inflates
LLM-as-judge scores due to self-preference; the operator should consider a
cloud judge for trustworthy numbers.

## Relationships

- A **Dataset** has exactly one Corpus and exactly one Golden set.
- A **Sweep** runs against exactly one Dataset and produces many Cells.
- A **Cell** uses exactly one Ingestion Run; an Ingestion Run is reused by
  many Cells.
- A **Cell** produces one Result per Dimension (so up to 3 Results per Cell).
- Every query (eval or Chat) produces one **Trace**.
- The **Composite SCORE** is a function of Results across Dimensions, not a
  stored field — it's recomputed client-side as weights change.

---

## Choices and rationale

Organized by area. Items linked to an ADR are decisions surprising enough to
warrant their own file; the rest are recorded here. "Considered" = serious
alternatives, not exhaustive lists.

### Identity & purpose

**Name: BenchRag**.
*Considered:* BenchmarkRag (more explicit), CompareRag (current dir name).
*Why:* Shorter, snappier. The directory is `CompareRag` for historical
reasons.

**Benchmark-first; portfolio-second.**
*Considered:* Co-equal benchmark + portfolio (the original OfflineRag PRD).
*Why:* The current ask ("which approach is best for this data") collapses
cleanly into a benchmarking tool. Portfolio rigor remains a side benefit but
doesn't drive decisions.

### Pipeline & comparison model

**Five comparison axes: ingest, chunk, embed, retrieve, generate.**
*Considered:* User originally listed only three (ingest, chunk, generate).
*Why:* Retrieval and embedding are typically where the largest quality
deltas live; excluding them would make BenchRag answer a strictly less
interesting question.

**An Approach = a tuple across all five axes.**
*Considered:* Per-axis ranking (e.g., "best chunker overall").
*Why:* Per-axis claims are confounded by everything else. Tuples are the only
honest unit.

**Cloud services as axis variants, not a deployment mode.**
→ [ADR 0004](./adr/0004-cloud-services-as-axis-variants.md)
*Considered:* Lift-and-shift Azure VM (original PRD), remote vector DB only.
*Why:* Best matches the benchmarking purpose — "is paying for cloud worth
it?" can only be answered head-to-head on one leaderboard.

**Content-addressed ingestion collections.**
→ [ADR 0002](./adr/0002-content-addressed-ingestion-collections.md)
*Considered:* Per-Cell collection (untenable cost), single per-Dataset
collection (drops two axes).
*Why:* In a sweep, many Cells share (parser, chunker, embedder); reusing
collections turns ingestion cost from O(cells) to O(unique ingest configs).

**Connections + Claims kept and benchmarked.**
*Considered:* Drop them as portfolio polish; keep them as side features but
not benchmarked.
*Why:* The operator wanted these to actually count as benchmark dimensions
("they ARE part of the benchmarking"), not as side features. Adds hand-
curated golden data + LLM-judge metrics, but is load-bearing for the project's
purpose.

**Figure / chart extraction dropped.**
→ [ADR 0001](./adr/0001-drop-figure-extraction-and-vision-model.md)
*Considered:* Keep with parallel Ollama vision model, keep with cloud VLM API.
*Why:* Benchmarking doesn't need figure retrieval. Removing it eliminates a
whole class of complexity (vision model selection, VRAM coordination, second
service to manage).

### Local LLM serving

**Ollama for local generation, not llama.cpp / LlamaServer.**
*Considered:* `llama.cpp` server (originally chosen because a `LlamaServer`
dependency existed), Ollama + a parallel `llama.cpp`.
*Why:* The Generator axis flips models constantly across a sweep. Ollama
auto-loads/unloads on demand and keeps multiple models hot in VRAM; the
sweep executor just calls the API with `model: <name>`. With llama.cpp
server, switching models is a container restart (~30-60s) per group.

**Walking-skeleton model: `qwen2.5:7b-instruct`.**
*Considered:* `qwen2.5:14b-instruct` (smarter, slower), `llama3.1:8b`
(popular, slightly weaker).
*Why:* 7B is fast enough for spot-checks; 14B is slow enough to feel painful
in the walking skeleton. The real benchmarking uses many models, and this
one is just a starting point.

**Judge LLM default: `ollama:qwen2.5:14b-instruct` (configurable).**
*Considered:* Cloud Haiku by default (more accurate, costs money), two judges
always (most rigorous, doubles cost and UI surface).
*Why:* Local default fits "save money" framing. The bias flag makes the
self-preference risk visible when the judge family matches the generator,
and the operator can switch to a cloud judge per Sweep.

### Evaluation

**Datasets bundle the golden set.**
*Considered:* Eval sets as a separate reusable noun, no eval set required.
*Why:* You can't meaningfully rank Approaches without ground truth. Bundling
keeps the eval set close to the Corpus it was authored for.

**QA golden data: synthetic + curated in one file.**
*Considered:* Synthetic-only, separate files per source, all hand-curated.
*Why:* Synthetic gets you breadth (200 questions in minutes); curated covers
adversarial/multi-hop/refusal cases. The `source` field in `qa.json`
distinguishes them and supports leaderboard slicing later.

**Synthetic Q generator: one Q per chunk.**
*Considered:* Multi-chunk synthesis (questions spanning 2-3 chunks).
*Why:* Single-chunk is reliable and produces large breadth sets. Multi-chunk
generation is risky — the LLM often produces questions that don't actually
require both chunks. Multi-hop / multi-chunk entries are hand-curated as
`source: "curated"` instead.

**Connections / Claims golden data: hand-curated only.**
*Considered:* Synthetic generation for these too.
*Why:* The thing the LLM would have to invent is exactly the thing under
test. ~10-20 hand-curated entries per Dataset is more trustworthy than 200
synthetic ones with built-in bias.

**Custom in-house metrics, no `ragas` library.**
*Considered:* `ragas` library, hybrid (`ragas` for some, custom for others).
*Why:* The library pulls in langchain and many transitive deps and has
opinionated judge prompts. Faithfulness / answer-relevancy / citation-
accuracy are ~150-300 LOC total; writing them gives full control over the
judge prompt and the score format.

**Connection metric: Hungarian matching by chunk overlap, ≥50% threshold.**
*Considered:* Strict set equality (cleanest but harshest), claim-only
semantic match (loses retrieval evaluation).
*Why:* Forgiving of small chunk-ID differences (a chunker that picks a
neighboring chunk gets partial credit) while still requiring real retrieval
overlap. Half the chunks have to actually be shared for a link to count.

**Claim metric: composite of stance × evidence_recall × label_accuracy.**
*Considered:* Stance-only, semantic equivalence via the embedder (recursive —
the embedder is itself an axis).
*Why:* All three sub-metrics carry signal; multiplying penalizes silent
collapse to any one of them.

### Sweep model

**Explicit sweep form, not auto-rerun on config change.**
*Considered:* Auto-trigger on any change (original PRD), one-approach-at-a-
time, YAML files.
*Why:* "Local-first to save money" demands an explicit gate. The sweep form
lets the operator commit to a defined cross-product after seeing the
pre-run estimate.

**Pre-run estimate: unique ingestions / runtime / cost before confirm.**
*Considered:* No estimate, just-cell-count.
*Why:* A "small" sweep can be 10 minutes or 8 hours depending on cloud-API
fanout. Seeing "4 new ingestions, 72 cells, ~45 min, ~$2.30" before clicking
Confirm makes the trade-off visible.

**Cell ordering optimizes for Ollama VRAM cache hits.**
*Considered:* Random order, alphabetical.
*Why:* Consecutive cells using the same generator model avoid disk reload
(~5-15s for a 14B Q4 model). With Ollama, this is purely an ordering
optimization — no container restarts needed.

### UI

**React + Vite + TypeScript + Tailwind + shadcn/ui.**
*Considered:* Streamlit (original PRD), Tailwind alone, MUI, plain CSS.
*Why:* The headline view is a table-and-sliders app with hover popovers
(PDF crops), modes, live updating. shadcn/ui gives accessible primitives;
Tailwind gives styling without lock-in.

**Leaderboard as headline view, drilldown to Trace.**
*Considered:* Side-by-side comparison, timeline-first, Pareto scatter.
*Why:* "Which is best for this dataset" answered above the fold by sorting on
a single SCORE column. Other views layer in as deep links.

**Composite SCORE with tunable weight sliders.**
*Considered:* Fixed formula, no composite (sortable columns only), Pareto-
frontier marker.
*Why:* A single rankable column gives "best approach" at a glance. Sliders
make the weighting assumption visible and let each operator encode their own
quality/cost trade-off.

**Hover-to-source PDF crops on citations.**
*Considered:* Drop them (portfolio polish only), text-only citations.
*Why:* During benchmark analysis the operator constantly asks "is this score
real?" Visual confirmation of the cited page region without leaving the app
is the fastest way to answer that.

### Architecture

**In-process asyncio worker + SQLite (no Celery+Redis).**
→ [ADR 0003](./adr/0003-drop-celery-and-redis.md)
*Considered:* Celery + Redis (original PRD), separate worker process + file
queue.
*Why:* Single-user, GPU-bound, single-machine. None of Celery's strengths
apply; all of its complexity costs do.

**SSE for live sweep progress, REST for everything else.**
*Considered:* WebSocket (overkill), polling (laggy, wasteful).
*Why:* The React app only needs server-pushed updates ("cell finished",
"stage done"); it doesn't send messages mid-sweep. SSE has native browser
support and no extra protocol.

**Flat directory layout: `benchrag/` + `web/` + `data/`.**
*Considered:* `server/core/` island layout (original PRD), phase-aligned
(`ingest/`, `query/`, `eval/`).
*Why:* "Simple, straightforward" was a stated requirement. Flat lets you
find anything in one or two clicks from the root.

**API key storage via environment variables.**
*Considered:* Config file at `benchrag/config.yaml`, UI form.
*Why:* Env vars match the per-axis cloud variants pattern (`OPENAI_API_KEY`,
`COHERE_API_KEY`, etc.) and avoid checking secrets into the repo. Missing
keys gracefully disable the corresponding axis variant in the UI.

**`uv` for Python dependencies.**
*Considered:* Poetry, plain pip + requirements.txt.
*Why:* Fast, modern, single tool for venv + install + lock + run. Sensible
default for new Python projects.

---

## Pointers

- [`../prd.md`](../prd.md) — full spec
- [`./adr/`](./adr/) — architectural decision records (4 ADRs)
- [`../issues/`](../issues/) — 17 implementation tickets in dependency order
