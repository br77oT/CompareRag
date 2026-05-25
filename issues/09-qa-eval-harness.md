# 09 — QA eval harness + synthetic golden generator

**Status:** needs-triage
**Type:** HITL

## What to build

Score a single approach against a dataset on the QA dimension: synthetic
golden Q&A generation from the corpus, deterministic retrieval metrics, and
LLM-as-judge generation metrics (no `ragas` library dependency).

### Golden QA schema (HITL-resolved)

`data/datasets/<name>/golden/qa.json` — list of entries:

```json
[
  {
    "id": "qa-001",
    "question": "What is X?",
    "answer_texts": ["X is ...", "X means ..."],
    "answer_chunk_ids": ["c_42", "c_43"],
    "difficulty": "medium",
    "tags": ["multi-hop", "figure-dependent", "refusal"],
    "source": "synthetic",
    "notes": null
  }
]
```

- `answer_texts`: list because multiple phrasings are acceptable; metrics use
  best match
- `difficulty`: `easy` | `medium` | `hard`
- `tags`: free-form list, used for slicing the leaderboard later
- `source`: `synthetic` | `curated` — synthetic and adversarial questions live
  in the same file, distinguished by this field

### Synthetic generator (HITL-resolved)

- `python -m benchrag.evals.generate_qa --dataset <name> --n 200`
- Strategy: one Q per chunk. For each sampled chunk, the LLM is given the
  chunk and prompted "ask one specific question this chunk answers; the
  question must be unambiguous given the rest of the corpus."
- `answer_chunk_ids = [the_sampled_chunk]`; `difficulty = "easy"`; `source =
  "synthetic"`.
- Multi-hop / adversarial / refusal entries are hand-authored later with
  `source = "curated"` and appended to the same `qa.json`.

### Metrics (HITL-resolved: reimplement, no ragas)

Retrieval (deterministic, pure-function, unit-tested):
- `recall@k` — `|predicted_top_k ∩ expected_chunk_ids| / |expected_chunk_ids|`
- `MRR` — mean reciprocal rank of the first expected chunk in the predicted
  ranking
- `nDCG@k` — standard NDCG with binary relevance against expected_chunk_ids

Generation (LLM-as-judge, ~150-300 LOC total):
- `faithfulness` — for each sentence in the generated answer, judge "is this
  sentence supported by the retrieved chunks?" Score = fraction supported.
- `answer_relevancy` — judge "does this answer address the question?" Returns
  a 0..1 score with rationale.
- `citation_accuracy` — for each citation in the answer, judge "does the
  cited chunk actually contain this fact?" Score = fraction accurate.
- All judge calls go through the `Generator` interface so the judge LLM is
  swappable.

### Judge LLM (HITL-resolved)

- Configurable per eval run. Default: `ollama:qwen2.5:14b-instruct`.
- The eval `Result` records the judge model used.
- Bias flag: when `judge_model_family == generator_model_family`, the
  leaderboard renders the relevant metric cells with a ⚠ tooltip explaining
  the self-preference risk and suggesting a cloud judge.

### API + UI

- `POST /evals/run { dataset_id, approach: {parser, chunker, embedder,
  retriever, generator}, judge?: <model_id> }` runs eval and writes a
  `Result` row.
- React: simple "Run Eval" form, displays the resulting metrics for one
  approach.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Synthetic QA generator produces a runnable `qa.json` from a corpus,
      following the documented schema
- [ ] Eval harness computes recall@k, MRR, nDCG correctly on fixture inputs
      (unit-tested)
- [ ] Custom faithfulness / answer_relevancy / citation_accuracy implementations
      work end-to-end against the local Ollama judge
- [ ] `Result` row captures per-metric scores, the judge model used,
      per-stage p50/p95 timing, and total cost
- [ ] Leaderboard rendering flags judge/generator family collisions in slice
      10 — for this slice it is enough that the `Result` records both
- [ ] A single approach can be evaluated end-to-end against a dataset via the
      React form

## Blocked by

- 02-dataset-noun.md
- 03-trace-per-stage-timings.md
