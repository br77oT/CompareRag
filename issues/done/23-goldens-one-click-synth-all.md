# 23 — Goldens: one-click synthesise all three dimensions with progress

**Status:** done
**Type:** AFK

## What to build

Extend the Goldens page's stepper (added in slice-19 IA refresh / built out as
the workflow stepper) so step 2's "Generate 10 QA goldens" button becomes a
single action that synthesises **all three** golden dimensions — QA,
Connections, Claims — in one orchestrated run, and shows live progress as
each entry lands.

Today only QA has a synthesiser (`benchrag/evals/generate_qa.py`). The
stepper's one-click button calls
`POST /datasets/{id}/goldens/qa/synthesize` and waits for the request/response
to finish before flipping out of the busy state. Connections and Claims have
no synthesiser at all.

### Backend

- **`benchrag/connections/generate.py`** — new module mirroring
  `evals/generate_qa.py`. Pure function
  `generate_synthetic_connections(*, chunks, generator, n, rng=None)` that:
  - Samples `n` *pairs* of chunks from the latest-done ingestion's
    `store.list_chunks(...)` (without replacement at the pair level).
  - Prompts the configured Ollama generator to write `idea_a`, `idea_b`,
    and one or more `expected_links` whose `expected_chunk_ids` reference
    the two sampled chunks.
  - Returns `list[GoldenConnection]` with `id=f"conn-{i+1:03d}"`.
  - Sampling strategy: bias toward chunks that share at least one token of
    overlap so the LLM has something real to connect. Fall back to random
    pairs if no overlapping pairs exist. (Open: this is a heuristic — first
    pass can just be uniform random pairs; refine if quality is poor.)

- **`benchrag/claims/generate.py`** — symmetric. Pure function
  `generate_synthetic_claims(*, chunks, generator, n, rng=None)`. For each
  sampled chunk: prompt the generator to produce one factual claim that
  the chunk *supports* (we don't try to synthesise refute/no-evidence cases
  — those are inherently harder and better hand-authored). Returns
  `list[GoldenClaim]` with `expected_stance="supported"` and a single
  `expected_evidence` entry pointing at the chunk.

- **`benchrag/api/goldens.py`** — three additions:
  - `POST /datasets/{id}/goldens/connections/synthesize` (analogous to the
    QA endpoint, request body `{n, seed?}`, returns `list[GoldenConnection]`).
  - `POST /datasets/{id}/goldens/claims/synthesize` (analogous).
  - `POST /datasets/{id}/goldens/synthesize-all` — **orchestrator** that
    runs all three in sequence, publishing per-item events to a new
    `benchrag/goldens/events.py` bus (mirror the pattern in
    `benchrag/sweep/events.py`). Returns immediately with a `job_id`; the
    actual work happens in a background task.

- **`GET /datasets/{id}/goldens/synthesize-all/{job_id}/events`** — SSE
  stream of progress events. Event types:
  - `synth_started` — `{dimension: "qa"|"connections"|"claims", total: int}`
  - `synth_item` — `{dimension, index: int, total: int, id: str}` after
    each entry is produced and appended.
  - `synth_dimension_done` — `{dimension, count: int}`
  - `synth_done` — terminal; closes the stream.
  - `synth_error` — `{dimension, message: str}` (terminal if fatal).
  Follow the sweep event-bus pattern: in-memory bus, `Subscription.drain()`,
  short-poll loop in the HTTP handler.

### Frontend

- **`web/src/lib/api.ts`** — add `synthesizeAllGoldens(datasetId, n)` (POST
  the orchestrator, returns `{job_id}`) and `synthesizeAllEventsUrl(jobId)`
  (return the SSE URL the page passes to `new EventSource(...)`).

- **`web/src/pages/Goldens.tsx`** — replace the current
  `handleSynthesizeQa` with `handleSynthesizeAll`:
  - Kicks off the orchestrator, opens an `EventSource`, and pushes the
    progress events into a new piece of state (`synthProgress: {
    dimension, current, total } | null`).
  - The Stepper renders that progress: button label becomes
    `Generating QA 3/10…` → `Generating Connections 1/5…` →
    `Generating Claims 4/10…` while events stream, and a thin progress
    bar fills below the button. On `synth_done`, refresh all three lists
    and clear `synthProgress`.
  - Step 2's label still reads "Synthesise or add QA goldens" but the
    button now also seeds step 3. Step 3 ("Add Connections & Claims")
    will auto-tick once entries arrive.

- **`STEPPER_SYNTH_N`** — keep the constant; it now feeds all three
  synthesisers. (Future: let the user override before clicking; out of
  scope here.)

## Approach

TDD red-green-refactor:

1. Start with `benchrag/connections/generate.py` — write a test that
   feeds three fake chunks + a stub generator (returning canned text)
   and asserts on the shape of the `GoldenConnection` it produces.
   Implement to pass. Same for `claims/generate.py`.
2. Add the per-dimension synthesise endpoints and their tests (mirror
   `tests/test_goldens_api.py` patterns — monkeypatch the synth helper
   with a fake).
3. Add the goldens event bus + orchestrator. Test the orchestrator with
   a fake generator and assert the published event sequence.
4. Add the SSE endpoint + a thin smoke test (consume the stream until
   `synth_done`, assert event ordering).
5. Frontend: a vitest case where `EventSource` is stubbed; the stepper
   button text updates as fake events arrive; on `synth_done` the qa /
   connections / claims lists are re-fetched.

LLM-prompt quality (the actual prose of the synthesis prompts) is **not**
something to TDD — it's deterministic logic with a stub generator; the
real-prompt quality gets eyeballed on a real corpus and tuned via the
"Generate synthetic" controls in the per-tab editors.

## Acceptance criteria

- [x] `synthesize_connections` + `synthesize_claims` exist as pure functions
      with unit tests covering the happy path and the empty-chunks case.
- [x] Per-dimension synthesise endpoints exist alongside the QA one and
      surface the same errors (no done ingestion → 409, empty chunks →
      400).
- [x] `/goldens/synthesize-all` returns a `job_id` and runs the three
      synthesisers in sequence in a background task.
- [x] SSE endpoint streams `synth_started` / `synth_item` /
      `synth_dimension_done` / `synth_done` events in the order specified
      above and closes on terminal events.
- [x] Goldens page's step-2 button calls the orchestrator and shows
      live progress (`Generating QA 3/10…` etc.) while events stream.
- [x] On `synth_done`, all three golden lists in the page state
      refresh; step 2 and step 3 tick to done.
- [x] On `synth_error`, the page surfaces the error banner already
      added in slice-19 and stops the busy state.

## Blocked by

- 17-datasets-ui-golden-editing.md (done — built the editors this slice
  extends)
- 19-ia-reorg-global-dataset-selection.md (done — the stepper that this
  ticket wires into landed in slice-19's UI work)
