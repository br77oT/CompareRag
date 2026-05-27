# 20 — Fix `synthesize_qa` passing corpus folder to Docling

**Status:** done
**Type:** AFK

## What to build

`POST /datasets/{id}/goldens/qa/synthesize` crashes with
`IsADirectoryError` because `_synthesize_qa` (in `benchrag/api/goldens.py`
around line 142) calls `parse_pdf(corpus_path)` directly — but
`corpus_path` on a `Dataset` row is the **folder** containing PDFs, not a
single file (matches today's ingestion flow, where each PDF in the folder
is ingested one at a time).

Reproduction (against the running stack):

```
curl -X POST http://localhost:8022/datasets/<id>/goldens/qa/synthesize \
     -H 'Content-Type: application/json' \
     -d '{"n":5,"seed":42}'
→ 500 Internal Server Error
→ stack: ingestion/document_processor.py: parse_pdf(...)
        docling: IsADirectoryError: [Errno 21] Is a directory: '<folder>'
```

### Fix options (pick one in the slice)

- **(a) Reuse already-ingested chunks** *(recommended)*. The synthesiser
  needs `chunks`, not raw PDF bytes. Read them from the dataset's most
  recent done `IngestionRun` instead of re-parsing the PDF. Avoids:
  - re-parsing a 20 s document just to seed goldens,
  - choosing *which* PDF to parse when the folder has more than one,
  - drifting between the chunker the goldens were generated against and
    the one queries hit.
- **(b) Walk the corpus folder and parse every PDF**. Simpler to
  implement; doesn't depend on prior ingestion. Slow for large corpora.

Recommendation: **(a)**. The synthesiser already requires the dataset to
exist; requiring "any done ingestion exists" is a small additional
precondition with a clear error message ("ingest at least one document
first") if violated.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [x] `POST /datasets/{id}/goldens/qa/synthesize` returns 200 + a list of
      `GoldenQA` entries when the dataset has at least one done
      `IngestionRun` (chunks reused from there via the new
      `VectorStore.list_chunks` method)
- [x] Endpoint returns a structured 4xx (409) when the dataset has no
      done ingestion yet, with a message pointing the operator at Ingest
- [x] Existing `tests/test_goldens_api.py` continue to pass; new test
      asserts the no-ingestion-yet 409 case
- [x] Smoke-test (`test_synthesize_qa_appends_to_file` via monkeypatched
      `_synthesize_qa`) passes against a stub dataset+ingestion shape

## Blocked by

- 09-qa-eval-harness.md (done)

## Notes

Hit during the first real sweep against the `dpr-sweep-demo` dataset
(2026-05-27).
