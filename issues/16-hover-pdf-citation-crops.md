# 16 — Hover-to-source PDF crops on citations

**Status:** needs-triage
**Type:** AFK

## What to build

Citations in the Trace and Chat surfaces show a cropped image of the cited PDF
page region on hover.

- During ingestion (or lazily on first request), the source PDF is kept on
  disk; ingestion stores the bounding box of each chunk per page in chunk
  metadata.
- `GET /pdf/:doc_id/page/:n/region?bbox=x0,y0,x1,y1` returns a PNG crop of
  that page region. Rendered with pdf2image or PyMuPDF on the server.
- Image cropping is cached on disk by `(doc_id, page, bbox)` hash.
- React: hover popover on every citation chip in the Trace page and the Chat
  answer area. Popover shows the rendered crop.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] Chunk metadata includes bbox per chunk after ingestion
- [ ] PDF region endpoint returns a correctly cropped PNG
- [ ] Hovering a citation in Chat or Trace shows the crop within ~300 ms
- [ ] Crops are cached so repeated hovers don't re-render
- [ ] Citations without bbox metadata (legacy data) gracefully show a textual
      fallback

## Blocked by

- 03-trace-per-stage-timings.md
