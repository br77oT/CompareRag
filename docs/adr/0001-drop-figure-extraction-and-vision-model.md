# Drop figure/chart extraction and vision captioning

The original OfflineRag PRD extracted each figure from a PDF, captioned it with
a local vision model (via Ollama's auto-unload to free VRAM), and embedded the
caption alongside text chunks. BenchRag drops this entirely: ingestion is
text-only, and the vision model is removed from the stack. The benchmarking
purpose does not need figure retrieval to answer "which RAG approach is best,"
and removing it eliminates a whole class of complexity (vision model selection,
VRAM coordination, and an entire second model loaded during ingestion).

*Historical note:* an earlier draft of this ADR also cited LlamaServer's
single-model-per-container constraint as a reason to drop figures. The project
has since moved to Ollama (which supports multiple coexistent models with
auto-unload), so that argument no longer applies. The purpose-mismatch
argument above stands on its own and the decision is unchanged.

## Considered Options

- **Keep figures, run a parallel Ollama container for the vision model.** Two
  GPU services to coordinate, two VRAM budgets. Rejected — adds an entire
  second service for a feature that isn't load-bearing for benchmarking.
- **Keep figures, use a cloud VLM API (Claude/GPT vision) for captioning during
  ingestion.** ~$5-10 one-time per dataset, no local VRAM contention.
  Rejected — still bolts a feature onto every ingestion path and breaks the
  fully-offline default for ingestion.
- **Defer figures to a v2.** Plausible, but the abstractions for figure
  handling would still bleed into the ingestion interface today. Cleaner to
  remove the concept entirely and revisit only if a real benchmark question
  demands it.

## Consequences

- The `ingest` axis loses a meaningful variant (figure-aware vs. text-only),
  but retains comparable variants (Docling layout-aware vs. PyMuPDF vs. naive
  sentence-split, with/without table extraction).
- Datasets that are heavily figure-dependent (slide decks, financial reports
  with mostly charts) will benchmark poorly across all approaches. That is the
  correct signal — they shouldn't be ranked with a text-only system.
