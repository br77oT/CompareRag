// Thin fetch wrapper for the BenchRag API. Vite dev server proxies /api -> :8000.

export type RetrievedChunk = {
  chunk_id: string;
  text: string;
  score: number;
  heading_path: string[];
  page: number | null;
  // Slice 16: identifiers for the source PDF region a citation came
  // from. ``doc_id`` is the short, stable hash that
  // ``GET /pdf/{doc_id}/page/{n}/region`` resolves; ``bbox`` is the
  // ``[x0, y0, x1, y1]`` in PDF canvas units (top-left origin). Both
  // ``null`` for legacy chunks ingested before slice 16, in which case
  // the citation hover falls back to a text snippet.
  doc_id: string | null;
  bbox: number[] | null;
};

export type RetrieverName = "dense" | "bm25" | "hybrid" | "hybrid_rerank";

export const RETRIEVERS: { id: RetrieverName; label: string }[] = [
  { id: "dense", label: "Dense" },
  { id: "bm25", label: "BM25" },
  { id: "hybrid", label: "Hybrid (RRF)" },
  { id: "hybrid_rerank", label: "Hybrid + Rerank" },
];

export type QueryResponse = {
  answer: string;
  retrieved: RetrievedChunk[];
  trace_id: number;
  retriever: RetrieverName;
  generator: string;
};

// Slice 18: spot-check compare across retrievers.
export type RetrieveStageTiming = {
  stage_name: string;
  duration_ms: number;
};

export type RetrieveCompareItem = {
  retriever: RetrieverName;
  hits: RetrievedChunk[];
  stage_timings: RetrieveStageTiming[];
  trace_id: number;
};

export type RetrieveCompareResponse = {
  question: string;
  results: RetrieveCompareItem[];
};

export type TraceStage = {
  stage_name: string;
  started_at: number;
  duration_ms: number;
};

export type Trace = {
  id: number;
  dataset_id: number;
  stages: TraceStage[];
  retrieval_results: RetrievedChunk[];
  prompt: string;
  prompt_tokens: number;
  completion_tokens: number;
  answer: string;
  created_at: number;
  retriever: RetrieverName;
  generator: string;
  // Slice 08: USD cost for this query (embed_query + generate tokens
  // converted via the static price table). 0 for local-only pipelines.
  // ``prices_as_of`` is the date stamp on the price table at save time;
  // the UI renders it as the "prices as of <date>" disclaimer.
  cost_usd: number;
  prices_as_of: string;
};

export type GeneratorEntry = {
  id: string;
  label: string;
  available: boolean;
  reason: string;
};

export type EmbedderEntry = {
  id: string;
  label: string;
  available: boolean;
  reason: string;
  dimension: number;
};

export type ChunkerEntry = {
  id: string;
  label: string;
  available: boolean;
  reason: string;
};

export type VectorStoreEntry = {
  id: string;
  label: string;
  available: boolean;
  reason: string;
};

export type IngestResponse = {
  chunks_ingested: number;
  collection: string;
  parser: string;
  chunker: string;
  embedder: string;
  vector_store: string;
  cached: boolean;
};

export type IngestionRun = {
  id: number;
  parser: string;
  chunker: string;
  embedder: string;
  vector_store: string;
  content_hash: string;
  collection: string;
  status: string;
  timings: Record<string, number>;
  chunks_ingested: number;
  created_at: number;
};

export type Dataset = {
  id: number;
  name: string;
  corpus_path: string;
  created_at: number;
  embedder: string;
};

// Slice 09: one row per (dataset, approach, dimension="qa") eval.
export type EvalResult = {
  id: number;
  dataset_id: number;
  dimension: string;
  parser: string;
  chunker: string;
  embedder: string;
  retriever: string;
  generator: string;
  vector_store: string;
  sample_count: number;
  recall_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  answer_relevancy: number;
  citation_accuracy: number;
  stage_p50_ms: Record<string, number>;
  stage_p95_ms: Record<string, number>;
  total_cost_usd: number;
  judge_model: string;
  judge_bias_flag: boolean;
  // Slice 10: one representative trace_id from the eval run so the
  // leaderboard can navigate "click row → trace from this approach".
  // ``null`` for rows persisted before slice 10's migration.
  sample_trace_id: number | null;
  created_at: number;
  // Slice 14: non-QA dimensions on the same row. ``null`` when the
  // dimension wasn't evaluated; a float in ``[0, 1]`` otherwise.
  connection_score?: number | null;
  claim_score?: number | null;
  // Wall-clock duration of the eval run in milliseconds. ``null`` on
  // rows written before the column existed.
  total_runtime_ms?: number | null;
};

// Slice 14: Chat-mode "Connect" / "Claim" structured outputs.
export type ConnectionEvidence = { chunk_id: string; quote: string };

export type ConnectionLink = {
  claim: string;
  evidence: ConnectionEvidence[];
  confidence: number;
};

export type ConnectionReport = {
  idea_a: string;
  idea_b: string;
  links: ConnectionLink[];
  no_connection_found: boolean;
};

export type ClaimEvidenceLabel = "support" | "refute" | "neutral";

export type ClaimEvidenceItem = {
  chunk_id: string;
  quote: string;
  label: ClaimEvidenceLabel;
};

export type ClaimStance = "supported" | "refuted" | "mixed" | "no_evidence";

export type ClaimVerdict = {
  claim: string;
  stance: ClaimStance;
  confidence: number;
  evidence: ClaimEvidenceItem[];
  rationale: string;
};

// Slice 17: golden-data editor types. Mirror the on-disk JSON shape
// produced by ``benchrag/{evals,connections,claims}/golden.py``.
export type GoldenQADifficulty = "easy" | "medium" | "hard";
export type GoldenQASource = "synthetic" | "curated";

export type GoldenQA = {
  id: string;
  question: string;
  answer_texts: string[];
  answer_chunk_ids: string[];
  difficulty: GoldenQADifficulty;
  tags: string[];
  source: GoldenQASource;
  notes: string | null;
};

export type GoldenLink = {
  claim_summary: string;
  expected_chunk_ids: string[];
};

export type GoldenConnection = {
  id: string;
  idea_a: string;
  idea_b: string;
  expected_links: GoldenLink[];
  notes: string | null;
};

export type GoldenStance =
  | "supported"
  | "refuted"
  | "mixed"
  | "no_evidence";

export type GoldenEvidence = {
  chunk_id: string;
  label: ClaimEvidenceLabel;
};

export type GoldenClaim = {
  id: string;
  claim: string;
  expected_stance: GoldenStance;
  expected_evidence: GoldenEvidence[];
  notes: string | null;
};

// Slice 12: a sweep is a cross-product of axes against a dataset.
// The planner runs without persisting and returns this Plan shape;
// confirming persists a Sweep + its QueryCells in ``queued`` state.
export type SweepAxes = {
  parsers: string[];
  chunkers: string[];
  embedders: string[];
  vector_stores: string[];
  retrievers: string[];
  generators: string[];
};

export type IngestionConfigOut = {
  parser: string;
  chunker: string;
  embedder: string;
  vector_store: string;
  content_hash: string;
  cached: boolean;
};

export type CellEstimate = {
  parser: string;
  chunker: string;
  embedder: string;
  vector_store: string;
  retriever: string;
  generator: string;
  content_hash: string;
  estimate_runtime_ms: number;
  estimate_cost_usd: number;
};

export type SweepPlan = {
  total_cells: number;
  unique_ingestions_count: number;
  cached_ingestions_count: number;
  new_ingestions_count: number;
  estimate_runtime_ms: number;
  estimate_cost_usd: number;
  cells: CellEstimate[];
  unique_ingestions: IngestionConfigOut[];
  axis_breakdown: Record<string, Record<string, number>>;
  axes: SweepAxes;
};

export type SweepRow = {
  id: number;
  dataset_id: number;
  status: string;
  estimate_runtime_ms: number;
  estimate_cost_usd: number;
  axes: SweepAxes;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
  // Slice 22: optional judge override; ``null`` falls back to the API's
  // default judge (``ollama:qwen2.5:14b-instruct``).
  judge: string | null;
};

// Slice 13: per-cell row inside one sweep. ``status`` advances through
// queued → running → done | failed | cancelled. ``result_summary`` is
// populated when status=='done' (qa_score / total_latency_ms / cost).
export type QueryCellResultSummary = {
  qa_score: number;
  connection_score: number | null;
  claim_score: number | null;
  total_latency_ms: number;
  cost_usd: number;
};

export type QueryCell = {
  id: number;
  sweep_id: number;
  parser: string;
  chunker: string;
  embedder: string;
  vector_store: string;
  retriever: string;
  generator: string;
  content_hash: string;
  status: string;
  created_at: number;
  started_at: number | null;
  completed_at: number | null;
  error_class: string | null;
  error_message: string | null;
  result_summary: QueryCellResultSummary | null;
};

// SSE event payloads emitted by GET /sweeps/:id/events.
export type SweepEvent =
  | {
      type: "cell_started";
      cell_id: number;
      approach: {
        parser: string;
        chunker: string;
        embedder: string;
        vector_store: string;
        retriever: string;
        generator: string;
      };
      started_at: number;
    }
  | {
      type: "stage_completed";
      cell_id: number;
      stage_name: string;
      duration_ms: number;
      completed_at: number;
    }
  | {
      type: "cell_done";
      cell_id: number;
      result_summary: QueryCellResultSummary;
      completed_at: number;
    }
  | {
      type: "cell_failed";
      cell_id: number;
      error_class: string;
      error_message: string;
      completed_at: number;
    }
  | {
      type: "sweep_done";
      sweep_id: number;
      total_cells: number;
      succeeded: number;
      failed: number;
      cancelled: number;
      total_runtime_ms: number;
      total_cost_usd: number;
      completed_at?: number;
    };

async function request<T>(
  path: string,
  init: RequestInit & { jsonBody?: unknown } = {},
): Promise<T> {
  const { jsonBody, headers, ...rest } = init;
  const res = await fetch(`/api${path}`, {
    headers: {
      ...(jsonBody !== undefined ? { "Content-Type": "application/json" } : {}),
      ...(headers ?? {}),
    },
    body: jsonBody !== undefined ? JSON.stringify(jsonBody) : init.body,
    ...rest,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const data = await res.json();
      if (data?.detail) detail = data.detail;
    } catch {
      // swallow
    }
    throw new Error(detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json();
}

export const api = {
  listDatasets: () => request<Dataset[]>("/datasets"),
  createDataset: (name: string, corpus_path: string) =>
    request<Dataset>("/datasets", { method: "POST", jsonBody: { name, corpus_path } }),
  deleteDataset: (id: number) =>
    request<void>(`/datasets/${id}`, { method: "DELETE" }),
  ingest: (
    datasetId: number,
    path: string,
    opts: {
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
    } = {},
  ) =>
    request<IngestResponse>(`/datasets/${datasetId}/ingest`, {
      method: "POST",
      jsonBody: { path, ...opts },
    }),
  listIngestions: (datasetId: number) =>
    request<IngestionRun[]>(`/datasets/${datasetId}/ingestions`),
  query: (
    datasetId: number,
    question: string,
    retriever: RetrieverName = "dense",
    opts: {
      generator?: string;
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
    } = {},
  ) =>
    request<QueryResponse>(`/datasets/${datasetId}/query`, {
      method: "POST",
      jsonBody: { question, retriever, ...opts },
    }),
  retrieveCompare: (
    datasetId: number,
    question: string,
    retrievers: RetrieverName[],
    opts: {
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
    } = {},
  ) =>
    request<RetrieveCompareResponse>(
      `/datasets/${datasetId}/retrieve_compare`,
      {
        method: "POST",
        jsonBody: { question, retrievers, ...opts },
      },
    ),
  // Slice 09: run the QA eval for one approach against the dataset's
  // golden set. Returns the resulting EvalResult row (also persisted).
  runEval: (
    datasetId: number,
    body: {
      retriever: RetrieverName;
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
      generator?: string;
      judge?: string;
    },
  ) =>
    request<EvalResult>(`/datasets/${datasetId}/evals/run`, {
      method: "POST",
      jsonBody: body,
    }),
  // Streaming variant: starts the eval on the server and returns a
  // ``job_id`` the caller hands to ``EventSource`` via
  // :func:`evalEventsUrl`. The shape of ``body`` matches ``runEval``.
  runEvalStream: (
    datasetId: number,
    body: {
      retriever: RetrieverName;
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
      generator?: string;
      judge?: string;
    },
  ) =>
    request<{ job_id: string; total: number }>(
      `/datasets/${datasetId}/evals/run-stream`,
      { method: "POST", jsonBody: body },
    ),
  evalEventsUrl: (datasetId: number, jobId: string) =>
    `/api/datasets/${datasetId}/evals/run-stream/${jobId}/events`,
  listResults: (datasetId: number) =>
    request<EvalResult[]>(`/datasets/${datasetId}/results`),
  // Slice 14: Chat-mode Connect / Claim endpoints. The eval-side
  // ``/evals/connect`` + ``/evals/claim`` flow piggybacks on the
  // existing ``runEval`` shape.
  connect: (
    datasetId: number,
    idea_a: string,
    idea_b: string,
    opts: {
      retriever?: RetrieverName;
      generator?: string;
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
    } = {},
  ) =>
    request<ConnectionReport>(`/datasets/${datasetId}/connect`, {
      method: "POST",
      jsonBody: { idea_a, idea_b, ...opts },
    }),
  claim: (
    datasetId: number,
    claim: string,
    opts: {
      retriever?: RetrieverName;
      generator?: string;
      chunker?: string;
      embedder?: string;
      parser?: string;
      vector_store?: string;
    } = {},
  ) =>
    request<ClaimVerdict>(`/datasets/${datasetId}/claim`, {
      method: "POST",
      jsonBody: { claim, ...opts },
    }),
  // Slice 12: sweep planner + confirm-and-run. Slice 22: optional
  // ``judge`` round-trips on both endpoints — the planner ignores it
  // but the persisted sweep row carries it so the executor can forward
  // it to every eval call.
  planSweep: (
    datasetId: number,
    axes: SweepAxes,
    judge: string | null = null,
  ) =>
    request<SweepPlan>(`/datasets/${datasetId}/sweeps/plan`, {
      method: "POST",
      jsonBody: { axes, judge },
    }),
  createSweep: (
    datasetId: number,
    axes: SweepAxes,
    judge: string | null = null,
  ) =>
    request<SweepRow>(`/datasets/${datasetId}/sweeps`, {
      method: "POST",
      jsonBody: { axes, judge },
    }),
  listSweeps: (datasetId: number) =>
    request<SweepRow[]>(`/datasets/${datasetId}/sweeps`),
  getSweep: (sweepId: number) => request<SweepRow>(`/sweeps/${sweepId}`),
  listSweepCells: (sweepId: number) =>
    request<QueryCell[]>(`/sweeps/${sweepId}/cells`),
  // Slice 13: kick off execution. Returns the sweep's final status (the
  // server runs cells synchronously inside the request; the SSE
  // endpoint then replays the buffered events for the UI's timeline).
  runSweep: (sweepId: number) =>
    request<{ sweep_id: number; status: string }>(`/sweeps/${sweepId}/run`, {
      method: "POST",
    }),
  cancelSweep: (sweepId: number) =>
    request<{ sweep_id: number; status: string }>(
      `/sweeps/${sweepId}/cancel`,
      { method: "POST" },
    ),
  // SSE: returns the URL the page passes to `new EventSource(...)`.
  // Vite proxies /api -> the API server so EventSource follows the
  // same origin as the rest of the app.
  sweepEventsUrl: (sweepId: number) => `/api/sweeps/${sweepId}/events`,
  // Slice 17: goldens CRUD + synthesize. PUT replaces the full list on
  // disk; the operator's React editor sends the edited array back as a
  // whole. Synthesize appends new entries and returns just the newly
  // generated rows.
  listQaGoldens: (datasetId: number) =>
    request<GoldenQA[]>(`/datasets/${datasetId}/goldens/qa`),
  putQaGoldens: (datasetId: number, entries: GoldenQA[]) =>
    request<GoldenQA[]>(`/datasets/${datasetId}/goldens/qa`, {
      method: "PUT",
      jsonBody: entries,
    }),
  synthesizeQaGoldens: (
    datasetId: number,
    n: number,
    opts: { seed?: number } = {},
  ) =>
    request<GoldenQA[]>(`/datasets/${datasetId}/goldens/qa/synthesize`, {
      method: "POST",
      jsonBody: { n, ...opts },
    }),
  listConnectionGoldens: (datasetId: number) =>
    request<GoldenConnection[]>(
      `/datasets/${datasetId}/goldens/connections`,
    ),
  putConnectionGoldens: (datasetId: number, entries: GoldenConnection[]) =>
    request<GoldenConnection[]>(
      `/datasets/${datasetId}/goldens/connections`,
      { method: "PUT", jsonBody: entries },
    ),
  listClaimGoldens: (datasetId: number) =>
    request<GoldenClaim[]>(`/datasets/${datasetId}/goldens/claims`),
  putClaimGoldens: (datasetId: number, entries: GoldenClaim[]) =>
    request<GoldenClaim[]>(`/datasets/${datasetId}/goldens/claims`, {
      method: "PUT",
      jsonBody: entries,
    }),
  // Slice 23: one-click bootstrap of QA + connections + claims. Returns
  // a job id the page hands to EventSource to stream progress.
  synthesizeAllGoldens: (
    datasetId: number,
    n: number,
    opts: { seed?: number } = {},
  ) =>
    request<{ job_id: string }>(
      `/datasets/${datasetId}/goldens/synthesize-all`,
      { method: "POST", jsonBody: { n, ...opts } },
    ),
  synthEventsUrl: (datasetId: number, jobId: string) =>
    `/api/datasets/${datasetId}/goldens/synthesize-all/${jobId}/events`,
  getTrace: (id: number) => request<Trace>(`/traces/${id}`),
  listGenerators: () => request<GeneratorEntry[]>("/generators"),
  listEmbedders: () => request<EmbedderEntry[]>("/embedders"),
  listChunkers: () => request<ChunkerEntry[]>("/chunkers"),
  listVectorStores: () => request<VectorStoreEntry[]>("/vector_stores"),
  // Slice 16: returns the API path for a cropped PDF page region. The
  // server is content-addressed so repeated hovers hit the on-disk
  // cache; the browser also caches via the immutable Cache-Control
  // headers the endpoint sets.
  pdfRegionUrl: (doc_id: string, page: number, bbox: number[]) =>
    `/api/pdf/${doc_id}/page/${page}/region?bbox=${bbox.join(",")}`,
};
