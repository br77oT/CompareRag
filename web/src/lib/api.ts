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
  listResults: (datasetId: number) =>
    request<EvalResult[]>(`/datasets/${datasetId}/results`),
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
