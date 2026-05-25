// Thin fetch wrapper for the BenchRag API. Vite dev server proxies /api -> :8000.

export type RetrievedChunk = {
  chunk_id: string;
  text: string;
  score: number;
  heading_path: string[];
  page: number | null;
};

export type QueryResponse = {
  answer: string;
  retrieved: RetrievedChunk[];
};

export type IngestResponse = {
  chunks_ingested: number;
  collection: string;
};

export type Dataset = {
  id: number;
  name: string;
  corpus_path: string;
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
  ingest: (datasetId: number, path: string) =>
    request<IngestResponse>(`/datasets/${datasetId}/ingest`, {
      method: "POST",
      jsonBody: { path },
    }),
  query: (datasetId: number, question: string) =>
    request<QueryResponse>(`/datasets/${datasetId}/query`, {
      method: "POST",
      jsonBody: { question },
    }),
};
