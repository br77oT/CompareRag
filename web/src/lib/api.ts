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

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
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
  return res.json();
}

export const api = {
  ingest: (path: string) => postJson<IngestResponse>("/ingest", { path }),
  query: (question: string) => postJson<QueryResponse>("/query", { question }),
};
