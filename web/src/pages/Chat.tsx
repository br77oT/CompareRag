import { useEffect, useMemo, useState } from "react";
import {
  api,
  RETRIEVERS,
  type ChunkerEntry,
  type Dataset,
  type EmbedderEntry,
  type GeneratorEntry,
  type IngestionRun,
  type QueryResponse,
  type RetrieveCompareResponse,
  type RetrieverName,
  type VectorStoreEntry,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CitationChip } from "@/components/CitationChip";

type ChatProps = {
  onViewTrace?: (traceId: number) => void;
};

export function Chat({ onViewTrace }: ChatProps = {}) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState<number | null>(null);
  const [pdfPath, setPdfPath] = useState("");
  const [question, setQuestion] = useState("");
  const [retriever, setRetriever] = useState<RetrieverName>("dense");
  const [generators, setGenerators] = useState<GeneratorEntry[]>([]);
  const [generator, setGenerator] = useState<string>("");
  const [embedders, setEmbedders] = useState<EmbedderEntry[]>([]);
  const [embedder, setEmbedder] = useState<string>("");
  const [chunkers, setChunkers] = useState<ChunkerEntry[]>([]);
  const [chunker, setChunker] = useState<string>("");
  const [vectorStores, setVectorStores] = useState<VectorStoreEntry[]>([]);
  const [vectorStore, setVectorStore] = useState<string>("");
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [answer, setAnswer] = useState<QueryResponse | null>(null);
  const [compare, setCompare] = useState<RetrieveCompareResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);

  // Slice 07: a "Cached" badge appears when the currently-selected
  // (parser, chunker, embedder, vector_store) tuple already has a done
  // IngestionRun. Slice 15 added vector_store as the fourth dimension —
  // the same chunks ingested into local Qdrant and Pinecone are two
  // distinct cached runs.
  const isCached = useMemo(() => {
    if (!chunker || !embedder || !vectorStore) return false;
    return ingestions.some(
      (r) =>
        r.status === "done" &&
        r.parser === "docling" &&
        r.chunker === chunker &&
        r.embedder === embedder &&
        r.vector_store === vectorStore,
    );
  }, [ingestions, chunker, embedder, vectorStore]);

  useEffect(() => {
    void (async () => {
      try {
        const list = await api.listDatasets();
        setDatasets(list);
        if (list.length > 0 && datasetId === null) setDatasetId(list[0].id);
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
    void (async () => {
      try {
        const gens = await api.listGenerators();
        setGenerators(gens);
        // Pick the first available generator as the default.
        const firstAvailable = gens.find((g) => g.available);
        if (firstAvailable) setGenerator(firstAvailable.id);
      } catch {
        // /generators outage shouldn't block the page.
      }
    })();
    void (async () => {
      try {
        const embs = await api.listEmbedders();
        setEmbedders(embs);
        const firstAvailable = embs.find((e) => e.available);
        if (firstAvailable) setEmbedder(firstAvailable.id);
      } catch {
        // /embedders outage shouldn't block the page.
      }
    })();
    void (async () => {
      try {
        const cks = await api.listChunkers();
        setChunkers(cks);
        const firstAvailable = cks.find((c) => c.available);
        if (firstAvailable) setChunker(firstAvailable.id);
      } catch {
        // /chunkers outage shouldn't block the page.
      }
    })();
    void (async () => {
      try {
        const vs = await api.listVectorStores();
        setVectorStores(vs);
        const firstAvailable = vs.find((v) => v.available);
        if (firstAvailable) setVectorStore(firstAvailable.id);
      } catch {
        // /vector_stores outage shouldn't block the page.
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (datasetId === null) {
      setIngestions([]);
      return;
    }
    void (async () => {
      try {
        setIngestions(await api.listIngestions(datasetId));
      } catch {
        setIngestions([]);
      }
    })();
  }, [datasetId]);

  async function handleIngest() {
    if (!pdfPath || datasetId === null) return;
    setBusy(true);
    setError(null);
    setIngestStatus(null);
    try {
      const r = await api.ingest(datasetId, pdfPath, {
        chunker: chunker || undefined,
        embedder: embedder || undefined,
        vector_store: vectorStore || undefined,
      });
      const prefix = r.cached ? "cache hit:" : "ingested";
      setIngestStatus(
        `${prefix} ${r.chunks_ingested} chunks in ${r.collection} ` +
          `(chunker: ${r.chunker}, embedder: ${r.embedder}, ` +
          `store: ${r.vector_store})`,
      );
      // Refresh the cached-runs list so the badge updates immediately.
      setIngestions(await api.listIngestions(datasetId));
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleAsk() {
    if (!question || datasetId === null) return;
    setBusy(true);
    setError(null);
    setAnswer(null);
    setCompare(null);
    try {
      setAnswer(
        await api.query(datasetId, question, retriever, {
          generator: generator || undefined,
          chunker: chunker || undefined,
          embedder: embedder || undefined,
          vector_store: vectorStore || undefined,
        }),
      );
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleCompare() {
    if (!question || datasetId === null) return;
    setBusy(true);
    setError(null);
    setAnswer(null);
    setCompare(null);
    try {
      setCompare(
        await api.retrieveCompare(
          datasetId,
          question,
          RETRIEVERS.map((r) => r.id),
          {
            chunker: chunker || undefined,
            embedder: embedder || undefined,
            vector_store: vectorStore || undefined,
          },
        ),
      );
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">BenchRag — Chat</h1>

      <Card>
        <CardHeader>
          <CardTitle>Dataset</CardTitle>
        </CardHeader>
        <CardContent>
          {datasets.length === 0 ? (
            <p className="text-sm text-amber-700">
              No datasets yet. Create one on the Datasets page first.
            </p>
          ) : (
            <select
              aria-label="dataset"
              className="w-full rounded border border-slate-200 p-2 text-sm"
              value={datasetId ?? ""}
              onChange={(e) => setDatasetId(Number(e.target.value))}
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name}
                </option>
              ))}
            </select>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center justify-between">
            <span>1. Ingest a PDF</span>
            {isCached && (
              <span
                aria-label="cached"
                className="rounded-full bg-emerald-100 px-2 py-0.5 text-xs font-medium text-emerald-700"
              >
                Cached
              </span>
            )}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="chunker"
                className="block text-xs font-semibold uppercase text-slate-500"
              >
                Chunker
              </label>
              <select
                id="chunker"
                aria-label="chunker"
                className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                value={chunker}
                onChange={(e) => setChunker(e.target.value)}
              >
                {chunkers.length === 0 && <option value="">(loading…)</option>}
                {chunkers.map((c) => (
                  <option
                    key={c.id}
                    value={c.id}
                    disabled={!c.available}
                    title={c.available ? undefined : c.reason}
                  >
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label
                htmlFor="embedder"
                className="block text-xs font-semibold uppercase text-slate-500"
              >
                Embedder
              </label>
              <select
                id="embedder"
                aria-label="embedder"
                className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                value={embedder}
                onChange={(e) => setEmbedder(e.target.value)}
              >
                {embedders.length === 0 && <option value="">(loading…)</option>}
                {embedders.map((e) => (
                  <option
                    key={e.id}
                    value={e.id}
                    disabled={!e.available}
                    title={e.available ? undefined : e.reason}
                  >
                    {e.available
                      ? `${e.label} (${e.dimension}d)`
                      : `${e.label} — ${e.reason}`}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div>
            <label
              htmlFor="vector_store"
              className="block text-xs font-semibold uppercase text-slate-500"
            >
              Vector store
            </label>
            <select
              id="vector_store"
              aria-label="vector store"
              className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
              value={vectorStore}
              onChange={(e) => setVectorStore(e.target.value)}
            >
              {vectorStores.length === 0 && (
                <option value="">(loading…)</option>
              )}
              {vectorStores.map((v) => (
                <option
                  key={v.id}
                  value={v.id}
                  disabled={!v.available}
                  title={v.available ? undefined : v.reason}
                >
                  {v.available ? v.label : `${v.label} — ${v.reason}`}
                </option>
              ))}
            </select>
          </div>
          <Input
            placeholder="/absolute/path/to/file.pdf"
            value={pdfPath}
            onChange={(e) => setPdfPath(e.target.value)}
            aria-label="pdf path"
          />
          <Button onClick={handleIngest} disabled={busy || !pdfPath || datasetId === null}>
            Ingest
          </Button>
          {ingestStatus && <p className="text-sm text-emerald-700">{ingestStatus}</p>}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>2. Ask a question</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label
                htmlFor="retriever"
                className="block text-xs font-semibold uppercase text-slate-500"
              >
                Retriever
              </label>
              <select
                id="retriever"
                aria-label="retriever"
                className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                value={retriever}
                onChange={(e) => setRetriever(e.target.value as RetrieverName)}
              >
                {RETRIEVERS.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label
                htmlFor="generator"
                className="block text-xs font-semibold uppercase text-slate-500"
              >
                Generator
              </label>
              <select
                id="generator"
                aria-label="generator"
                className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                value={generator}
                onChange={(e) => setGenerator(e.target.value)}
              >
                {generators.length === 0 && (
                  <option value="">(loading…)</option>
                )}
                {generators.map((g) => (
                  <option
                    key={g.id}
                    value={g.id}
                    disabled={!g.available}
                    title={g.available ? undefined : g.reason}
                  >
                    {g.available ? g.label : `${g.label} — ${g.reason}`}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <Input
            placeholder="What does the document say about …?"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !busy && handleAsk()}
            aria-label="question"
          />
          <div className="flex gap-2">
            <Button onClick={handleAsk} disabled={busy || !question || datasetId === null}>
              Ask
            </Button>
            <Button
              onClick={handleCompare}
              disabled={busy || !question || datasetId === null}
              className="bg-slate-100 text-slate-900 shadow-none hover:bg-slate-200"
            >
              Compare retrievers
            </Button>
          </div>
        </CardContent>
      </Card>

      {error && (
        <Card>
          <CardContent>
            <p className="text-sm text-red-600">{error}</p>
          </CardContent>
        </Card>
      )}

      {compare && (
        <div
          className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4"
          aria-label="retriever comparison"
        >
          {compare.results.map((item) => {
            const totalMs = item.stage_timings.reduce(
              (acc, t) => acc + t.duration_ms,
              0,
            );
            const label =
              RETRIEVERS.find((r) => r.id === item.retriever)?.label ??
              item.retriever;
            return (
              <Card key={item.retriever}>
                <CardHeader>
                  <CardTitle className="text-base">{label}</CardTitle>
                </CardHeader>
                <CardContent className="space-y-3">
                  {item.hits.length === 0 ? (
                    <p className="text-xs text-slate-500">No hits.</p>
                  ) : (
                    <ul className="space-y-2">
                      {item.hits.map((h) => (
                        <li
                          key={h.chunk_id}
                          className="rounded border border-slate-100 p-2 text-xs"
                        >
                          <div className="flex justify-between text-slate-500">
                            <CitationChip chunk={h} />
                            <span className="font-mono">
                              {h.score.toFixed(3)}
                            </span>
                          </div>
                          {(h.page !== null || h.heading_path.length > 0) && (
                            <p className="mt-1 text-slate-500">
                              {h.page !== null && `p${h.page}`}
                              {h.page !== null && h.heading_path.length > 0 && " · "}
                              {h.heading_path.join(" › ")}
                            </p>
                          )}
                          <p className="mt-1 line-clamp-3">{h.text}</p>
                        </li>
                      ))}
                    </ul>
                  )}
                  <div className="flex items-center justify-between border-t border-slate-100 pt-2 text-xs text-slate-500">
                    <span>{totalMs} ms</span>
                    {onViewTrace && (
                      <button
                        type="button"
                        onClick={() => onViewTrace(item.trace_id)}
                        className="font-semibold text-blue-600 underline"
                        aria-label={`view trace for ${label}`}
                      >
                        View trace →
                      </button>
                    )}
                  </div>
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}

      {answer && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center justify-between">
              <span>Answer</span>
              {onViewTrace && (
                <button
                  type="button"
                  onClick={() => onViewTrace(answer.trace_id)}
                  className="text-xs font-normal text-blue-600 underline"
                  aria-label="view trace"
                >
                  View Trace
                </button>
              )}
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <p className="whitespace-pre-wrap text-sm">{answer.answer}</p>
            <div className="space-y-2">
              <h4 className="text-xs font-semibold uppercase text-slate-500">Sources</h4>
              <ul className="space-y-2">
                {answer.retrieved.map((r) => (
                  <li key={r.chunk_id} className="rounded border border-slate-100 p-2 text-xs">
                    <div className="flex justify-between text-slate-500">
                      <CitationChip chunk={r} />
                      <span className="font-mono">score {r.score.toFixed(3)}</span>
                    </div>
                    <p className="mt-1 line-clamp-3">{r.text}</p>
                  </li>
                ))}
              </ul>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
