import { useEffect, useState } from "react";
import {
  api,
  RETRIEVERS,
  type Dataset,
  type EmbedderEntry,
  type GeneratorEntry,
  type QueryResponse,
  type RetrieverName,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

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
  const [answer, setAnswer] = useState<QueryResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);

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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleIngest() {
    if (!pdfPath || datasetId === null) return;
    setBusy(true);
    setError(null);
    setIngestStatus(null);
    try {
      const r = await api.ingest(datasetId, pdfPath, embedder || undefined);
      setIngestStatus(
        `ingested ${r.chunks_ingested} chunks into ${r.collection} (embedder: ${r.embedder})`,
      );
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
    try {
      setAnswer(
        await api.query(
          datasetId,
          question,
          retriever,
          generator || undefined,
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
          <CardTitle>1. Ingest a PDF</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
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
          <Button onClick={handleAsk} disabled={busy || !question || datasetId === null}>
            Ask
          </Button>
        </CardContent>
      </Card>

      {error && (
        <Card>
          <CardContent>
            <p className="text-sm text-red-600">{error}</p>
          </CardContent>
        </Card>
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
                    <div className="flex justify-between font-mono text-slate-500">
                      <span>{r.chunk_id}</span>
                      <span>score {r.score.toFixed(3)}</span>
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
