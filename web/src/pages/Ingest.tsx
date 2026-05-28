import { useEffect, useMemo, useState } from "react";
import {
  api,
  type ChunkerEntry,
  type Dataset,
  type EmbedderEntry,
  type IngestionRun,
  type VectorStoreEntry,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";

type Props = {
  dataset: Dataset;
  onIngestComplete?: (runs: IngestionRun[]) => void;
};

function timeAgo(unixSeconds: number): string {
  const sec = Math.max(0, Math.round(Date.now() / 1000 - unixSeconds));
  if (sec < 60) return `${sec}s ago`;
  const min = Math.round(sec / 60);
  if (min < 60) return `${min}m ago`;
  const hr = Math.round(min / 60);
  if (hr < 24) return `${hr}h ago`;
  const day = Math.round(hr / 24);
  if (day < 30) return `${day}d ago`;
  const mo = Math.round(day / 30);
  if (mo < 12) return `${mo}mo ago`;
  return `${Math.round(mo / 12)}y ago`;
}

export function Ingest({ dataset, onIngestComplete }: Props) {
  // Prefill with the dataset's corpus_path. For single-file datasets
  // that lands the user on the exact PDF; for folder datasets they
  // only have to append a file name. Either way beats a blank input
  // when the goal is usually "re-ingest the thing already configured".
  const [pdfPath, setPdfPath] = useState(dataset.corpus_path);
  const [embedders, setEmbedders] = useState<EmbedderEntry[]>([]);
  const [embedder, setEmbedder] = useState<string>("");
  const [chunkers, setChunkers] = useState<ChunkerEntry[]>([]);
  const [chunker, setChunker] = useState<string>("");
  const [vectorStores, setVectorStores] = useState<VectorStoreEntry[]>([]);
  const [vectorStore, setVectorStore] = useState<string>("");
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);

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
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        setIngestions(await api.listIngestions(dataset.id));
      } catch {
        setIngestions([]);
      }
    })();
    // Reset the prefilled path when the operator switches datasets in
    // place (e.g. ?dataset=3 → ?dataset=4 via URL). Clobbering any
    // in-progress edit is the right call — they just changed dataset,
    // they don't want the previous dataset's path lingering.
    setPdfPath(dataset.corpus_path);
  }, [dataset.id, dataset.corpus_path]);

  async function handleIngest() {
    if (!pdfPath) return;
    setBusy(true);
    setError(null);
    setStatus(null);
    try {
      const r = await api.ingest(dataset.id, pdfPath, {
        chunker: chunker || undefined,
        embedder: embedder || undefined,
        vector_store: vectorStore || undefined,
      });
      const prefix = r.cached ? "cache hit:" : "ingested";
      setStatus(
        `${prefix} ${r.chunks_ingested} chunks in ${r.collection} ` +
          `(chunker: ${r.chunker}, embedder: ${r.embedder}, ` +
          `store: ${r.vector_store})`,
      );
      const next = await api.listIngestions(dataset.id);
      setIngestions(next);
      onIngestComplete?.(next);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="space-y-6 p-6">
      <PageHeader
        title="Ingest"
        description="Load a PDF into this dataset using a chosen chunker, embedder, and vector store. Each unique combination becomes one cached collection — running Ingest again with the same tuple is a no-op."
        plainEnglish={
          <>
            Ingesting a PDF means four things: read the file, break it into
            smaller passages (called{" "}
            <Term define="A short passage of text the document was split into. The whole document is sliced into many of these so each search result is small enough to feed back to a language model.">
              chunks
            </Term>
            ), turn each passage into a list of numbers that captures its
            meaning (an{" "}
            <Term define="A list of numbers (typically a few hundred long) that represents the meaning of a piece of text. Passages with similar meanings end up with similar numbers, which is what makes meaning-based search possible.">
              embedding
            </Term>
            ), and store those numbers in a database we can search through (a
            vector store). You only need to do this once per combination of
            settings — the same PDF + same settings is reused next time.
          </>
        }
      />

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center justify-between">
            <span>Ingest a PDF</span>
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
          <Button onClick={handleIngest} disabled={busy || !pdfPath}>
            Ingest
          </Button>
          {status && <p className="text-sm text-emerald-700">{status}</p>}
          {error && <p className="text-sm text-red-600">{error}</p>}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Done ingestions for this dataset</CardTitle>
        </CardHeader>
        <CardContent>
          {ingestions.length === 0 ? (
            <p className="text-sm text-slate-500">No ingestions yet.</p>
          ) : (
            <div className="text-xs">
              <div className="mb-1 flex gap-x-3 border-b border-slate-100 px-1 pb-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                <span className="w-10">#</span>
                <span className="min-w-0 flex-1">Collection</span>
                <span className="min-w-0 flex-[2]">Pipeline</span>
                <span className="w-20 text-right">Chunks</span>
                <span className="w-14 text-right">Time</span>
                <span className="w-20 text-right">Created</span>
              </div>
              <ul className="space-y-1" aria-label="ingestions">
                {ingestions.map((r) => {
                  const totalMs =
                    (r.timings.parse ?? 0) +
                    (r.timings.chunk ?? 0) +
                    (r.timings.embed ?? 0);
                  const totalLabel =
                    totalMs >= 1000
                      ? `${(totalMs / 1000).toFixed(1)}s`
                      : `${Math.round(totalMs)}ms`;
                  return (
                    <li
                      key={r.id}
                      className="flex gap-x-3 px-1 text-slate-500"
                    >
                      <span className="w-10 font-mono text-slate-400">
                        #{r.id}
                      </span>
                      <span className="min-w-0 flex-1 truncate font-mono text-slate-600">
                        {r.collection}
                      </span>
                      <span className="min-w-0 flex-[2] truncate">
                        {r.parser} · {r.chunker} · {r.embedder} ·{" "}
                        {r.vector_store}
                      </span>
                      <span className="w-20 text-right">
                        {r.chunks_ingested} chunks
                      </span>
                      <span className="w-14 text-right">{totalLabel}</span>
                      <span className="w-20 text-right">
                        {timeAgo(r.created_at)}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          )}
          <p className="mt-4 text-xs text-slate-500">
            <strong className="font-semibold text-slate-700">
              Why multiple rows?
            </strong>{" "}
            Each unique{" "}
            <span className="font-mono">
              (parser × chunker × embedder × vector store)
            </span>{" "}
            tuple gets its own cached Qdrant collection and counts as its
            own ingestion. BenchRag's job is to score different setups
            against the same corpus + goldens, so you typically ingest the
            document several times (different chunker, different embedder,
            different store) and the Leaderboard ranks the approaches
            side-by-side. Re-running with the same tuple is a no-op cache
            hit; a new tuple kicks off a fresh ingestion and a new row here.
          </p>
        </CardContent>
      </Card>
    </div>
  );
}
