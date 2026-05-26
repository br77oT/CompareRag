import { useEffect, useMemo, useState } from "react";
import {
  api,
  RETRIEVERS,
  type Dataset,
  type GeneratorEntry,
  type IngestionRun,
  type QueryResponse,
  type RetrieveCompareResponse,
  type RetrieverName,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { CitationChip } from "@/components/CitationChip";

type ChatProps = {
  dataset: Dataset;
  onViewTrace?: (traceId: number) => void;
  onGotoIngest?: () => void;
};

export function Chat({ dataset, onViewTrace, onGotoIngest }: ChatProps) {
  const [question, setQuestion] = useState("");
  const [retriever, setRetriever] = useState<RetrieverName>("dense");
  const [generators, setGenerators] = useState<GeneratorEntry[]>([]);
  const [generator, setGenerator] = useState<string>("");
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  // Slice 19: the operator picks an existing done IngestionRun instead of
  // re-specifying (chunker, embedder, vector_store) at query time. The
  // dropdown stores the run id; chunker/embedder/vector_store are
  // derived from it when /query is called.
  const [ingestionId, setIngestionId] = useState<number | null>(null);
  const [answer, setAnswer] = useState<QueryResponse | null>(null);
  const [compare, setCompare] = useState<RetrieveCompareResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const doneIngestions = useMemo(
    () => ingestions.filter((r) => r.status === "done"),
    [ingestions],
  );

  const selectedIngestion = useMemo(
    () => doneIngestions.find((r) => r.id === ingestionId) ?? null,
    [doneIngestions, ingestionId],
  );

  useEffect(() => {
    void (async () => {
      try {
        const gens = await api.listGenerators();
        setGenerators(gens);
        const firstAvailable = gens.find((g) => g.available);
        if (firstAvailable) setGenerator(firstAvailable.id);
      } catch {
        // /generators outage shouldn't block the page.
      }
    })();
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        const rs = await api.listIngestions(dataset.id);
        setIngestions(rs);
        // Default to the most recent done ingestion (highest id wins —
        // list_runs_for_dataset orders by id).
        const done = rs.filter((r) => r.status === "done");
        if (done.length > 0) setIngestionId(done[done.length - 1].id);
        else setIngestionId(null);
      } catch {
        setIngestions([]);
        setIngestionId(null);
      }
    })();
  }, [dataset.id]);

  const ingestOpts = useMemo(() => {
    if (!selectedIngestion) return {};
    return {
      chunker: selectedIngestion.chunker,
      embedder: selectedIngestion.embedder,
      vector_store: selectedIngestion.vector_store,
    };
  }, [selectedIngestion]);

  async function handleAsk() {
    if (!question || !selectedIngestion) return;
    setBusy(true);
    setError(null);
    setAnswer(null);
    setCompare(null);
    try {
      setAnswer(
        await api.query(dataset.id, question, retriever, {
          generator: generator || undefined,
          ...ingestOpts,
        }),
      );
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleCompare() {
    if (!question || !selectedIngestion) return;
    setBusy(true);
    setError(null);
    setAnswer(null);
    setCompare(null);
    try {
      setCompare(
        await api.retrieveCompare(
          dataset.id,
          question,
          RETRIEVERS.map((r) => r.id),
          ingestOpts,
        ),
      );
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const askDisabled = busy || !question || !selectedIngestion;

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">Chat</h1>
      <p className="text-sm text-slate-500">
        Dataset: <span className="font-mono">{dataset.name}</span>
      </p>

      <Card>
        <CardHeader>
          <CardTitle>Ask a question</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {doneIngestions.length === 0 ? (
            <div
              role="status"
              className="rounded border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800"
            >
              No ingestions yet for this dataset.{" "}
              {onGotoIngest && (
                <button
                  type="button"
                  onClick={onGotoIngest}
                  className="font-semibold text-blue-600 underline"
                >
                  Ingest something first →
                </button>
              )}
            </div>
          ) : (
            <div>
              <label
                htmlFor="ingestion"
                className="block text-xs font-semibold uppercase text-slate-500"
              >
                Ingestion
              </label>
              <select
                id="ingestion"
                aria-label="ingestion"
                className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                value={ingestionId ?? ""}
                onChange={(e) => setIngestionId(Number(e.target.value))}
              >
                {doneIngestions.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.chunker} · {r.embedder} · {r.vector_store}
                  </option>
                ))}
              </select>
            </div>
          )}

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
                disabled={doneIngestions.length === 0}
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
                disabled={doneIngestions.length === 0}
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
            onKeyDown={(e) => e.key === "Enter" && !askDisabled && handleAsk()}
            aria-label="question"
            disabled={doneIngestions.length === 0}
          />
          <div className="flex gap-2">
            <Button onClick={handleAsk} disabled={askDisabled}>
              Ask
            </Button>
            <Button
              onClick={handleCompare}
              disabled={askDisabled}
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
