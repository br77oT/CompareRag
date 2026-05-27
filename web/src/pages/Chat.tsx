import { useEffect, useMemo, useState } from "react";
import {
  api,
  RETRIEVERS,
  type ClaimVerdict,
  type ConnectionReport,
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
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";

type ChatProps = {
  dataset: Dataset;
  onViewTrace?: (traceId: number) => void;
  onGotoIngest?: () => void;
};

type Mode = "ask" | "connect" | "claim";

const MODES: { id: Mode; label: string }[] = [
  { id: "ask", label: "Ask" },
  { id: "connect", label: "Connect" },
  { id: "claim", label: "Claim" },
];

export function Chat({ dataset, onViewTrace, onGotoIngest }: ChatProps) {
  const [mode, setMode] = useState<Mode>("ask");
  const [question, setQuestion] = useState("");
  const [ideaA, setIdeaA] = useState("");
  const [ideaB, setIdeaB] = useState("");
  const [claimText, setClaimText] = useState("");
  const [retriever, setRetriever] = useState<RetrieverName>("dense");
  const [generators, setGenerators] = useState<GeneratorEntry[]>([]);
  const [generator, setGenerator] = useState<string>("");
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [ingestionId, setIngestionId] = useState<number | null>(null);
  const [answer, setAnswer] = useState<QueryResponse | null>(null);
  const [compare, setCompare] = useState<RetrieveCompareResponse | null>(null);
  const [connection, setConnection] = useState<ConnectionReport | null>(null);
  const [verdict, setVerdict] = useState<ClaimVerdict | null>(null);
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

  function clearOutputs() {
    setAnswer(null);
    setCompare(null);
    setConnection(null);
    setVerdict(null);
  }

  async function handleAsk() {
    if (!question || !selectedIngestion) return;
    setBusy(true);
    setError(null);
    clearOutputs();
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
    clearOutputs();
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

  async function handleConnect() {
    if (!ideaA || !ideaB || !selectedIngestion) return;
    setBusy(true);
    setError(null);
    clearOutputs();
    try {
      setConnection(
        await api.connect(dataset.id, ideaA, ideaB, {
          retriever,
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

  async function handleClaim() {
    if (!claimText || !selectedIngestion) return;
    setBusy(true);
    setError(null);
    clearOutputs();
    try {
      setVerdict(
        await api.claim(dataset.id, claimText, {
          retriever,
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

  const askDisabled = busy || !question || !selectedIngestion;
  const connectDisabled = busy || !ideaA || !ideaB || !selectedIngestion;
  const claimDisabled = busy || !claimText || !selectedIngestion;

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <PageHeader
        title="Chat"
        description="Ask ad-hoc questions against a chosen ingestion, or use Compare to spot-check all four retrievers side-by-side on the same question. Every query writes a Trace you can drill into."
        plainEnglish={
          <>
            Type a question and the app: (1) searches the document for the
            most relevant passages — this is{" "}
            <Term define="The search step that picks which passages from the document are most likely to answer the question. Four methods are available: Dense (meaning-based), BM25 (keyword-based), Hybrid (both), and Hybrid+Rerank (both, then a quality re-ordering pass).">
              retrieval
            </Term>
            , (2) sends those passages plus your question to an AI{" "}
            <Term define="The AI that writes the final answer. It reads the question plus the retrieved passages and produces a paragraph of text. Examples: Ollama (local) qwen2.5, OpenAI gpt-4o, Anthropic Claude.">
              language model
            </Term>
            , and (3) shows the model's answer. Compare retrievers runs the
            search step four different ways at once so you can see which
            method finds the best passages for that question.
          </>
        }
      />

      <ModeTabs mode={mode} onChange={(m) => { setMode(m); clearOutputs(); }} />

      <Card>
        <CardHeader>
          <CardTitle>
            {mode === "ask"
              ? "Ask a question"
              : mode === "connect"
                ? "Connect two ideas"
                : "Adjudicate a claim"}
          </CardTitle>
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

          {mode === "ask" && (
            <>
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
            </>
          )}

          {mode === "connect" && (
            <>
              <Input
                placeholder="Idea A"
                value={ideaA}
                onChange={(e) => setIdeaA(e.target.value)}
                aria-label="idea a"
                disabled={doneIngestions.length === 0}
              />
              <Input
                placeholder="Idea B"
                value={ideaB}
                onChange={(e) => setIdeaB(e.target.value)}
                aria-label="idea b"
                disabled={doneIngestions.length === 0}
              />
              <Button onClick={handleConnect} disabled={connectDisabled}>
                Find connections
              </Button>
            </>
          )}

          {mode === "claim" && (
            <>
              <Input
                placeholder="State a claim, e.g. 'Transformers always outperform LSTMs.'"
                value={claimText}
                onChange={(e) => setClaimText(e.target.value)}
                aria-label="claim"
                disabled={doneIngestions.length === 0}
              />
              <Button onClick={handleClaim} disabled={claimDisabled}>
                Adjudicate
              </Button>
            </>
          )}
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

      {connection && <ConnectionPanel report={connection} />}
      {verdict && <ClaimPanel verdict={verdict} />}
    </div>
  );
}

function ModeTabs({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  return (
    <div role="tablist" aria-label="mode" className="inline-flex rounded-md border border-slate-200 bg-white p-1">
      {MODES.map((m) => (
        <button
          key={m.id}
          type="button"
          role="tab"
          aria-selected={mode === m.id}
          aria-label={`mode: ${m.label}`}
          onClick={() => onChange(m.id)}
          className={`px-3 py-1 text-sm font-medium rounded ${
            mode === m.id
              ? "bg-blue-100 text-blue-900"
              : "text-slate-600 hover:bg-slate-100"
          }`}
        >
          {m.label}
        </button>
      ))}
    </div>
  );
}

function ConnectionPanel({ report }: { report: ConnectionReport }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Connections</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-xs text-slate-500">
          <span className="font-mono">{report.idea_a}</span> ⟷{" "}
          <span className="font-mono">{report.idea_b}</span>
        </p>
        {report.no_connection_found || report.links.length === 0 ? (
          <p className="text-sm text-slate-600">No connection found.</p>
        ) : (
          <ul className="space-y-3">
            {report.links.map((link, i) => (
              <li key={i} className="rounded border border-slate-100 p-3 text-sm">
                <div className="flex items-center justify-between">
                  <p>{link.claim}</p>
                  <span className="ml-3 shrink-0 font-mono text-xs text-slate-500">
                    conf {link.confidence.toFixed(2)}
                  </span>
                </div>
                {link.evidence.length > 0 && (
                  <ul className="mt-2 space-y-1 text-xs text-slate-600">
                    {link.evidence.map((e, j) => (
                      <li key={j}>
                        <span className="font-mono text-slate-500">[{e.chunk_id}]</span>{" "}
                        {e.quote}
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function ClaimPanel({ verdict }: { verdict: ClaimVerdict }) {
  const stanceClass: Record<string, string> = {
    supported: "bg-green-100 text-green-800",
    refuted: "bg-red-100 text-red-800",
    mixed: "bg-amber-100 text-amber-800",
    no_evidence: "bg-slate-100 text-slate-700",
  };
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-3">
          <span>Verdict</span>
          <span
            aria-label={`stance: ${verdict.stance}`}
            className={`rounded-full px-2 py-0.5 text-xs font-semibold ${stanceClass[verdict.stance] ?? ""}`}
          >
            {verdict.stance}
          </span>
          <span className="font-mono text-xs text-slate-500">
            conf {verdict.confidence.toFixed(2)}
          </span>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        {verdict.rationale && (
          <p className="text-sm text-slate-700">{verdict.rationale}</p>
        )}
        {verdict.evidence.length > 0 && (
          <table className="w-full text-xs" aria-label="claim evidence">
            <thead className="text-slate-500">
              <tr>
                <th className="text-left font-semibold">chunk</th>
                <th className="text-left font-semibold">label</th>
                <th className="text-left font-semibold">quote</th>
              </tr>
            </thead>
            <tbody>
              {verdict.evidence.map((e, i) => (
                <tr key={i} className="border-t border-slate-100">
                  <td className="py-1 font-mono">{e.chunk_id}</td>
                  <td className="py-1">{e.label}</td>
                  <td className="py-1">{e.quote}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </CardContent>
    </Card>
  );
}
