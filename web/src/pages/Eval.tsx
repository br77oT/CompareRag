import {
  useEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
} from "react";
import {
  api,
  RETRIEVERS,
  type Dataset,
  type EvalResult,
  type IngestionRun,
  type RetrieverName,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";

type Props = {
  dataset: Dataset;
  onGotoIngest: () => void;
};

export function Eval({ dataset, onGotoIngest }: Props) {
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [history, setHistory] = useState<EvalResult[]>([]);

  useEffect(() => {
    void (async () => {
      try {
        setIngestions(await api.listIngestions(dataset.id));
      } catch {
        setIngestions([]);
      }
      try {
        setHistory(await api.listResults(dataset.id));
      } catch {
        setHistory([]);
      }
    })();
  }, [dataset.id]);

  const hasDoneIngestion = ingestions.some((r) => r.status === "done");

  return (
    <div className="space-y-6 p-6">
      <PageHeader
        title="Eval"
        description="Score one retriever/generator combo against this dataset's QA goldens. The Leaderboard ranks runs across approaches; this page is for kicking off a single run with live progress."
        plainEnglish={
          <>
            Running an{" "}
            <Term define="A single scoring pass: ask each golden question via this retriever + generator, judge the answers against the golden chunks, and record the metrics row that shows up on the Leaderboard.">
              eval
            </Term>{" "}
            means asking every golden question through the chosen
            retriever and generator, then having a judge model grade the
            answers. The result is one row of scores you can compare on the
            Leaderboard.
          </>
        }
      />

      {hasDoneIngestion ? (
        <RunEvalForm
          dataset={dataset}
          ingestions={ingestions}
          history={history}
          setHistory={setHistory}
        />
      ) : (
        <Card>
          <CardContent className="space-y-3">
            <p className="text-sm text-amber-700">
              No done ingestions for this dataset yet — ingest the corpus
              first.
            </p>
            <Button onClick={onGotoIngest}>Go to Ingest →</Button>
          </CardContent>
        </Card>
      )}
    </div>
  );
}

function RunEvalForm({
  dataset,
  ingestions,
  history,
  setHistory,
}: {
  dataset: Dataset;
  ingestions: IngestionRun[];
  history: EvalResult[];
  setHistory: Dispatch<SetStateAction<EvalResult[]>>;
}) {
  const [ingestionId, setIngestionId] = useState<number | null>(null);
  const [retriever, setRetriever] = useState<RetrieverName>("dense");
  const [judge, setJudge] = useState<string>("");
  const [result, setResult] = useState<EvalResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // SSE-driven progress: { current, total, judging } | null. ``current`` is
  // 0 before the first eval_item event. ``judging`` flips true once the
  // per-question loop finishes and the judge stage begins.
  const [evalProgress, setEvalProgress] = useState<{
    current: number;
    total: number;
    judging: boolean;
  } | null>(null);
  const evalEsRef = useRef<EventSource | null>(null);

  useEffect(() => {
    return () => {
      evalEsRef.current?.close();
      evalEsRef.current = null;
    };
  }, []);

  const doneIngestions = useMemo(
    () => ingestions.filter((r) => r.status === "done"),
    [ingestions],
  );
  const selectedIngestion = useMemo(
    () => doneIngestions.find((r) => r.id === ingestionId) ?? null,
    [doneIngestions, ingestionId],
  );

  useEffect(() => {
    if (ingestionId !== null) return;
    if (doneIngestions.length === 0) return;
    setIngestionId(doneIngestions[doneIngestions.length - 1].id);
  }, [doneIngestions, ingestionId]);

  async function handleRun() {
    if (!selectedIngestion) return;
    setBusy(true);
    setError(null);
    setEvalProgress(null);

    const body = {
      retriever,
      chunker: selectedIngestion.chunker,
      embedder: selectedIngestion.embedder,
      vector_store: selectedIngestion.vector_store,
      parser: selectedIngestion.parser,
      judge: judge || undefined,
    };

    let started: { job_id: string; total: number };
    try {
      started = await api.runEvalStream(dataset.id, body);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
      return;
    }

    setEvalProgress({ current: 0, total: started.total, judging: false });

    const es = new EventSource(
      api.evalEventsUrl(dataset.id, started.job_id),
    );
    evalEsRef.current = es;

    es.onmessage = (msg) => {
      let evt:
        | { type: "eval_item"; index: number; total: number }
        | { type: "eval_judging"; samples: number }
        | { type: "eval_done"; result: EvalResult }
        | { type: "eval_error"; message: string }
        | { type: string };
      try {
        evt = JSON.parse(msg.data);
      } catch {
        return;
      }
      if (evt.type === "eval_item") {
        const item = evt as { index: number; total: number };
        setEvalProgress({
          current: item.index,
          total: item.total,
          judging: false,
        });
      } else if (evt.type === "eval_judging") {
        setEvalProgress((prev) =>
          prev ? { ...prev, judging: true } : prev,
        );
      } else if (evt.type === "eval_done") {
        const done = evt as { result: EvalResult };
        setResult(done.result);
        setHistory((prev) => [...prev, done.result]);
        setBusy(false);
        setEvalProgress(null);
        es.close();
        evalEsRef.current = null;
      } else if (evt.type === "eval_error") {
        const err = evt as { message: string };
        setError(err.message);
        setBusy(false);
        setEvalProgress(null);
        es.close();
        evalEsRef.current = null;
      }
    };

    es.onerror = () => {
      // EventSource auto-reconnects on transport errors; only treat a
      // hard close as failure if we never saw a terminal event.
      if (es.readyState === EventSource.CLOSED && evalEsRef.current) {
        setError("lost connection to eval stream");
        setBusy(false);
        setEvalProgress(null);
        evalEsRef.current = null;
      }
    };
  }

  const runDisabled = busy || !selectedIngestion;

  return (
    <>
      <Card>
        <CardHeader>
          <CardTitle>Run QA eval</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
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
                htmlFor="judge"
                className="block text-xs font-semibold uppercase text-slate-500"
              >
                Judge model
              </label>
              <input
                id="judge"
                aria-label="judge model"
                className="mt-1 w-full rounded border border-slate-200 p-2 text-sm font-mono"
                placeholder="ollama:qwen2.5:14b-instruct (default)"
                value={judge}
                onChange={(e) => setJudge(e.target.value)}
              />
            </div>
          </div>
          <Button onClick={handleRun} disabled={runDisabled}>
            {busy
              ? evalProgress
                ? evalProgress.judging
                  ? "Judging…"
                  : `Querying ${evalProgress.current}/${evalProgress.total}…`
                : "Starting…"
              : "Run eval"}
          </Button>
          {evalProgress && (
            <div
              role="progressbar"
              aria-valuenow={
                evalProgress.judging
                  ? evalProgress.total
                  : evalProgress.current
              }
              aria-valuemin={0}
              aria-valuemax={evalProgress.total}
              aria-label={
                evalProgress.judging
                  ? "judging samples"
                  : "running queries"
              }
              className="h-1.5 w-full overflow-hidden rounded bg-slate-100"
            >
              <div
                className={
                  "h-full bg-slate-700 transition-all " +
                  (evalProgress.judging ? "animate-pulse" : "")
                }
                style={{
                  width:
                    evalProgress.total > 0
                      ? `${
                          ((evalProgress.judging
                            ? evalProgress.total
                            : evalProgress.current) /
                            evalProgress.total) *
                          100
                        }%`
                      : "0%",
                }}
              />
            </div>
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

      {result && <ResultPanel result={result} />}

      {history.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>History</CardTitle>
          </CardHeader>
          <CardContent>
            <p className="mb-2 text-xs text-slate-500">
              {history.length} run{history.length === 1 ? "" : "s"} so far. The
              Leaderboard is the proper home for ranking across approaches.
            </p>
            <ul className="space-y-1 text-xs">
              {history.map((h) => (
                <li key={h.id} className="flex justify-between gap-4">
                  <span className="font-mono">
                    {h.retriever} · {h.generator}
                  </span>
                  <span className="text-slate-500">
                    R@k {h.recall_at_k.toFixed(3)} · F{" "}
                    {h.faithfulness.toFixed(3)}
                  </span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}
    </>
  );
}

function ResultPanel({ result }: { result: EvalResult }) {
  const rows: { label: string; value: number }[] = [
    { label: "recall@k", value: result.recall_at_k },
    { label: "MRR", value: result.mrr },
    { label: "nDCG@k", value: result.ndcg_at_k },
    { label: "faithfulness", value: result.faithfulness },
    { label: "answer relevancy", value: result.answer_relevancy },
    { label: "citation accuracy", value: result.citation_accuracy },
  ];
  return (
    <Card>
      <CardHeader>
        <CardTitle>Latest result</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-xs text-slate-500">
          {result.sample_count} sample{result.sample_count === 1 ? "" : "s"} ·
          judge <span className="font-mono">{result.judge_model}</span>
        </p>
        {result.judge_bias_flag && (
          <p
            role="status"
            className="rounded border border-amber-200 bg-amber-50 p-2 text-xs text-amber-800"
          >
            ⚠ Judge and generator share a provider family — scores may be
            inflated by self-preference. Re-run with a cross-family judge to
            confirm.
          </p>
        )}
        <table className="w-full text-sm">
          <tbody>
            {rows.map((r) => (
              <tr key={r.label}>
                <td className="py-1 text-slate-600">{r.label}</td>
                <td className="py-1 text-right font-mono">
                  {r.value.toFixed(3)}
                </td>
              </tr>
            ))}
            <tr>
              <td className="py-1 text-slate-600">cost (USD)</td>
              <td className="py-1 text-right font-mono">
                {result.total_cost_usd.toFixed(4)}
              </td>
            </tr>
            {result.total_runtime_ms != null && (
              <tr>
                <td className="py-1 text-slate-600">total runtime</td>
                <td className="py-1 text-right font-mono">
                  {formatRuntime(result.total_runtime_ms)}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

// Human-readable ms → "1.2s" / "1m 23s" / "12ms". Keeps the display
// compact in a metrics table where every other row is a 3-decimal
// score; full ``12345 ms`` would dominate the column.
function formatRuntime(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = Math.round(seconds - minutes * 60);
  return `${minutes}m ${remainingSeconds}s`;
}
