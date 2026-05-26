import { useEffect, useMemo, useState } from "react";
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

type Props = {
  dataset: Dataset;
};

// Slice 09: this page hosts the QA eval Run form + the most-recent
// result. Slice 17 expands it with the goldens editor; slice 10
// promotes the per-result table to the Leaderboard. For now: one
// approach in, one row out.
export function Goldens({ dataset }: Props) {
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [ingestionId, setIngestionId] = useState<number | null>(null);
  const [retriever, setRetriever] = useState<RetrieverName>("dense");
  const [judge, setJudge] = useState<string>("");
  const [result, setResult] = useState<EvalResult | null>(null);
  const [history, setHistory] = useState<EvalResult[]>([]);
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
        const rs = await api.listIngestions(dataset.id);
        setIngestions(rs);
        const done = rs.filter((r) => r.status === "done");
        if (done.length > 0) setIngestionId(done[done.length - 1].id);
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

  async function handleRun() {
    if (!selectedIngestion) return;
    setBusy(true);
    setError(null);
    try {
      const r = await api.runEval(dataset.id, {
        retriever,
        chunker: selectedIngestion.chunker,
        embedder: selectedIngestion.embedder,
        vector_store: selectedIngestion.vector_store,
        parser: selectedIngestion.parser,
        judge: judge || undefined,
      });
      setResult(r);
      setHistory((prev) => [...prev, r]);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const runDisabled = busy || !selectedIngestion;

  return (
    <div className="mx-auto max-w-3xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">Goldens</h1>
      <p className="text-sm text-slate-500">
        Dataset: <span className="font-mono">{dataset.name}</span>
      </p>

      <Card>
        <CardHeader>
          <CardTitle>Run QA eval</CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {doneIngestions.length === 0 ? (
            <p className="text-sm text-amber-700">
              No done ingestions for this dataset yet — ingest something on the
              Ingest page first.
            </p>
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
            {busy ? "Running…" : "Run eval"}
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

      {result && <ResultPanel result={result} />}

      {history.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>History</CardTitle>
          </CardHeader>
          <CardContent>
            <p className="mb-2 text-xs text-slate-500">
              {history.length} run{history.length === 1 ? "" : "s"} so far. The
              leaderboard (#10) is the proper home for ranking across
              approaches.
            </p>
            <ul className="space-y-1 text-xs">
              {history.map((h) => (
                <li key={h.id} className="flex justify-between gap-4">
                  <span className="font-mono">
                    {h.retriever} · {h.generator}
                  </span>
                  <span className="text-slate-500">
                    R@k {h.recall_at_k.toFixed(3)} · F {h.faithfulness.toFixed(3)}
                  </span>
                </li>
              ))}
            </ul>
          </CardContent>
        </Card>
      )}
    </div>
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
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}
