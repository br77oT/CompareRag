import { useEffect, useMemo, useState } from "react";
import { api, type Dataset, type EvalResult, type IngestionRun } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";
import {
  DEFAULT_WEIGHTS,
  METRIC_KEYS,
  buildScoreContext,
  computeScore,
  type MetricKey,
  type Weights,
} from "@/lib/scoring";

type Props = {
  dataset: Dataset;
  onViewTrace: (traceId: number) => void;
  onGotoEval: () => void;
};

type SortDir = "asc" | "desc";
type SortKey = string;

type Row = EvalResult & {
  ingest_total_ms: number | null;
  score: number;
};

const WEIGHT_LABELS: Record<MetricKey, string> = {
  recall_at_k: "recall@5",
  mrr: "MRR",
  ndcg_at_k: "nDCG@5",
  faithfulness: "faithfulness",
  answer_relevancy: "answer relevancy",
  citation_accuracy: "citation accuracy",
  connection_score: "connection score",
  claim_score: "claim score",
  latency_penalty: "latency penalty",
  cost_penalty: "cost penalty",
};

function weightsStorageKey(datasetId: number): string {
  return `benchrag.leaderboard.weights.${datasetId}`;
}

function loadWeights(datasetId: number): Weights {
  try {
    const raw = localStorage.getItem(weightsStorageKey(datasetId));
    if (!raw) return { ...DEFAULT_WEIGHTS };
    const parsed = JSON.parse(raw) as Partial<Weights>;
    return { ...DEFAULT_WEIGHTS, ...parsed };
  } catch {
    return { ...DEFAULT_WEIGHTS };
  }
}

// Slice 10: the per-dataset leaderboard. One row per persisted
// :class:`EvalResultRow`; clicking a row drills into a representative
// Trace from that approach (slice 17 will replace this with a proper
// "open trace dropdown" once it exists). The slice-09 path only
// records per-stage QA latency, not generate-time — that gets filled
// in by slice 13's sweep executor; the column simply omits stages
// that didn't report any timings.
//
// Slice 11: composite SCORE column + tunable weights panel. SCORE is
// the leftmost data column and is the default sort; weights live in
// localStorage scoped to the dataset id, so an operator can tune one
// dataset's headline without affecting the others.
export function Leaderboard({ dataset, onViewTrace, onGotoEval }: Props) {
  const [results, setResults] = useState<EvalResult[] | null>(null);
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<SortKey>("score");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [weights, setWeights] = useState<Weights>(() => loadWeights(dataset.id));

  useEffect(() => {
    setWeights(loadWeights(dataset.id));
  }, [dataset.id]);

  useEffect(() => {
    localStorage.setItem(
      weightsStorageKey(dataset.id),
      JSON.stringify(weights),
    );
  }, [dataset.id, weights]);

  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const [rs, runs] = await Promise.all([
          api.listResults(dataset.id),
          api.listIngestions(dataset.id),
        ]);
        if (live) {
          setResults(rs);
          setIngestions(runs);
        }
      } catch (e: unknown) {
        if (live) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      live = false;
    };
  }, [dataset.id]);

  // Union of stage names that appear in any p50/p95 dict across the
  // rendered rows. Some approaches won't have all stages (a dense
  // retriever produces no ``rerank`` timing); columns are only shown
  // if at least one row populates them.
  const stageNames = useMemo(() => {
    const names = new Set<string>();
    for (const r of results ?? []) {
      Object.keys(r.stage_p50_ms ?? {}).forEach((n) => names.add(n));
      Object.keys(r.stage_p95_ms ?? {}).forEach((n) => names.add(n));
    }
    return Array.from(names).sort();
  }, [results]);

  const rows: Row[] = useMemo(() => {
    if (!results) return [];
    const ctx = buildScoreContext(
      results.map((r) => ({
        recall_at_k: r.recall_at_k,
        mrr: r.mrr,
        ndcg_at_k: r.ndcg_at_k,
        faithfulness: r.faithfulness,
        answer_relevancy: r.answer_relevancy,
        citation_accuracy: r.citation_accuracy,
        connection_score: r.connection_score ?? null,
        claim_score: r.claim_score ?? null,
        stage_p50_ms: r.stage_p50_ms ?? {},
        total_cost_usd: r.total_cost_usd,
        sample_count: r.sample_count,
      })),
    );
    return results.map((r) => {
      const match = ingestions.find(
        (run) =>
          run.parser === r.parser &&
          run.chunker === r.chunker &&
          run.embedder === r.embedder &&
          run.vector_store === r.vector_store,
      );
      const total = match
        ? Object.values(match.timings).reduce((a, b) => a + b, 0)
        : null;
      const score = computeScore(
        {
          recall_at_k: r.recall_at_k,
          mrr: r.mrr,
          ndcg_at_k: r.ndcg_at_k,
          faithfulness: r.faithfulness,
          answer_relevancy: r.answer_relevancy,
          citation_accuracy: r.citation_accuracy,
          connection_score: null,
          claim_score: null,
          stage_p50_ms: r.stage_p50_ms ?? {},
          total_cost_usd: r.total_cost_usd,
          sample_count: r.sample_count,
        },
        weights,
        ctx,
      );
      return { ...r, ingest_total_ms: total, score };
    });
  }, [results, ingestions, weights]);

  const sortedRows = useMemo(() => {
    const copy = [...rows];
    copy.sort((a, b) => compareRows(a, b, sortBy));
    if (sortDir === "desc") copy.reverse();
    return copy;
  }, [rows, sortBy, sortDir]);

  function toggleSort(key: SortKey) {
    if (sortBy === key) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(key);
      setSortDir("asc");
    }
  }

  function updateWeight(key: MetricKey, value: number) {
    setWeights((w) => ({ ...w, [key]: value }));
  }

  function resetWeights() {
    setWeights({ ...DEFAULT_WEIGHTS });
  }

  if (error) {
    return (
      <div className="p-6">
        <p className="text-sm text-red-600">{error}</p>
      </div>
    );
  }

  return (
    <div className="space-y-6 p-6">
      <PageHeader
        title="Leaderboard"
        description="Every eval result for this dataset, one row per approach. Sort any column, or tune the weight sliders to re-rank by your own quality / latency / cost trade-off. Click a row to see a sample trace."
        actions={
          <Button onClick={onGotoEval} aria-label="run a new eval">
            Run a new eval →
          </Button>
        }
        plainEnglish={
          <>
            Each row is a different way of building the search-and-answer
            pipeline (which chunker, which embedder, which search method,
            which language model). The columns score how good each one is —
            e.g.{" "}
            <Term define="Of the passages the answer key says are correct, what fraction did the retriever return in its top-k results? 1.0 = found all of them; 0.0 = found none.">
              recall
            </Term>{" "}
            is "did it find the right passages?",{" "}
            <Term define="For each sentence in the generated answer, an AI judge decides 'is this sentence actually supported by the retrieved passages?' The score is the fraction of supported sentences. Catches the model making things up.">
              faithfulness
            </Term>{" "}
            is "is the answer actually supported by those passages?". SCORE
            on the left is a single number combining everything; slide the
            weights to choose what matters most to you — accuracy, speed,
            or cost.
          </>
        }
      />

      <WeightsPanel
        weights={weights}
        onChange={updateWeight}
        onReset={resetWeights}
      />

      {results && results.length === 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Empty</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <p className="text-sm text-slate-600">
              No results yet — run an eval to populate this leaderboard.
            </p>
            <Button onClick={onGotoEval}>Go to Eval →</Button>
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardContent className="p-0">
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th
                      scope="col"
                      className="whitespace-nowrap px-2 py-2 text-right font-semibold text-slate-500"
                    >
                      #
                    </th>
                    <Th
                      label="SCORE"
                      sortKey="score"
                      active={sortBy === "score"}
                      dir={sortDir}
                      onSort={() => toggleSort("score")}
                    />
                    {APPROACH_COLUMNS.map((c) => (
                      <Th
                        key={c.key}
                        label={c.label}
                        sortKey={c.key}
                        active={sortBy === c.key}
                        dir={sortDir}
                        onSort={() => toggleSort(c.key)}
                      />
                    ))}
                    {METRIC_COLUMNS.map((c) => (
                      <Th
                        key={c.key}
                        label={c.label}
                        sortKey={c.key}
                        active={sortBy === c.key}
                        dir={sortDir}
                        onSort={() => toggleSort(c.key)}
                      />
                    ))}
                    <Th
                      label="p50 ingest"
                      sortKey="ingest_total_ms"
                      active={sortBy === "ingest_total_ms"}
                      dir={sortDir}
                      onSort={() => toggleSort("ingest_total_ms")}
                    />
                    {stageNames.map((s) => (
                      <Th
                        key={`p50:${s}`}
                        label={`p50 ${s}`}
                        sortKey={`p50:${s}`}
                        active={sortBy === `p50:${s}`}
                        dir={sortDir}
                        onSort={() => toggleSort(`p50:${s}`)}
                      />
                    ))}
                    {stageNames.map((s) => (
                      <Th
                        key={`p95:${s}`}
                        label={`p95 ${s}`}
                        sortKey={`p95:${s}`}
                        active={sortBy === `p95:${s}`}
                        dir={sortDir}
                        onSort={() => toggleSort(`p95:${s}`)}
                      />
                    ))}
                    <Th
                      label="$/query"
                      sortKey="cost_per_query"
                      active={sortBy === "cost_per_query"}
                      dir={sortDir}
                      onSort={() => toggleSort("cost_per_query")}
                    />
                    <Th
                      label="eval runtime"
                      sortKey="total_runtime_ms"
                      active={sortBy === "total_runtime_ms"}
                      dir={sortDir}
                      onSort={() => toggleSort("total_runtime_ms")}
                    />
                  </tr>
                </thead>
                <tbody>
                  {sortedRows.map((r, i) => (
                    <LeaderRow
                      key={r.id}
                      row={r}
                      rank={i + 1}
                      stageNames={stageNames}
                      onClick={() =>
                        r.sample_trace_id !== null && onViewTrace(r.sample_trace_id)
                      }
                    />
                  ))}
                </tbody>
              </table>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}

const APPROACH_COLUMNS: { key: SortKey; label: string }[] = [
  { key: "parser", label: "parser" },
  { key: "chunker", label: "chunker" },
  { key: "embedder", label: "embedder" },
  { key: "retriever", label: "retriever" },
  { key: "generator", label: "generator" },
  { key: "vector_store", label: "vector store" },
];

const METRIC_COLUMNS: { key: SortKey; label: string }[] = [
  { key: "recall_at_k", label: "recall@5" },
  { key: "mrr", label: "MRR" },
  { key: "ndcg_at_k", label: "nDCG" },
  { key: "faithfulness", label: "faithfulness" },
  { key: "answer_relevancy", label: "answer relevancy" },
  { key: "citation_accuracy", label: "citation accuracy" },
  // Slice 14: non-QA dimensions. Rendered as "n/a" when null.
  { key: "connection_score", label: "connection" },
  { key: "claim_score", label: "claim" },
];

function Th({
  label,
  sortKey,
  active,
  dir,
  onSort,
}: {
  label: string;
  sortKey: SortKey;
  active: boolean;
  dir: SortDir;
  onSort: () => void;
}) {
  return (
    <th scope="col" className="whitespace-nowrap px-2 py-2 text-left font-semibold">
      <button
        type="button"
        onClick={onSort}
        aria-label={`sort by ${label}`}
        data-sort-key={sortKey}
        className="inline-flex items-center gap-1 hover:text-slate-900"
      >
        <span>{label}</span>
        {active && (
          <span aria-hidden className="text-slate-400">
            {dir === "asc" ? "↑" : "↓"}
          </span>
        )}
      </button>
    </th>
  );
}

function WeightsPanel({
  weights,
  onChange,
  onReset,
}: {
  weights: Weights;
  onChange: (key: MetricKey, value: number) => void;
  onReset: () => void;
}) {
  // ``<details>`` keeps the sliders in the DOM (a11y + tests find them
  // by label) but hides them visually until the operator clicks the
  // header. Default-collapsed because most users open the leaderboard
  // to scan rows, not to retune scoring.
  return (
    <Card>
      <CardContent className="p-0">
        <details className="group">
          <summary
            aria-label="weights"
            className="flex cursor-pointer list-none items-center justify-between p-4 hover:bg-slate-50"
          >
            <span className="flex items-center gap-2 text-base font-semibold">
              <span
                aria-hidden
                className="text-slate-400 transition-transform group-open:rotate-90"
              >
                ▸
              </span>
              Weights
            </span>
            <span className="text-xs text-slate-500">
              Tune to re-rank
            </span>
          </summary>
          <div className="space-y-3 border-t border-slate-100 p-4">
            <div className="flex justify-end">
              <Button onClick={onReset} className="px-3 py-1 text-xs">
                Reset weights
              </Button>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {METRIC_KEYS.map((k) => (
                <WeightSlider
                  key={k}
                  metricKey={k}
                  label={WEIGHT_LABELS[k]}
                  value={weights[k]}
                  onChange={(v) => onChange(k, v)}
                />
              ))}
            </div>
          </div>
        </details>
      </CardContent>
    </Card>
  );
}

function WeightSlider({
  metricKey,
  label,
  value,
  onChange,
}: {
  metricKey: MetricKey;
  label: string;
  value: number;
  onChange: (v: number) => void;
}) {
  // Penalty weights run from -1 → 0; quality weights from 0 → 1. Both
  // share the same 0.01 step so an operator can tune in fine increments.
  const isPenalty = metricKey === "latency_penalty" || metricKey === "cost_penalty";
  const min = isPenalty ? -1 : 0;
  const max = isPenalty ? 0 : 1;
  return (
    <label className="flex flex-col gap-1 text-xs text-slate-700">
      <span className="flex items-center justify-between">
        <span>{label}</span>
        <span className="font-mono text-slate-500">{value.toFixed(2)}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={0.01}
        value={value}
        aria-label={`weight: ${label}`}
        onChange={(e) => onChange(parseFloat(e.currentTarget.value))}
      />
    </label>
  );
}

function LeaderRow({
  row,
  rank,
  stageNames,
  onClick,
}: {
  row: Row;
  rank: number;
  stageNames: string[];
  onClick: () => void;
}) {
  const clickable = row.sample_trace_id !== null;
  const cost = row.sample_count > 0 ? row.total_cost_usd / row.sample_count : 0;
  return (
    <tr
      onClick={clickable ? onClick : undefined}
      className={`border-t border-slate-100 ${
        clickable ? "cursor-pointer hover:bg-slate-50" : ""
      }`}
    >
      <td
        className="px-2 py-1 text-right font-mono text-slate-400"
        data-testid="col-rank"
      >
        {rank}
      </td>
      <td className="px-2 py-1 text-right font-mono font-semibold" data-testid="col-score">
        {row.score.toFixed(3)}
      </td>
      <td className="px-2 py-1 font-mono" data-testid="col-parser">
        {row.parser}
      </td>
      <td className="px-2 py-1 font-mono" data-testid="col-chunker">
        {row.chunker}
      </td>
      <td className="px-2 py-1 font-mono" data-testid="col-embedder">
        {row.embedder}
      </td>
      <td className="px-2 py-1 font-mono" data-testid="col-retriever">
        {row.retriever}
        {row.judge_bias_flag && (
          <span
            aria-label="judge bias"
            title="Judge and generator share a provider family — scores may be inflated by self-preference."
            className="ml-1 text-amber-600"
          >
            ⚠
          </span>
        )}
      </td>
      <td className="px-2 py-1 font-mono" data-testid="col-generator">
        {row.generator}
      </td>
      <td className="px-2 py-1 font-mono" data-testid="col-vector_store">
        {row.vector_store}
      </td>
      <td className="px-2 py-1 text-right font-mono">
        {row.recall_at_k.toFixed(3)}
      </td>
      <td className="px-2 py-1 text-right font-mono">{row.mrr.toFixed(3)}</td>
      <td className="px-2 py-1 text-right font-mono">{row.ndcg_at_k.toFixed(3)}</td>
      <td className="px-2 py-1 text-right font-mono">
        {row.faithfulness.toFixed(3)}
      </td>
      <td className="px-2 py-1 text-right font-mono">
        {row.answer_relevancy.toFixed(3)}
      </td>
      <td className="px-2 py-1 text-right font-mono">
        {row.citation_accuracy.toFixed(3)}
      </td>
      <td className="px-2 py-1 text-right font-mono" data-testid="col-connection_score">
        {row.connection_score == null ? "n/a" : row.connection_score.toFixed(3)}
      </td>
      <td className="px-2 py-1 text-right font-mono" data-testid="col-claim_score">
        {row.claim_score == null ? "n/a" : row.claim_score.toFixed(3)}
      </td>
      <td className="px-2 py-1 text-right font-mono">
        {row.ingest_total_ms === null ? "—" : Math.round(row.ingest_total_ms)}
      </td>
      {stageNames.map((s) => (
        <td key={`p50:${s}`} className="px-2 py-1 text-right font-mono">
          {Math.round(row.stage_p50_ms?.[s] ?? 0)}
        </td>
      ))}
      {stageNames.map((s) => (
        <td key={`p95:${s}`} className="px-2 py-1 text-right font-mono">
          {Math.round(row.stage_p95_ms?.[s] ?? 0)}
        </td>
      ))}
      <td className="px-2 py-1 text-right font-mono">${cost.toFixed(4)}</td>
      <td className="px-2 py-1 text-right font-mono" data-testid="col-total_runtime_ms">
        {row.total_runtime_ms == null
          ? "—"
          : formatRuntime(row.total_runtime_ms)}
      </td>
    </tr>
  );
}

// Compact human-readable formatting for ms durations. Mirrors the
// helper in Goldens.tsx; both surfaces want "1.2 s" / "1m 23s" rather
// than a raw 5-digit ms number in the column.
function formatRuntime(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  const remainingSeconds = Math.round(seconds - minutes * 60);
  return `${minutes}m ${remainingSeconds}s`;
}

function compareRows(a: Row, b: Row, key: SortKey): number {
  const av = rowValue(a, key);
  const bv = rowValue(b, key);
  if (av === null && bv === null) return 0;
  if (av === null) return 1;
  if (bv === null) return -1;
  if (typeof av === "number" && typeof bv === "number") return av - bv;
  return String(av).localeCompare(String(bv));
}

function rowValue(r: Row, key: SortKey): number | string | null {
  if (key.startsWith("p50:")) return r.stage_p50_ms?.[key.slice(4)] ?? 0;
  if (key.startsWith("p95:")) return r.stage_p95_ms?.[key.slice(4)] ?? 0;
  if (key === "ingest_total_ms") return r.ingest_total_ms;
  if (key === "score") return r.score;
  if (key === "cost_per_query") {
    return r.sample_count > 0 ? r.total_cost_usd / r.sample_count : 0;
  }
  if (key === "total_runtime_ms") return r.total_runtime_ms ?? null;
  const v = (r as unknown as Record<string, unknown>)[key];
  if (typeof v === "number" || typeof v === "string") return v;
  return null;
}
