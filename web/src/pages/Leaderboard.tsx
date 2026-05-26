import { useEffect, useMemo, useState } from "react";
import { api, type Dataset, type EvalResult, type IngestionRun } from "@/lib/api";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

type Props = {
  dataset: Dataset;
  onViewTrace: (traceId: number) => void;
};

type SortDir = "asc" | "desc";
type SortKey = string;

type Row = EvalResult & {
  ingest_total_ms: number | null;
};

// Slice 10: the per-dataset leaderboard. One row per persisted
// :class:`EvalResultRow`; clicking a row drills into a representative
// Trace from that approach (slice 17 will replace this with a proper
// "open trace dropdown" once it exists). The slice-09 path only
// records per-stage QA latency, not generate-time — that gets filled
// in by slice 13's sweep executor; the column simply omits stages
// that didn't report any timings.
export function Leaderboard({ dataset, onViewTrace }: Props) {
  const [results, setResults] = useState<EvalResult[] | null>(null);
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<SortKey>("recall_at_k");
  const [sortDir, setSortDir] = useState<SortDir>("desc");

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
      return { ...r, ingest_total_ms: total };
    });
  }, [results, ingestions]);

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

  if (error) {
    return (
      <div className="mx-auto max-w-6xl p-6">
        <p className="text-sm text-red-600">{error}</p>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">Leaderboard</h1>
      <p className="text-sm text-slate-500">
        Dataset: <span className="font-mono">{dataset.name}</span>
      </p>

      {results && results.length === 0 ? (
        <Card>
          <CardHeader>
            <CardTitle>Empty</CardTitle>
          </CardHeader>
          <CardContent>
            <p className="text-sm text-slate-600">
              No results yet — run an eval on the Goldens page to populate
              this leaderboard.
            </p>
          </CardContent>
        </Card>
      ) : (
        <Card>
          <CardContent className="p-0">
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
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
                  </tr>
                </thead>
                <tbody>
                  {sortedRows.map((r) => (
                    <LeaderRow
                      key={r.id}
                      row={r}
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

function LeaderRow({
  row,
  stageNames,
  onClick,
}: {
  row: Row;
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
    </tr>
  );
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
  if (key === "cost_per_query") {
    return r.sample_count > 0 ? r.total_cost_usd / r.sample_count : 0;
  }
  const v = (r as unknown as Record<string, unknown>)[key];
  if (typeof v === "number" || typeof v === "string") return v;
  return null;
}
