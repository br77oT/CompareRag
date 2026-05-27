import { useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type QueryCell,
  type QueryCellResultSummary,
  type SweepEvent,
  type SweepRow,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";

type Props = {
  sweepId: number;
  onBack?: () => void;
};

// Slice 13: live Sweep Run page.
//
// Subscribes to ``GET /sweeps/:id/events`` via EventSource and folds
// each event into local state. Cells start as ``queued`` rows from
// ``listSweepCells``; ``cell_started`` flips one to ``running``,
// ``stage_completed`` accumulates per-stage durations, ``cell_done``
// stamps the result summary, ``cell_failed`` writes the error, and
// ``sweep_done`` closes the stream + surfaces totals.
//
// EventSource is created once per sweepId (it self-reconnects on
// transient failures); on unmount or sweep_done we explicitly close
// to avoid a stale stream when the operator navigates away.
export function SweepRun({ sweepId, onBack }: Props) {
  const [sweep, setSweep] = useState<SweepRow | null>(null);
  const [cells, setCells] = useState<Record<number, QueryCell>>({});
  const [summary, setSummary] = useState<{
    total_cells: number;
    succeeded: number;
    failed: number;
    cancelled: number;
    total_runtime_ms: number;
    total_cost_usd: number;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const esRef = useRef<EventSource | null>(null);

  useEffect(() => {
    let live = true;
    void (async () => {
      try {
        const [s, cs] = await Promise.all([
          api.getSweep(sweepId),
          api.listSweepCells(sweepId),
        ]);
        if (!live) return;
        setSweep(s);
        const byId: Record<number, QueryCell> = {};
        for (const c of cs) byId[c.id] = c;
        setCells(byId);
      } catch (e: unknown) {
        if (live) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      live = false;
    };
  }, [sweepId]);

  // Open the SSE stream once the page is mounted; refresh the sweep
  // row when ``sweep_done`` arrives so the headline status flips to
  // ``done``/``cancelled``.
  useEffect(() => {
    const es = new EventSource(api.sweepEventsUrl(sweepId));
    esRef.current = es;
    es.onmessage = (msg) => {
      let evt: SweepEvent;
      try {
        evt = JSON.parse(msg.data) as SweepEvent;
      } catch {
        return;
      }
      handleEvent(evt);
      if (evt.type === "sweep_done") {
        es.close();
        // Re-fetch the sweep row so ``status`` reflects the terminal
        // value (the SSE event tells us totals, not the row status).
        void api.getSweep(sweepId).then(setSweep).catch(() => {});
      }
    };
    es.onerror = () => {
      // The browser's EventSource auto-reconnects; we don't show this
      // as a hard error unless the server is wedged. Tests pass a
      // fake EventSource that never fires onerror.
    };
    return () => {
      es.close();
      esRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sweepId]);

  function handleEvent(evt: SweepEvent) {
    switch (evt.type) {
      case "cell_started":
        setCells((prev) => ({
          ...prev,
          [evt.cell_id]: {
            ...(prev[evt.cell_id] ?? cellPlaceholder(evt.cell_id, sweepId)),
            status: "running",
            started_at: evt.started_at,
          },
        }));
        break;
      case "stage_completed":
        // Stage timings aren't currently persisted on QueryCell — we
        // keep a transient accumulator on the row's result_summary
        // bucket so the UI can render per-stage bars. The
        // authoritative version of the timings lives on the
        // EvalResult row (slice 09).
        setCells((prev) => {
          const row = prev[evt.cell_id] ?? cellPlaceholder(evt.cell_id, sweepId);
          const stages = ((row as { _stages?: Record<string, number> })
            ._stages ?? {}) as Record<string, number>;
          return {
            ...prev,
            [evt.cell_id]: {
              ...row,
              // eslint-disable-next-line @typescript-eslint/no-explicit-any
              _stages: { ...stages, [evt.stage_name]: evt.duration_ms } as any,
            } as QueryCell,
          };
        });
        break;
      case "cell_done":
        setCells((prev) => ({
          ...prev,
          [evt.cell_id]: {
            ...(prev[evt.cell_id] ?? cellPlaceholder(evt.cell_id, sweepId)),
            status: "done",
            completed_at: evt.completed_at,
            result_summary: evt.result_summary,
          },
        }));
        break;
      case "cell_failed":
        setCells((prev) => ({
          ...prev,
          [evt.cell_id]: {
            ...(prev[evt.cell_id] ?? cellPlaceholder(evt.cell_id, sweepId)),
            status: "failed",
            completed_at: evt.completed_at,
            error_class: evt.error_class,
            error_message: evt.error_message,
          },
        }));
        break;
      case "sweep_done":
        setSummary({
          total_cells: evt.total_cells,
          succeeded: evt.succeeded,
          failed: evt.failed,
          cancelled: evt.cancelled,
          total_runtime_ms: evt.total_runtime_ms,
          total_cost_usd: evt.total_cost_usd,
        });
        break;
    }
  }

  async function handleRun() {
    setBusy(true);
    setError(null);
    try {
      await api.runSweep(sweepId);
      const fresh = await api.getSweep(sweepId);
      setSweep(fresh);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function handleCancel() {
    setBusy(true);
    setError(null);
    try {
      await api.cancelSweep(sweepId);
      const fresh = await api.getSweep(sweepId);
      setSweep(fresh);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  const orderedCells = useMemo(
    () => Object.values(cells).sort((a, b) => a.id - b.id),
    [cells],
  );

  return (
    <div className="mx-auto max-w-5xl space-y-6 p-6">
      <PageHeader
        title="Sweep run"
        description="Live executor view: per-cell status as the sweep runs, streaming progress, and cancel. Each completed cell writes a row to the Leaderboard for this dataset."
        plainEnglish={
          <>
            A sweep can take minutes to hours depending on how many
            combinations you queued. This page is the live status board —
            each row is one combination (a{" "}
            <Term define="One specific combination of pipeline settings inside a sweep — one chunker + one embedder + one search method + one language model. The sweep runs one cell at a time and writes one Leaderboard row per cell.">
              cell
            </Term>
            ), and you can watch them flip from queued → running → done
            (with a score) or failed (with an error). Hit Cancel if you've
            seen enough; everything that already finished still shows up on
            the{" "}
            <Term define="The per-dataset scoreboard. Every finished sweep cell becomes one row, sortable by any column and re-rankable by adjusting the weight sliders.">
              Leaderboard
            </Term>
            .
          </>
        }
        actions={
          onBack && (
            <Button onClick={onBack} className="bg-slate-200 text-slate-900 hover:bg-slate-300">
              ← Back
            </Button>
          )
        }
      />
      <p className="text-sm text-slate-500">
        Sweep <span className="font-mono">#{sweepId}</span>
        {sweep && (
          <>
            {" "}— status <span className="font-mono">{sweep.status}</span>
          </>
        )}
      </p>

      <div className="flex gap-3">
        {sweep && sweep.status === "queued" && (
          <Button onClick={handleRun} disabled={busy}>
            {busy ? "Starting…" : "Run"}
          </Button>
        )}
        {sweep && (sweep.status === "running" || sweep.status === "queued") && (
          <Button
            onClick={handleCancel}
            disabled={busy}
            className="bg-slate-200 text-slate-900 hover:bg-slate-300"
          >
            Cancel
          </Button>
        )}
      </div>

      {error && (
        <Card>
          <CardContent>
            <p className="text-sm text-red-600">{error}</p>
          </CardContent>
        </Card>
      )}

      {summary && (
        <Card>
          <CardHeader>
            <CardTitle>Summary</CardTitle>
          </CardHeader>
          <CardContent>
            <p data-testid="sweep-summary" className="text-sm">
              <span className="font-mono">{summary.succeeded}</span> succeeded
              {" · "}
              <span className="font-mono">{summary.failed}</span> failed
              {" · "}
              <span className="font-mono">{summary.cancelled}</span> cancelled
              {" · "}
              <span className="font-mono">
                {Math.round(summary.total_runtime_ms)} ms
              </span>
              {" · "}
              <span className="font-mono">
                ${summary.total_cost_usd.toFixed(4)}
              </span>
            </p>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Cells ({orderedCells.length})</CardTitle>
        </CardHeader>
        <CardContent>
          {orderedCells.length === 0 ? (
            <p className="text-sm text-slate-500">Loading cells…</p>
          ) : (
            <ul className="space-y-2">
              {orderedCells.map((c) => (
                <CellRow key={c.id} cell={c} />
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function CellRow({ cell }: { cell: QueryCell }) {
  return (
    <li
      data-testid={`cell-row-${cell.id}`}
      className={`flex items-start justify-between gap-3 rounded border px-3 py-2 text-sm ${rowClass(cell.status)}`}
    >
      <div className="min-w-0 flex-1">
        <p className="truncate font-mono text-xs text-slate-700">
          {cell.retriever} · {cell.generator}
        </p>
        <p className="truncate font-mono text-xs text-slate-500">
          {cell.parser} · {cell.chunker} · {cell.embedder} · {cell.vector_store}
        </p>
        {cell.error_message && (
          <p className="mt-1 text-xs text-red-700">
            {cell.error_class}: {cell.error_message}
          </p>
        )}
        {cell.result_summary && <CellSummary summary={cell.result_summary} />}
      </div>
      <span className={`shrink-0 rounded px-2 py-0.5 text-xs ${statusPillClass(cell.status)}`}>
        {cell.status}
      </span>
    </li>
  );
}

function CellSummary({ summary }: { summary: QueryCellResultSummary }) {
  return (
    <p className="mt-1 text-xs text-slate-700">
      qa <span className="font-mono">{summary.qa_score.toFixed(2)}</span>
      {" · "}
      <span className="font-mono">{Math.round(summary.total_latency_ms)} ms</span>
      {" · "}
      <span className="font-mono">${summary.cost_usd.toFixed(4)}</span>
    </p>
  );
}

function rowClass(status: string): string {
  switch (status) {
    case "running":
      return "border-blue-300 bg-blue-50";
    case "done":
      return "border-emerald-300 bg-emerald-50";
    case "failed":
      return "border-red-300 bg-red-50";
    case "cancelled":
      return "border-slate-300 bg-slate-100";
    default:
      return "border-slate-200 bg-white";
  }
}

function statusPillClass(status: string): string {
  switch (status) {
    case "running":
      return "bg-blue-100 text-blue-800";
    case "done":
      return "bg-emerald-100 text-emerald-800";
    case "failed":
      return "bg-red-100 text-red-800";
    case "cancelled":
      return "bg-slate-200 text-slate-700";
    default:
      return "bg-slate-100 text-slate-600";
  }
}

function cellPlaceholder(cellId: number, sweepId: number): QueryCell {
  return {
    id: cellId,
    sweep_id: sweepId,
    parser: "",
    chunker: "",
    embedder: "",
    vector_store: "",
    retriever: "",
    generator: "",
    content_hash: "",
    status: "queued",
    created_at: 0,
    started_at: null,
    completed_at: null,
    error_class: null,
    error_message: null,
    result_summary: null,
  };
}
