import { useEffect, useState, type ComponentType, type SVGProps } from "react";
import {
  Activity,
  Database,
  Gauge,
  Layers,
  MessageSquare,
  Settings,
  Star,
  Trophy,
  Upload,
} from "lucide-react";
import { Logo } from "./components/Logo";
import { Chat } from "./pages/Chat";
import { Datasets } from "./pages/Datasets";
import { Eval } from "./pages/Eval";
import { Goldens } from "./pages/Goldens";
import { Ingest } from "./pages/Ingest";
import { Leaderboard } from "./pages/Leaderboard";
import { Sweep } from "./pages/Sweep";
import { SweepRun } from "./pages/SweepRun";
import { Trace } from "./pages/Trace";
import { api, type Dataset, type IngestionRun } from "@/lib/api";

type ViewKind =
  | "datasets"
  | "ingest"
  | "goldens"
  | "eval"
  | "leaderboard"
  | "sweep"
  | "chat"
  | "trace";

type View =
  | { kind: "datasets" }
  | { kind: "ingest" }
  | { kind: "goldens" }
  | { kind: "eval" }
  | { kind: "leaderboard" }
  | { kind: "sweep" }
  | { kind: "sweep_run"; sweepId: number }
  | { kind: "chat" }
  | { kind: "trace"; traceId: number };

const DATASET_KEY = "benchrag.dataset.selected";

// ---- URL <-> View mapping --------------------------------------------------
// Path-based routing for the view, ``?dataset=N`` query param for the
// global dataset selection. The query lets you bookmark + share a URL
// like ``/goldens?dataset=7`` and land back exactly where you were —
// reloading the page restores both the view *and* the selected dataset
// without having to re-pick from the Datasets list. localStorage is
// still the fallback when no query param is present (preserves the
// "click around without thinking about URLs" UX from slice-19).
//
// ``/datasets`` (the list) and ``/trace/...`` (globally addressable by
// trace id) deliberately omit the dataset param — it'd be misleading.

const DATASET_SCOPED_VIEW_KINDS: ReadonlyArray<ViewKind> = [
  "ingest",
  "goldens",
  "eval",
  "leaderboard",
  "sweep",
  "chat",
];

function isDatasetScopedView(view: View): boolean {
  if (view.kind === "sweep_run") return true;
  return DATASET_SCOPED_VIEW_KINDS.includes(view.kind as ViewKind);
}

function viewToPath(view: View, datasetId: number | null): string {
  const base = (() => {
    switch (view.kind) {
      case "datasets":
        return "/datasets";
      case "ingest":
        return "/ingest";
      case "goldens":
        return "/goldens";
      case "eval":
        return "/eval";
      case "leaderboard":
        return "/leaderboard";
      case "sweep":
        return "/sweep";
      case "sweep_run":
        return `/sweep/${view.sweepId}`;
      case "chat":
        return "/chat";
      case "trace":
        return `/trace/${view.traceId}`;
    }
  })();
  if (datasetId !== null && isDatasetScopedView(view)) {
    return `${base}?dataset=${datasetId}`;
  }
  return base;
}

function pathToView(path: string): View {
  // Strip any query/hash so route matching only sees the pathname.
  const bare = path.split("?")[0].split("#")[0];
  if (bare === "/" || bare === "/datasets") return { kind: "datasets" };
  if (bare === "/ingest") return { kind: "ingest" };
  if (bare === "/goldens") return { kind: "goldens" };
  if (bare === "/eval") return { kind: "eval" };
  if (bare === "/leaderboard") return { kind: "leaderboard" };
  if (bare === "/sweep") return { kind: "sweep" };
  if (bare === "/chat") return { kind: "chat" };
  const sweepRun = bare.match(/^\/sweep\/(\d+)$/);
  if (sweepRun) return { kind: "sweep_run", sweepId: Number(sweepRun[1]) };
  const trace = bare.match(/^\/trace\/(\d+)$/);
  if (trace) return { kind: "trace", traceId: Number(trace[1]) };
  return { kind: "datasets" };
}

function datasetIdFromSearch(search: string): number | null {
  const params = new URLSearchParams(search);
  const raw = params.get("dataset");
  if (!raw) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

function readInitialView(): View {
  if (typeof window === "undefined") return { kind: "datasets" };
  return pathToView(window.location.pathname);
}

function readInitialDatasetId(): number | null {
  if (typeof window === "undefined") return null;
  // URL wins over localStorage so deep-links override the last session's
  // pick — sharing a link with a friend shouldn't snap them back to
  // whatever dataset *they* last had selected.
  const fromUrl = datasetIdFromSearch(window.location.search);
  if (fromUrl !== null) return fromUrl;
  const raw = window.localStorage.getItem(DATASET_KEY);
  if (!raw) return null;
  const n = Number(raw);
  return Number.isFinite(n) ? n : null;
}

export function App() {
  const [view, setView] = useState<View>(readInitialView);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetsLoaded, setDatasetsLoaded] = useState(false);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(
    readInitialDatasetId,
  );
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  // Eval-result count for the currently-selected dataset, surfaced in
  // the rail next to "Leaderboard" so new users see at a glance whether
  // there's anything ranked yet. ``null`` = no dataset selected; ``0`` =
  // dataset has no runs.
  const [evalCount, setEvalCount] = useState<number | null>(null);
  // Total goldens (QA + connections + claims) for the current dataset.
  // Same null/0 semantics as evalCount — null means "no dataset"; 0 means
  // "dataset has no goldens yet".
  const [goldensCount, setGoldensCount] = useState<number | null>(null);
  const [lastTraceId, setLastTraceId] = useState<number | null>(null);

  const selectedDataset =
    selectedDatasetId === null
      ? null
      : datasets.find((d) => d.id === selectedDatasetId) ?? null;

  // Keep window.location in lock-step with (view, selectedDatasetId).
  // A single effect drives the URL so there's no risk of setView and a
  // setSelectedDatasetId call racing each other to pushState.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const target = viewToPath(view, selectedDatasetId);
    const current = window.location.pathname + window.location.search;
    if (current !== target) {
      window.history.pushState({}, "", target);
    }
  }, [view, selectedDatasetId]);

  // Browser back / forward → re-derive both pieces from the URL.
  useEffect(() => {
    if (typeof window === "undefined") return;
    function onPop() {
      setView(pathToView(window.location.pathname));
      const fromUrl = datasetIdFromSearch(window.location.search);
      // popstate may land on a non-scoped view (/datasets, /trace) with
      // no ?dataset param — leave the in-memory selection alone there
      // so navigating back from /trace doesn't clobber it.
      if (fromUrl !== null) setSelectedDatasetId(fromUrl);
    }
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        setDatasets(await api.listDatasets());
      } catch {
        setDatasets([]);
      } finally {
        setDatasetsLoaded(true);
      }
    })();
  }, []);

  // Refresh ingestions whenever the selected dataset changes so Chat's
  // enabled/disabled state can react without each page fetching its own
  // copy.
  useEffect(() => {
    if (selectedDatasetId === null) {
      setIngestions([]);
      setEvalCount(null);
      setGoldensCount(null);
      return;
    }
    void (async () => {
      try {
        setIngestions(await api.listIngestions(selectedDatasetId));
      } catch {
        setIngestions([]);
      }
    })();
    void (async () => {
      try {
        const results = await api.listResults(selectedDatasetId);
        setEvalCount(results.length);
      } catch {
        setEvalCount(0);
      }
    })();
    void (async () => {
      try {
        const [qa, connections, claims] = await Promise.all([
          api.listQaGoldens(selectedDatasetId),
          api.listConnectionGoldens(selectedDatasetId),
          api.listClaimGoldens(selectedDatasetId),
        ]);
        setGoldensCount(qa.length + connections.length + claims.length);
      } catch {
        setGoldensCount(0);
      }
    })();
  }, [selectedDatasetId]);

  // Drop the global selection if the underlying dataset row is gone
  // (e.g. the operator deleted it from the Datasets page).
  useEffect(() => {
    if (selectedDatasetId === null) return;
    if (datasets.length === 0) return;
    if (!datasets.some((d) => d.id === selectedDatasetId)) {
      setSelectedDatasetId(null);
      window.localStorage.removeItem(DATASET_KEY);
      setView({ kind: "datasets" });
    }
  }, [datasets, selectedDatasetId]);

  // Deep-link guard: refreshing on /goldens?dataset=7 with no matching
  // dataset row lands on a blank page (the conditional render below
  // gates on selectedDataset). Redirect to /datasets instead — but
  // *only after* the datasets list has loaded, otherwise we'd race
  // against the URL-restored selection and bounce a legitimate
  // deep-link back to /datasets.
  useEffect(() => {
    if (!datasetsLoaded) return;
    if (selectedDataset !== null) return;
    if (isDatasetScopedView(view)) {
      setView({ kind: "datasets" });
    }
  }, [view, selectedDataset, datasetsLoaded]);

  const hasDoneIngestion = ingestions.some((r) => r.status === "done");

  // Browser title — {dataset} · {page} — BenchRag when a dataset is
  // selected, BenchRag — {page} otherwise.
  useEffect(() => {
    const page = pageTitle(view);
    if (selectedDataset) {
      document.title = `${selectedDataset.name} · ${page} — BenchRag`;
    } else {
      document.title = `BenchRag — ${page}`;
    }
  }, [view, selectedDataset]);

  function handleSelectDataset(d: Dataset) {
    setSelectedDatasetId(d.id);
    window.localStorage.setItem(DATASET_KEY, String(d.id));
    // Auto-navigate: Ingest if no done ingestions, else Chat. Avoids
    // dropping the operator into a Chat that can't ask anything yet.
    void (async () => {
      let next: ViewKind = "ingest";
      try {
        const runs = await api.listIngestions(d.id);
        setIngestions(runs);
        if (runs.some((r) => r.status === "done")) next = "chat";
      } catch {
        // leaving on Ingest is fine if the listing call blips
      }
      setView({ kind: next });
    })();
  }

  function handleClearDataset() {
    setSelectedDatasetId(null);
    window.localStorage.removeItem(DATASET_KEY);
    setView({ kind: "datasets" });
  }

  function navigate(kind: ViewKind) {
    if (kind === "trace") {
      if (lastTraceId !== null) setView({ kind: "trace", traceId: lastTraceId });
      return;
    }
    setView({ kind });
  }

  return (
    <div className="min-h-screen bg-slate-50">
      <Rail
        view={view}
        selectedDataset={selectedDataset}
        traceEnabled={lastTraceId !== null}
        chatEnabled={selectedDataset !== null && hasDoneIngestion}
        datasetCount={datasetsLoaded ? datasets.length : null}
        ingestionCount={selectedDataset !== null ? ingestions.length : null}
        goldensCount={goldensCount}
        evalCount={evalCount}
        onNavigate={navigate}
        onClearDataset={handleClearDataset}
      />
      <main className="ml-52 min-w-0">
        {view.kind === "datasets" && (
          <Datasets
            onSelect={handleSelectDataset}
            selectedDatasetId={selectedDatasetId}
          />
        )}
        {view.kind === "ingest" && selectedDataset && (
          <Ingest
            dataset={selectedDataset}
            onIngestComplete={(runs) => setIngestions(runs)}
          />
        )}
        {view.kind === "goldens" && selectedDataset && (
          <Goldens
            dataset={selectedDataset}
            onGotoIngest={() => setView({ kind: "ingest" })}
            onGotoEval={() => setView({ kind: "eval" })}
          />
        )}
        {view.kind === "eval" && selectedDataset && (
          <Eval
            dataset={selectedDataset}
            onGotoIngest={() => setView({ kind: "ingest" })}
          />
        )}
        {view.kind === "leaderboard" && selectedDataset && (
          <Leaderboard
            dataset={selectedDataset}
            onViewTrace={(traceId) => {
              setLastTraceId(traceId);
              setView({ kind: "trace", traceId });
            }}
            onGotoEval={() => setView({ kind: "eval" })}
          />
        )}
        {view.kind === "sweep" && selectedDataset && (
          <Sweep
            dataset={selectedDataset}
            onSweepCreated={(sweep) =>
              setView({ kind: "sweep_run", sweepId: sweep.id })
            }
          />
        )}
        {view.kind === "sweep_run" && selectedDataset && (
          <SweepRun
            sweepId={view.sweepId}
            onBack={() => setView({ kind: "sweep" })}
          />
        )}
        {view.kind === "chat" && selectedDataset && (
          <Chat
            dataset={selectedDataset}
            onViewTrace={(traceId) => {
              setLastTraceId(traceId);
              setView({ kind: "trace", traceId });
            }}
            onGotoIngest={() => setView({ kind: "ingest" })}
          />
        )}
        {view.kind === "trace" && (
          <Trace traceId={view.traceId} onBack={() => setView({ kind: "chat" })} />
        )}
      </main>
    </div>
  );
}

function pageTitle(view: View): string {
  switch (view.kind) {
    case "datasets":
      return "Datasets";
    case "ingest":
      return "Ingest";
    case "goldens":
      return "Goldens";
    case "eval":
      return "Eval";
    case "leaderboard":
      return "Leaderboard";
    case "sweep":
      return "Sweep";
    case "sweep_run":
      return `Sweep run #${view.sweepId}`;
    case "chat":
      return "Chat";
    case "trace":
      return `Trace #${view.traceId}`;
  }
}

function Rail({
  view,
  selectedDataset,
  traceEnabled,
  chatEnabled,
  datasetCount,
  ingestionCount,
  goldensCount,
  evalCount,
  onNavigate,
  onClearDataset,
}: {
  view: View;
  selectedDataset: Dataset | null;
  traceEnabled: boolean;
  chatEnabled: boolean;
  datasetCount: number | null;
  ingestionCount: number | null;
  goldensCount: number | null;
  evalCount: number | null;
  onNavigate: (k: ViewKind) => void;
  onClearDataset: () => void;
}) {
  const current = view.kind;
  const datasetScopedEnabled = selectedDataset !== null;
  return (
    <aside
      aria-label="primary"
      className="fixed left-0 top-0 flex h-screen w-52 flex-col justify-between border-r border-slate-200 bg-white py-4"
    >
      <div className="flex flex-col gap-2 px-3">
        <div className="flex items-center gap-2 px-1 pb-2">
          <Logo size={22} />
          <span className="text-base font-semibold tracking-tight text-slate-900">
            BenchRag
          </span>
        </div>
        {selectedDataset && (
          <div
            aria-label="current dataset"
            className="flex items-center justify-between rounded-md bg-blue-50 px-2 py-1 text-xs text-blue-700"
          >
            <span className="truncate font-medium" title={selectedDataset.name}>
              {selectedDataset.name}
            </span>
            <button
              type="button"
              aria-label="clear selected dataset"
              onClick={onClearDataset}
              className="ml-2 shrink-0 text-blue-500 hover:text-blue-700"
            >
              ×
            </button>
          </div>
        )}
        <nav aria-label="sections" className="mt-2 flex flex-col gap-1">
          <RailItem
            label="Datasets"
            icon={Database}
            active={current === "datasets"}
            count={datasetCount}
            onClick={() => onNavigate("datasets")}
          />
          <div className="my-1 border-t border-slate-100" />
          <RailItem
            label="Ingest"
            icon={Upload}
            active={current === "ingest"}
            disabled={!datasetScopedEnabled}
            count={datasetScopedEnabled ? ingestionCount : null}
            onClick={() => onNavigate("ingest")}
          />
          <RailItem
            label="Goldens"
            icon={Star}
            active={current === "goldens"}
            disabled={!datasetScopedEnabled}
            count={datasetScopedEnabled ? goldensCount : null}
            onClick={() => onNavigate("goldens")}
          />
          <RailItem
            label="Eval"
            icon={Gauge}
            active={current === "eval"}
            disabled={!datasetScopedEnabled}
            onClick={() => onNavigate("eval")}
          />
          <RailItem
            label="Leaderboard"
            icon={Trophy}
            active={current === "leaderboard"}
            disabled={!datasetScopedEnabled}
            count={datasetScopedEnabled ? evalCount : null}
            onClick={() => onNavigate("leaderboard")}
          />
          <RailItem
            label="Sweep"
            icon={Layers}
            active={current === "sweep"}
            disabled={!datasetScopedEnabled}
            onClick={() => onNavigate("sweep")}
          />
          <RailItem
            label="Chat"
            icon={MessageSquare}
            active={current === "chat"}
            disabled={!chatEnabled}
            onClick={() => onNavigate("chat")}
          />
          <RailItem
            label="Trace"
            icon={Activity}
            active={current === "trace"}
            disabled={!traceEnabled}
            onClick={() => onNavigate("trace")}
          />
        </nav>
      </div>
      <div className="px-3">
        <RailItem
          label="Settings"
          icon={Settings}
          active={false}
          disabled
          onClick={() => {}}
        />
      </div>
    </aside>
  );
}

type IconType = ComponentType<SVGProps<SVGSVGElement>>;

function RailItem({
  active,
  disabled,
  onClick,
  label,
  icon: Icon,
  count,
}: {
  active: boolean;
  disabled?: boolean;
  onClick: () => void;
  label: string;
  icon: IconType;
  /** Optional item count rendered in parens after the label.
   *  ``null`` (not loaded / not applicable) hides it. ``0`` shows "(0)"
   *  so new users see that the section is empty rather than missing. */
  count?: number | null;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      aria-current={active ? "page" : undefined}
      disabled={disabled}
      onClick={onClick}
      className={`flex h-9 w-full items-center gap-2.5 rounded-md px-3 text-left text-sm font-medium transition-colors ${
        active
          ? "bg-blue-100 text-blue-900"
          : disabled
            ? "text-slate-400"
            : "text-slate-700 hover:bg-slate-100"
      } ${disabled ? "cursor-not-allowed" : ""}`}
    >
      <Icon
        aria-hidden="true"
        width={16}
        height={16}
        strokeWidth={1.75}
        className="shrink-0"
      />
      <span className="truncate">{label}</span>
      {count !== null && count !== undefined && (
        <span className="ml-auto text-xs text-slate-400">({count})</span>
      )}
    </button>
  );
}
