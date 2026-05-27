import { useEffect, useState, type ComponentType, type SVGProps } from "react";
import {
  Activity,
  Database,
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
  | "leaderboard"
  | "sweep"
  | "chat"
  | "trace";

type View =
  | { kind: "datasets" }
  | { kind: "ingest" }
  | { kind: "goldens" }
  | { kind: "leaderboard" }
  | { kind: "sweep" }
  | { kind: "sweep_run"; sweepId: number }
  | { kind: "chat" }
  | { kind: "trace"; traceId: number };

const DATASET_KEY = "benchrag.dataset.selected";

// ---- URL <-> View mapping --------------------------------------------------
// Path-based routing. The selected dataset is *not* in the URL — it lives in
// localStorage so deep-links work across reloads without leaking ids into
// shared URLs. Dataset-scoped pages redirect to /datasets when no dataset is
// selected.
function viewToPath(view: View): string {
  switch (view.kind) {
    case "datasets":
      return "/datasets";
    case "ingest":
      return "/ingest";
    case "goldens":
      return "/goldens";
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
}

function pathToView(path: string): View {
  if (path === "/" || path === "/datasets") return { kind: "datasets" };
  if (path === "/ingest") return { kind: "ingest" };
  if (path === "/goldens") return { kind: "goldens" };
  if (path === "/leaderboard") return { kind: "leaderboard" };
  if (path === "/sweep") return { kind: "sweep" };
  if (path === "/chat") return { kind: "chat" };
  const sweepRun = path.match(/^\/sweep\/(\d+)$/);
  if (sweepRun) return { kind: "sweep_run", sweepId: Number(sweepRun[1]) };
  const trace = path.match(/^\/trace\/(\d+)$/);
  if (trace) return { kind: "trace", traceId: Number(trace[1]) };
  // Unknown path → land on Datasets.
  return { kind: "datasets" };
}

function readInitialView(): View {
  if (typeof window === "undefined") return { kind: "datasets" };
  return pathToView(window.location.pathname);
}

export function App() {
  const [view, setViewRaw] = useState<View>(readInitialView);

  // Wrap setView so every state change syncs the URL via pushState. The
  // empty/duplicate-path guard avoids stacking identical history entries
  // (e.g. setView called from inside a useEffect that fired on the same
  // render).
  function setView(next: View) {
    setViewRaw(next);
    if (typeof window === "undefined") return;
    const path = viewToPath(next);
    if (window.location.pathname !== path) {
      window.history.pushState({}, "", path);
    }
  }

  // Browser back / forward → re-derive view from the new pathname.
  useEffect(() => {
    if (typeof window === "undefined") return;
    function onPop() {
      setViewRaw(pathToView(window.location.pathname));
    }
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(
    () => {
      if (typeof window === "undefined") return null;
      const raw = window.localStorage.getItem(DATASET_KEY);
      if (!raw) return null;
      const n = Number(raw);
      return Number.isFinite(n) ? n : null;
    },
  );
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [lastTraceId, setLastTraceId] = useState<number | null>(null);

  const selectedDataset =
    selectedDatasetId === null
      ? null
      : datasets.find((d) => d.id === selectedDatasetId) ?? null;

  useEffect(() => {
    void (async () => {
      try {
        setDatasets(await api.listDatasets());
      } catch {
        setDatasets([]);
      }
    })();
  }, []);

  // Refresh ingestions whenever the selected dataset changes so Chat's
  // enabled/disabled state can react without each page fetching its own
  // copy.
  useEffect(() => {
    if (selectedDatasetId === null) {
      setIngestions([]);
      return;
    }
    void (async () => {
      try {
        setIngestions(await api.listIngestions(selectedDatasetId));
      } catch {
        setIngestions([]);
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

  // Deep-link guard: refreshing on /ingest /goldens /chat /etc with no
  // dataset selected lands on a blank page (the conditional render below
  // gates on selectedDataset). Redirect to /datasets instead.
  useEffect(() => {
    if (selectedDataset !== null) return;
    const datasetScoped: ViewKind[] = [
      "ingest",
      "goldens",
      "leaderboard",
      "sweep",
      "chat",
    ];
    if (
      view.kind === "sweep_run" ||
      datasetScoped.includes(view.kind as ViewKind)
    ) {
      setView({ kind: "datasets" });
    }
  }, [view, selectedDataset]);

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
          />
        )}
        {view.kind === "leaderboard" && selectedDataset && (
          <Leaderboard
            dataset={selectedDataset}
            onViewTrace={(traceId) => {
              setLastTraceId(traceId);
              setView({ kind: "trace", traceId });
            }}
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
  onNavigate,
  onClearDataset,
}: {
  view: View;
  selectedDataset: Dataset | null;
  traceEnabled: boolean;
  chatEnabled: boolean;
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
            onClick={() => onNavigate("datasets")}
          />
          <div className="my-1 border-t border-slate-100" />
          <RailItem
            label="Ingest"
            icon={Upload}
            active={current === "ingest"}
            disabled={!datasetScopedEnabled}
            onClick={() => onNavigate("ingest")}
          />
          <RailItem
            label="Goldens"
            icon={Star}
            active={current === "goldens"}
            disabled={!datasetScopedEnabled}
            onClick={() => onNavigate("goldens")}
          />
          <RailItem
            label="Leaderboard"
            icon={Trophy}
            active={current === "leaderboard"}
            disabled={!datasetScopedEnabled}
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
}: {
  active: boolean;
  disabled?: boolean;
  onClick: () => void;
  label: string;
  icon: IconType;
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
    </button>
  );
}
