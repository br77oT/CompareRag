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
  type ClaimEvidenceLabel,
  type Dataset,
  type EvalResult,
  type GoldenClaim,
  type GoldenConnection,
  type GoldenLink,
  type GoldenQA,
  type GoldenQADifficulty,
  type GoldenQASource,
  type GoldenStance,
  type IngestionRun,
  type RetrieverName,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";

type Props = {
  dataset: Dataset;
  onGotoIngest: () => void;
};

type Tab = "qa" | "connections" | "claims" | "run";

const TABS: { id: Tab; label: string }[] = [
  { id: "qa", label: "QA" },
  { id: "connections", label: "Connections" },
  { id: "claims", label: "Claims" },
  { id: "run", label: "Run eval" },
];

const TAB_CAPTIONS: Record<Tab, string> = {
  qa: "Question + which chunks answer it. Used by Run eval and the Leaderboard (recall@k, faithfulness).",
  connections:
    "Two ideas + the chunks that link them. Used by Connect-mode evals in sweeps.",
  claims:
    "A claim + which chunks support / refute / give no evidence. Used by Claim-mode evals in sweeps.",
  run: "Score a retriever/generator combo against the QA goldens above.",
};

const DIFFICULTIES: GoldenQADifficulty[] = ["easy", "medium", "hard"];
const SOURCES: GoldenQASource[] = ["synthetic", "curated"];
const STANCES: GoldenStance[] = [
  "supported",
  "refuted",
  "mixed",
  "no_evidence",
];
const EVIDENCE_LABELS: ClaimEvidenceLabel[] = ["support", "refute", "neutral"];

// Slice 17 expanded this page from "Run QA eval" into the golden-data
// editing + synthesis surface. Three editor tabs (QA, Connections,
// Claims) host inline add/edit/delete + Save; the existing Run eval
// form lives on its own sub-tab. Edits PUT the full list back so the
// repo on disk is the single source of truth.
//
// State (ingestions, the three goldens lists, eval history) is owned
// by this parent so the Stepper at the top can reflect prerequisite
// progress (ingest → QA → connections/claims → run eval). Children
// are controlled — they receive entries + setEntries from here.
// Default count for the stepper's one-click synthesis. Picked small so
// first-time users get a tractable answer-key in <1 min on laptop-class
// hardware; per-tab controls still expose arbitrary n for power users.
const STEPPER_SYNTH_N = 10;

type SynthDimension = "qa" | "connections" | "claims";

type SynthProgress = {
  dimension: SynthDimension;
  current: number;
  total: number;
};

// Event shapes published by the backend's synthesize-all orchestrator.
// Kept narrow on purpose — the page only renders a couple of fields, so
// we don't try to model the whole payload.
type SynthEvent =
  | { type: "synth_started"; dimension: SynthDimension; total: number }
  | {
      type: "synth_item";
      dimension: SynthDimension;
      index: number;
      total: number;
      id: string;
    }
  | {
      type: "synth_dimension_done";
      dimension: SynthDimension;
      count: number;
    }
  | { type: "synth_done"; counts: Record<SynthDimension, number> }
  | {
      type: "synth_error";
      dimension: SynthDimension | null;
      message: string;
    };

export function Goldens({ dataset, onGotoIngest }: Props) {
  const [tab, setTab] = useState<Tab>("qa");
  const [ingestions, setIngestions] = useState<IngestionRun[]>([]);
  const [qa, setQa] = useState<GoldenQA[]>([]);
  const [connections, setConnections] = useState<GoldenConnection[]>([]);
  const [claims, setClaims] = useState<GoldenClaim[]>([]);
  const [history, setHistory] = useState<EvalResult[]>([]);
  const [synthBusy, setSynthBusy] = useState(false);
  const [synthError, setSynthError] = useState<string | null>(null);
  const [synthProgress, setSynthProgress] = useState<SynthProgress | null>(
    null,
  );
  const eventSourceRef = useRef<EventSource | null>(null);

  // Close any open SSE stream on unmount; otherwise navigating away
  // mid-synth leaks a connection.
  useEffect(() => {
    return () => {
      eventSourceRef.current?.close();
      eventSourceRef.current = null;
    };
  }, []);

  async function handleSynthesizeAll() {
    setSynthBusy(true);
    setSynthError(null);
    setSynthProgress(null);
    let job_id: string;
    try {
      const resp = await api.synthesizeAllGoldens(dataset.id, STEPPER_SYNTH_N);
      job_id = resp.job_id;
    } catch (e: unknown) {
      setSynthBusy(false);
      setSynthError(e instanceof Error ? e.message : String(e));
      return;
    }

    const es = new EventSource(api.synthEventsUrl(dataset.id, job_id));
    eventSourceRef.current = es;

    es.onmessage = (msg) => {
      let evt: SynthEvent;
      try {
        evt = JSON.parse(msg.data) as SynthEvent;
      } catch {
        return;
      }
      if (evt.type === "synth_started") {
        setSynthProgress({
          dimension: evt.dimension,
          current: 0,
          total: evt.total,
        });
      } else if (evt.type === "synth_item") {
        setSynthProgress({
          dimension: evt.dimension,
          current: evt.index,
          total: evt.total,
        });
      } else if (evt.type === "synth_dimension_done") {
        // Refresh that dimension's list mid-flight so the editor reflects
        // it once the user switches tabs after the run.
        void refreshDimension(evt.dimension);
      } else if (evt.type === "synth_done") {
        void Promise.all([
          refreshDimension("qa"),
          refreshDimension("connections"),
          refreshDimension("claims"),
        ]).finally(() => {
          setSynthBusy(false);
          setSynthProgress(null);
        });
        es.close();
        eventSourceRef.current = null;
      } else if (evt.type === "synth_error") {
        setSynthError(evt.message);
        setSynthBusy(false);
        setSynthProgress(null);
        es.close();
        eventSourceRef.current = null;
      }
    };

    es.onerror = () => {
      // EventSource auto-reconnects on transport errors — only treat a
      // hard close as failure if we never saw a terminal event.
      if (es.readyState === EventSource.CLOSED && eventSourceRef.current) {
        setSynthError("lost connection to synthesis stream");
        setSynthBusy(false);
        setSynthProgress(null);
        eventSourceRef.current = null;
      }
    };
  }

  async function refreshDimension(dim: SynthDimension) {
    if (dim === "qa") {
      setQa(await api.listQaGoldens(dataset.id));
    } else if (dim === "connections") {
      setConnections(await api.listConnectionGoldens(dataset.id));
    } else if (dim === "claims") {
      setClaims(await api.listClaimGoldens(dataset.id));
    }
  }

  useEffect(() => {
    void (async () => {
      try {
        setIngestions(await api.listIngestions(dataset.id));
      } catch {
        setIngestions([]);
      }
      try {
        setQa(await api.listQaGoldens(dataset.id));
      } catch {
        setQa([]);
      }
      try {
        setConnections(await api.listConnectionGoldens(dataset.id));
      } catch {
        setConnections([]);
      }
      try {
        setClaims(await api.listClaimGoldens(dataset.id));
      } catch {
        setClaims([]);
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
    <div className="mx-auto max-w-4xl space-y-6 p-6">
      <PageHeader
        title="Goldens"
        description="View, edit, or synthesise the golden eval entries — QA pairs, Connections, and Claims — this dataset is benchmarked against. The leaderboard's scores are computed against these."
        plainEnglish={
          <>
            <Term define="The trusted answer key: hand-curated or AI-generated test questions, each paired with the passages that actually contain the answer. Scores on the Leaderboard are computed by comparing a setup's behavior against these.">
              Goldens
            </Term>{" "}
            are the answer key. For each test question we record which
            passages in the document actually contain the answer, so later we
            can check whether a given setup found the right passages and
            answered them correctly.{" "}
            <Term define="Use a language model to read the document and draft test questions from it. Each generated question is tagged so you can see which ones came from the model vs. a human.">
              Synthesise
            </Term>{" "}
            uses an AI to draft new questions automatically by reading the
            document — useful for bootstrapping an answer key when you don't
            have one yet.
          </>
        }
      />

      <Stepper
        hasDoneIngestion={hasDoneIngestion}
        qaCount={qa.length}
        connectionCount={connections.length}
        claimCount={claims.length}
        resultCount={history.length}
        synthBusy={synthBusy}
        synthProgress={synthProgress}
        onGotoIngest={onGotoIngest}
        onGotoTab={setTab}
        onSynthesizeAll={handleSynthesizeAll}
      />

      {synthError && (
        <Card>
          <CardContent>
            <p role="alert" className="text-sm text-red-600">
              Synthesis failed: {synthError}
            </p>
          </CardContent>
        </Card>
      )}

      <Tabs tab={tab} onChange={setTab} />

      {tab === "qa" &&
        (hasDoneIngestion ? (
          <QaEditor dataset={dataset} entries={qa} setEntries={setQa} />
        ) : (
          <IngestFirstGate onGotoIngest={onGotoIngest} />
        ))}
      {tab === "connections" &&
        (hasDoneIngestion ? (
          <ConnectionsEditor
            dataset={dataset}
            entries={connections}
            setEntries={setConnections}
          />
        ) : (
          <IngestFirstGate onGotoIngest={onGotoIngest} />
        ))}
      {tab === "claims" &&
        (hasDoneIngestion ? (
          <ClaimsEditor
            dataset={dataset}
            entries={claims}
            setEntries={setClaims}
          />
        ) : (
          <IngestFirstGate onGotoIngest={onGotoIngest} />
        ))}
      {tab === "run" && (
        <RunEvalForm
          dataset={dataset}
          ingestions={ingestions}
          history={history}
          setHistory={setHistory}
        />
      )}
    </div>
  );
}

// --- Stepper ---------------------------------------------------------
// Numbered checklist that mirrors the workflow: ingest → author QA →
// (optionally) author connections/claims → run eval. Each not-yet-done
// step exposes a one-click action when its prerequisite is satisfied.

type StepAction = {
  label: string;
  onClick: () => void;
  disabled?: boolean;
};

function Stepper({
  hasDoneIngestion,
  qaCount,
  connectionCount,
  claimCount,
  resultCount,
  synthBusy,
  synthProgress,
  onGotoIngest,
  onGotoTab,
  onSynthesizeAll,
}: {
  hasDoneIngestion: boolean;
  qaCount: number;
  connectionCount: number;
  claimCount: number;
  resultCount: number;
  synthBusy: boolean;
  synthProgress: SynthProgress | null;
  onGotoIngest: () => void;
  onGotoTab: (t: Tab) => void;
  onSynthesizeAll: () => void;
}) {
  // Step 2 + step 3 both feed off the one orchestrator call. Until the
  // run completes, *neither* step is "done"; we want a single button
  // exposed on step 2 driving all three dimensions, and step 3 to just
  // sit there marked optional with no competing action.
  const synthRunning = synthBusy || synthProgress !== null;
  const generateLabel = synthProgress
    ? `Generating ${labelFor(synthProgress.dimension)} ${synthProgress.current}/${synthProgress.total}…`
    : synthBusy
      ? "Starting…"
      : `Generate ${STEPPER_SYNTH_N} goldens (all 3)`;

  const steps: {
    n: number;
    label: string;
    done: boolean;
    optional: boolean;
    action: StepAction | null;
  }[] = [
    {
      n: 1,
      label: "Ingest the dataset",
      done: hasDoneIngestion,
      optional: false,
      action: hasDoneIngestion
        ? null
        : { label: "Go to Ingest", onClick: onGotoIngest },
    },
    {
      n: 2,
      label: "Synthesise or add QA goldens",
      done: qaCount > 0,
      optional: false,
      action:
        hasDoneIngestion && qaCount === 0
          ? {
              label: generateLabel,
              onClick: onSynthesizeAll,
              disabled: synthRunning,
            }
          : null,
    },
    {
      n: 3,
      label: "Add Connections & Claims",
      done: connectionCount > 0 || claimCount > 0,
      optional: true,
      action:
        hasDoneIngestion &&
        connectionCount === 0 &&
        claimCount === 0 &&
        !synthRunning
          ? {
              label: "Open Connections",
              onClick: () => onGotoTab("connections"),
            }
          : null,
    },
    {
      n: 4,
      label: "Run eval to score this dataset",
      done: resultCount > 0,
      optional: false,
      action:
        hasDoneIngestion && qaCount > 0 && resultCount === 0
          ? { label: "Open Run eval", onClick: () => onGotoTab("run") }
          : null,
    },
  ];

  return (
    <aside
      aria-label="goldens workflow"
      className="rounded-md border border-slate-200 bg-white p-4"
    >
      <h2 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
        How to use this page
      </h2>
      {synthProgress && (
        <div
          role="progressbar"
          aria-valuenow={synthProgress.current}
          aria-valuemin={0}
          aria-valuemax={synthProgress.total}
          aria-label={`synthesising ${synthProgress.dimension}`}
          className="mb-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-100"
        >
          <div
            className="h-full bg-blue-500 transition-all"
            style={{
              width: synthProgress.total
                ? `${(synthProgress.current / synthProgress.total) * 100}%`
                : "0%",
            }}
          />
        </div>
      )}
      <ol className="space-y-1.5 text-sm">
        {steps.map((s) => (
          <li key={s.n} className="flex items-center gap-2">
            <span
              aria-hidden="true"
              className={`inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${
                s.done
                  ? "bg-emerald-100 text-emerald-700"
                  : "bg-slate-100 text-slate-500"
              }`}
            >
              {s.done ? "✓" : s.n}
            </span>
            <span
              className={
                s.done
                  ? "text-slate-400 line-through"
                  : "text-slate-800"
              }
            >
              {s.label}
            </span>
            {s.optional && !s.done && (
              <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] uppercase text-slate-500">
                optional
              </span>
            )}
            {s.action && (
              <button
                type="button"
                onClick={s.action.onClick}
                disabled={s.action.disabled}
                className="ml-auto text-xs font-medium text-blue-700 hover:underline disabled:cursor-not-allowed disabled:text-slate-400 disabled:no-underline"
              >
                {s.action.label} →
              </button>
            )}
          </li>
        ))}
      </ol>
    </aside>
  );
}

function labelFor(dim: SynthDimension): string {
  if (dim === "qa") return "QA";
  if (dim === "connections") return "Connections";
  return "Claims";
}

function IngestFirstGate({ onGotoIngest }: { onGotoIngest: () => void }) {
  return (
    <Card>
      <CardContent className="space-y-3 py-6 text-sm">
        <p className="font-medium text-slate-900">Ingest the dataset first</p>
        <p className="text-slate-600">
          Editing goldens needs chunk IDs to reference, and those only exist
          once the document has been parsed and chunked by an ingestion run.
        </p>
        <Button onClick={onGotoIngest}>Go to Ingest →</Button>
      </CardContent>
    </Card>
  );
}

function TabCaption({ tab }: { tab: Tab }) {
  return <p className="text-xs text-slate-500">↳ {TAB_CAPTIONS[tab]}</p>;
}

function Tabs({ tab, onChange }: { tab: Tab; onChange: (t: Tab) => void }) {
  return (
    <div
      role="tablist"
      aria-label="goldens tab"
      className="inline-flex rounded-md border border-slate-200 bg-white p-1"
    >
      {TABS.map((t) => (
        <button
          key={t.id}
          type="button"
          role="tab"
          aria-selected={tab === t.id}
          aria-label={t.label}
          onClick={() => onChange(t.id)}
          className={`px-3 py-1 text-sm font-medium rounded ${
            tab === t.id
              ? "bg-blue-100 text-blue-900"
              : "text-slate-600 hover:bg-slate-100"
          }`}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}

// --- QA editor --------------------------------------------------------

function blankQA(index: number): GoldenQA {
  return {
    id: `qa-${String(index + 1).padStart(4, "0")}`,
    question: "",
    answer_texts: [],
    answer_chunk_ids: [],
    difficulty: "easy",
    tags: [],
    source: "curated",
    notes: null,
  };
}

function QaEditor({
  dataset,
  entries,
  setEntries,
}: {
  dataset: Dataset;
  entries: GoldenQA[];
  setEntries: Dispatch<SetStateAction<GoldenQA[]>>;
}) {
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [n, setN] = useState(10);

  function updateAt(i: number, patch: Partial<GoldenQA>) {
    setEntries((prev) =>
      prev.map((e, idx) => (idx === i ? { ...e, ...patch } : e)),
    );
  }

  function addEntry() {
    setEntries((prev) => [...prev, blankQA(prev.length)]);
  }

  function deleteAt(i: number) {
    setEntries((prev) => prev.filter((_, idx) => idx !== i));
  }

  async function save() {
    setBusy(true);
    setError(null);
    setSavedMsg(null);
    try {
      const saved = await api.putQaGoldens(dataset.id, entries);
      setEntries(saved);
      setSavedMsg(`Saved ${saved.length} entries.`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function synthesize() {
    setBusy(true);
    setError(null);
    setSavedMsg(null);
    try {
      await api.synthesizeQaGoldens(dataset.id, n);
      setEntries(await api.listQaGoldens(dataset.id));
      setSavedMsg(`Generated ${n} synthetic questions.`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>QA goldens</CardTitle>
        <TabCaption tab="qa" />
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex items-end gap-3 rounded border border-slate-200 bg-slate-50 p-3">
          <div>
            <label
              htmlFor="synth-n"
              className="block text-xs font-semibold uppercase text-slate-500"
            >
              Synthesize n
            </label>
            <Input
              id="synth-n"
              aria-label="synthesize n"
              type="number"
              min={1}
              value={n}
              onChange={(e) => setN(Math.max(1, Number(e.target.value) || 1))}
              className="mt-1 w-24"
            />
          </div>
          <Button onClick={synthesize} disabled={busy}>
            {busy ? "Generating…" : "Generate synthetic QA"}
          </Button>
          <p className="text-xs text-slate-500">
            Parses the dataset's corpus, samples chunks, and appends one
            question per chunk to the on-disk goldens file.
          </p>
        </div>

        {error && <p className="text-sm text-red-600">{error}</p>}
        {savedMsg && <p className="text-sm text-emerald-700">{savedMsg}</p>}

        <div className="space-y-3">
          {entries.map((e, i) => (
            <div
              key={i}
              role="group"
              aria-label={`qa entry ${i + 1}`}
              className="space-y-2 rounded border border-slate-200 p-3"
            >
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    ID
                  </label>
                  <Input
                    value={e.id}
                    onChange={(ev) => updateAt(i, { id: ev.target.value })}
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Difficulty
                  </label>
                  <select
                    value={e.difficulty}
                    onChange={(ev) =>
                      updateAt(i, {
                        difficulty: ev.target.value as GoldenQADifficulty,
                      })
                    }
                    className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                  >
                    {DIFFICULTIES.map((d) => (
                      <option key={d} value={d}>
                        {d}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Question
                </label>
                <Input
                  value={e.question}
                  onChange={(ev) =>
                    updateAt(i, { question: ev.target.value })
                  }
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Answer chunk ids (comma-separated)
                  </label>
                  <Input
                    value={e.answer_chunk_ids.join(",")}
                    onChange={(ev) =>
                      updateAt(i, {
                        answer_chunk_ids: parseCsv(ev.target.value),
                      })
                    }
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Tags (comma-separated)
                  </label>
                  <Input
                    value={e.tags.join(",")}
                    onChange={(ev) =>
                      updateAt(i, { tags: parseCsv(ev.target.value) })
                    }
                  />
                </div>
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Answer text (one per line)
                </label>
                <textarea
                  value={e.answer_texts.join("\n")}
                  onChange={(ev) =>
                    updateAt(i, {
                      answer_texts: ev.target.value
                        .split("\n")
                        .map((s) => s.trim())
                        .filter(Boolean),
                    })
                  }
                  rows={2}
                  className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Source
                  </label>
                  <select
                    value={e.source}
                    onChange={(ev) =>
                      updateAt(i, {
                        source: ev.target.value as GoldenQASource,
                      })
                    }
                    className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                  >
                    {SOURCES.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Notes
                  </label>
                  <Input
                    value={e.notes ?? ""}
                    onChange={(ev) =>
                      updateAt(i, { notes: ev.target.value || null })
                    }
                  />
                </div>
              </div>
              <div className="flex justify-end">
                <Button
                  aria-label={`delete qa entry ${i + 1}`}
                  onClick={() => deleteAt(i)}
                >
                  Delete
                </Button>
              </div>
            </div>
          ))}
        </div>

        <div className="flex gap-2">
          <Button aria-label="add qa entry" onClick={addEntry} disabled={busy}>
            Add entry
          </Button>
          <Button
            aria-label="save qa goldens"
            onClick={save}
            disabled={busy}
          >
            {busy ? "Saving…" : "Save"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

// --- Connections editor ----------------------------------------------

function blankConnection(index: number): GoldenConnection {
  return {
    id: `conn-${String(index + 1).padStart(3, "0")}`,
    idea_a: "",
    idea_b: "",
    expected_links: [],
    notes: null,
  };
}

function ConnectionsEditor({
  dataset,
  entries,
  setEntries,
}: {
  dataset: Dataset;
  entries: GoldenConnection[];
  setEntries: Dispatch<SetStateAction<GoldenConnection[]>>;
}) {
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  function updateAt(i: number, patch: Partial<GoldenConnection>) {
    setEntries((prev) =>
      prev.map((e, idx) => (idx === i ? { ...e, ...patch } : e)),
    );
  }

  function addEntry() {
    setEntries((prev) => [...prev, blankConnection(prev.length)]);
  }

  function deleteAt(i: number) {
    setEntries((prev) => prev.filter((_, idx) => idx !== i));
  }

  function addLink(i: number) {
    setEntries((prev) =>
      prev.map((e, idx) =>
        idx === i
          ? {
              ...e,
              expected_links: [
                ...e.expected_links,
                { claim_summary: "", expected_chunk_ids: [] },
              ],
            }
          : e,
      ),
    );
  }

  function updateLink(i: number, j: number, patch: Partial<GoldenLink>) {
    setEntries((prev) =>
      prev.map((e, idx) =>
        idx === i
          ? {
              ...e,
              expected_links: e.expected_links.map((l, lj) =>
                lj === j ? { ...l, ...patch } : l,
              ),
            }
          : e,
      ),
    );
  }

  function deleteLink(i: number, j: number) {
    setEntries((prev) =>
      prev.map((e, idx) =>
        idx === i
          ? {
              ...e,
              expected_links: e.expected_links.filter((_, lj) => lj !== j),
            }
          : e,
      ),
    );
  }

  async function save() {
    setBusy(true);
    setError(null);
    setSavedMsg(null);
    try {
      const saved = await api.putConnectionGoldens(dataset.id, entries);
      setEntries(saved);
      setSavedMsg(`Saved ${saved.length} entries.`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Connection goldens</CardTitle>
        <TabCaption tab="connections" />
      </CardHeader>
      <CardContent className="space-y-4">
        {error && <p className="text-sm text-red-600">{error}</p>}
        {savedMsg && <p className="text-sm text-emerald-700">{savedMsg}</p>}

        <div className="space-y-3">
          {entries.map((e, i) => (
            <div
              key={i}
              role="group"
              aria-label={`connection entry ${i + 1}`}
              className="space-y-2 rounded border border-slate-200 p-3"
            >
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    ID
                  </label>
                  <Input
                    value={e.id}
                    onChange={(ev) => updateAt(i, { id: ev.target.value })}
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Idea A
                  </label>
                  <Input
                    value={e.idea_a}
                    onChange={(ev) => updateAt(i, { idea_a: ev.target.value })}
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Idea B
                  </label>
                  <Input
                    value={e.idea_b}
                    onChange={(ev) => updateAt(i, { idea_b: ev.target.value })}
                  />
                </div>
              </div>
              <div className="space-y-2">
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Expected links
                </label>
                {e.expected_links.map((link, j) => (
                  <div
                    key={j}
                    className="grid grid-cols-[1fr_1fr_auto] gap-2 rounded border border-slate-100 bg-slate-50 p-2"
                  >
                    <Input
                      aria-label={`link ${j + 1} summary`}
                      value={link.claim_summary}
                      onChange={(ev) =>
                        updateLink(i, j, { claim_summary: ev.target.value })
                      }
                    />
                    <Input
                      aria-label={`link ${j + 1} chunk ids`}
                      placeholder="chunk ids (comma-separated)"
                      value={link.expected_chunk_ids.join(",")}
                      onChange={(ev) =>
                        updateLink(i, j, {
                          expected_chunk_ids: parseCsv(ev.target.value),
                        })
                      }
                    />
                    <Button
                      aria-label={`delete link ${j + 1}`}
                      onClick={() => deleteLink(i, j)}
                    >
                      ×
                    </Button>
                  </div>
                ))}
                <Button
                  aria-label={`add link to connection ${i + 1}`}
                  onClick={() => addLink(i)}
                >
                  Add link
                </Button>
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Notes
                </label>
                <Input
                  value={e.notes ?? ""}
                  onChange={(ev) =>
                    updateAt(i, { notes: ev.target.value || null })
                  }
                />
              </div>
              <div className="flex justify-end">
                <Button
                  aria-label={`delete connection entry ${i + 1}`}
                  onClick={() => deleteAt(i)}
                >
                  Delete
                </Button>
              </div>
            </div>
          ))}
        </div>
        <div className="flex gap-2">
          <Button
            aria-label="add connection entry"
            onClick={addEntry}
            disabled={busy}
          >
            Add entry
          </Button>
          <Button
            aria-label="save connections goldens"
            onClick={save}
            disabled={busy}
          >
            {busy ? "Saving…" : "Save"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

// --- Claims editor ---------------------------------------------------

function blankClaim(index: number): GoldenClaim {
  return {
    id: `claim-${String(index + 1).padStart(3, "0")}`,
    claim: "",
    expected_stance: "no_evidence",
    expected_evidence: [],
    notes: null,
  };
}

function ClaimsEditor({
  dataset,
  entries,
  setEntries,
}: {
  dataset: Dataset;
  entries: GoldenClaim[];
  setEntries: Dispatch<SetStateAction<GoldenClaim[]>>;
}) {
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  function updateAt(i: number, patch: Partial<GoldenClaim>) {
    setEntries((prev) =>
      prev.map((e, idx) => (idx === i ? { ...e, ...patch } : e)),
    );
  }

  function addEntry() {
    setEntries((prev) => [...prev, blankClaim(prev.length)]);
  }

  function deleteAt(i: number) {
    setEntries((prev) => prev.filter((_, idx) => idx !== i));
  }

  function addEvidence(i: number) {
    setEntries((prev) =>
      prev.map((e, idx) =>
        idx === i
          ? {
              ...e,
              expected_evidence: [
                ...e.expected_evidence,
                { chunk_id: "", label: "support" as ClaimEvidenceLabel },
              ],
            }
          : e,
      ),
    );
  }

  function updateEvidence(
    i: number,
    j: number,
    patch: Partial<{ chunk_id: string; label: ClaimEvidenceLabel }>,
  ) {
    setEntries((prev) =>
      prev.map((e, idx) =>
        idx === i
          ? {
              ...e,
              expected_evidence: e.expected_evidence.map((ev, lj) =>
                lj === j ? { ...ev, ...patch } : ev,
              ),
            }
          : e,
      ),
    );
  }

  function deleteEvidence(i: number, j: number) {
    setEntries((prev) =>
      prev.map((e, idx) =>
        idx === i
          ? {
              ...e,
              expected_evidence: e.expected_evidence.filter(
                (_, lj) => lj !== j,
              ),
            }
          : e,
      ),
    );
  }

  async function save() {
    setBusy(true);
    setError(null);
    setSavedMsg(null);
    try {
      const saved = await api.putClaimGoldens(dataset.id, entries);
      setEntries(saved);
      setSavedMsg(`Saved ${saved.length} entries.`);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Claim goldens</CardTitle>
        <TabCaption tab="claims" />
      </CardHeader>
      <CardContent className="space-y-4">
        {error && <p className="text-sm text-red-600">{error}</p>}
        {savedMsg && <p className="text-sm text-emerald-700">{savedMsg}</p>}

        <div className="space-y-3">
          {entries.map((e, i) => (
            <div
              key={i}
              role="group"
              aria-label={`claim entry ${i + 1}`}
              className="space-y-2 rounded border border-slate-200 p-3"
            >
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    ID
                  </label>
                  <Input
                    value={e.id}
                    onChange={(ev) => updateAt(i, { id: ev.target.value })}
                  />
                </div>
                <div className="col-span-2">
                  <label className="block text-xs font-semibold uppercase text-slate-500">
                    Expected stance
                  </label>
                  <select
                    value={e.expected_stance}
                    onChange={(ev) =>
                      updateAt(i, {
                        expected_stance: ev.target.value as GoldenStance,
                      })
                    }
                    className="mt-1 w-full rounded border border-slate-200 p-2 text-sm"
                  >
                    {STANCES.map((s) => (
                      <option key={s} value={s}>
                        {s}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Claim
                </label>
                <Input
                  value={e.claim}
                  onChange={(ev) => updateAt(i, { claim: ev.target.value })}
                />
              </div>
              <div className="space-y-2">
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Expected evidence
                </label>
                {e.expected_evidence.map((ev, j) => (
                  <div
                    key={j}
                    className="grid grid-cols-[1fr_1fr_auto] gap-2 rounded border border-slate-100 bg-slate-50 p-2"
                  >
                    <Input
                      aria-label={`evidence ${j + 1} chunk id`}
                      value={ev.chunk_id}
                      onChange={(e2) =>
                        updateEvidence(i, j, { chunk_id: e2.target.value })
                      }
                    />
                    <select
                      aria-label={`evidence ${j + 1} label`}
                      value={ev.label}
                      onChange={(e2) =>
                        updateEvidence(i, j, {
                          label: e2.target.value as ClaimEvidenceLabel,
                        })
                      }
                      className="rounded border border-slate-200 p-2 text-sm"
                    >
                      {EVIDENCE_LABELS.map((l) => (
                        <option key={l} value={l}>
                          {l}
                        </option>
                      ))}
                    </select>
                    <Button
                      aria-label={`delete evidence ${j + 1}`}
                      onClick={() => deleteEvidence(i, j)}
                    >
                      ×
                    </Button>
                  </div>
                ))}
                <Button
                  aria-label={`add evidence to claim ${i + 1}`}
                  onClick={() => addEvidence(i)}
                >
                  Add evidence
                </Button>
              </div>
              <div>
                <label className="block text-xs font-semibold uppercase text-slate-500">
                  Notes
                </label>
                <Input
                  value={e.notes ?? ""}
                  onChange={(ev) =>
                    updateAt(i, { notes: ev.target.value || null })
                  }
                />
              </div>
              <div className="flex justify-end">
                <Button
                  aria-label={`delete claim entry ${i + 1}`}
                  onClick={() => deleteAt(i)}
                >
                  Delete
                </Button>
              </div>
            </div>
          ))}
        </div>
        <div className="flex gap-2">
          <Button
            aria-label="add claim entry"
            onClick={addEntry}
            disabled={busy}
          >
            Add entry
          </Button>
          <Button
            aria-label="save claims goldens"
            onClick={save}
            disabled={busy}
          >
            {busy ? "Saving…" : "Save"}
          </Button>
        </div>
      </CardContent>
    </Card>
  );
}

// --- Run eval form --------------------------------------------------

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

  const doneIngestions = useMemo(
    () => ingestions.filter((r) => r.status === "done"),
    [ingestions],
  );
  const selectedIngestion = useMemo(
    () => doneIngestions.find((r) => r.id === ingestionId) ?? null,
    [doneIngestions, ingestionId],
  );

  // Pick the latest done ingestion once it's available — the parent's
  // fetch may arrive after this component mounts.
  useEffect(() => {
    if (ingestionId !== null) return;
    if (doneIngestions.length === 0) return;
    setIngestionId(doneIngestions[doneIngestions.length - 1].id);
  }, [doneIngestions, ingestionId]);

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
    <>
      <Card>
        <CardHeader>
          <CardTitle>Run QA eval</CardTitle>
          <TabCaption tab="run" />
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

function parseCsv(s: string): string[] {
  return s
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
}
