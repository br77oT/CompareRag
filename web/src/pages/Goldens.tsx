import { useEffect, useMemo, useState } from "react";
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

type Props = {
  dataset: Dataset;
};

type Tab = "qa" | "connections" | "claims" | "run";

const TABS: { id: Tab; label: string }[] = [
  { id: "qa", label: "QA" },
  { id: "connections", label: "Connections" },
  { id: "claims", label: "Claims" },
  { id: "run", label: "Run eval" },
];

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
export function Goldens({ dataset }: Props) {
  const [tab, setTab] = useState<Tab>("qa");
  return (
    <div className="mx-auto max-w-4xl space-y-6 p-6">
      <h1 className="text-2xl font-bold">Goldens</h1>
      <p className="text-sm text-slate-500">
        Dataset: <span className="font-mono">{dataset.name}</span>
      </p>

      <Tabs tab={tab} onChange={setTab} />

      {tab === "qa" && <QaEditor dataset={dataset} />}
      {tab === "connections" && <ConnectionsEditor dataset={dataset} />}
      {tab === "claims" && <ClaimsEditor dataset={dataset} />}
      {tab === "run" && <RunEvalForm dataset={dataset} />}
    </div>
  );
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

function QaEditor({ dataset }: { dataset: Dataset }) {
  const [entries, setEntries] = useState<GoldenQA[]>([]);
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [n, setN] = useState(10);

  async function refresh() {
    try {
      setEntries(await api.listQaGoldens(dataset.id));
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  useEffect(() => {
    void refresh();
  }, [dataset.id]);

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
      await refresh();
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

function ConnectionsEditor({ dataset }: { dataset: Dataset }) {
  const [entries, setEntries] = useState<GoldenConnection[]>([]);
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        setEntries(await api.listConnectionGoldens(dataset.id));
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [dataset.id]);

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

function ClaimsEditor({ dataset }: { dataset: Dataset }) {
  const [entries, setEntries] = useState<GoldenClaim[]>([]);
  const [busy, setBusy] = useState(false);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        setEntries(await api.listClaimGoldens(dataset.id));
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [dataset.id]);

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

// --- Run eval form (unchanged from slice 09) ------------------------

function RunEvalForm({ dataset }: { dataset: Dataset }) {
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
    <>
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
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}

function parseCsv(s: string): string[] {
  return s
    .split(",")
    .map((t) => t.trim())
    .filter(Boolean);
}
