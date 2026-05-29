import { useEffect, useMemo, useState } from "react";
import {
  api,
  RETRIEVERS,
  type ChunkerEntry,
  type Dataset,
  type EmbedderEntry,
  type GeneratorEntry,
  type SweepAxes,
  type SweepPlan,
  type SweepRow,
  type VectorStoreEntry,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { PageHeader } from "@/components/PageHeader";
import { Term } from "@/components/Term";

type Props = {
  dataset: Dataset;
  onSweepCreated: (sweep: SweepRow) => void;
};

const PARSERS = [{ id: "docling", label: "Docling (default)" }];

// Demo preset: hardcoded axis picks engineered to surface the largest
// possible spread on the Leaderboard, so a viewer can immediately see
// the tool ranks meaningfully different approaches. Each list is
// filtered against ``available`` at apply-time — missing API keys or
// uninstalled models silently fall back to whatever is available.
//
// Picks are paired for contrast on the axes that drive most variance:
// chunker (small structure vs. layout-blind fixed), embedder (local
// 384-d bge vs. cloud large), retriever (plain dense vs. hybrid +
// rerank), generator (smallest local vs. strongest cloud).
const DEMO_PRESET = {
  parsers: ["docling"],
  chunkers: [
    'structure:{"target_tokens":256}',
    'fixed:{"size":512,"overlap":64}',
  ],
  // Listed in rough order of expected quality. The applier picks the
  // first-available bge + the first-available cloud entry to keep the
  // sweep cell count modest (2 embedders × ... is plenty).
  embedders: [
    "bge:BAAI/bge-small-en-v1.5",
    "openai:text-embedding-3-large",
    "openai:text-embedding-3-small",
    "cohere:embed-english-v3.0",
  ],
  vector_stores: ["local_qdrant"],
  retrievers: ["dense", "hybrid_rerank"],
  // Smallest local + strongest cloud, in priority order. The applier
  // takes the first available of each family.
  generators_small: [
    "ollama:qwen2.5:1.5b",
    "ollama:llama3.2:3b",
    "ollama:qwen2.5:3b",
    "ollama:qwen2.5:7b-instruct",
  ],
  generators_large: [
    "anthropic:claude-sonnet-4-6",
    "anthropic:claude-3-5-sonnet-20241022",
    "openai:gpt-4o",
    "anthropic:claude-3-5-haiku-20241022",
  ],
};

// Slice 12: New Sweep page.
//
// The operator multi-selects axis values, clicks Plan, and gets back
// an estimate (total cells, unique ingestions, cached vs new, runtime,
// cost) before confirming. Confirm-and-run persists the Sweep + its
// QueryCells in queued state; slice 13's executor will drive them
// through running/done/failed/cancelled and the SSE worker will push
// per-cell events into the Sweep Run page.
//
// Lists for each axis are fetched from the existing registry endpoints
// so the operator can only pick configs the API actually supports.
// Parsers stay hard-coded (only "docling" today) and retrievers come
// from the static RETRIEVERS constant since those aren't a dropdown
// endpoint.
export function Sweep({ dataset, onSweepCreated }: Props) {
  const [parsers, setParsers] = useState<string[]>(["docling"]);
  const [chunkerOptions, setChunkerOptions] = useState<ChunkerEntry[]>([]);
  const [chunkers, setChunkers] = useState<string[]>([]);
  const [embedderOptions, setEmbedderOptions] = useState<EmbedderEntry[]>([]);
  const [embedders, setEmbedders] = useState<string[]>([]);
  const [vectorStoreOptions, setVectorStoreOptions] = useState<
    VectorStoreEntry[]
  >([]);
  const [vectorStores, setVectorStores] = useState<string[]>([]);
  const [retrievers, setRetrievers] = useState<string[]>([]);
  const [generatorOptions, setGeneratorOptions] = useState<GeneratorEntry[]>(
    [],
  );
  const [generators, setGenerators] = useState<string[]>([]);
  // Slice 22: judge override. Empty string ("") means "default judge"
  // and round-trips to the API as ``null``.
  const [judge, setJudge] = useState<string>("");

  const [plan, setPlan] = useState<SweepPlan | null>(null);
  const [planning, setPlanning] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<SweepRow | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const opts = await api.listEmbedders();
        setEmbedderOptions(opts);
        const first = opts.find((o) => o.available);
        if (first) setEmbedders([first.id]);
      } catch {
        setEmbedderOptions([]);
      }
    })();
    void (async () => {
      try {
        const opts = await api.listChunkers();
        setChunkerOptions(opts);
        const first = opts.find((o) => o.available);
        if (first) setChunkers([first.id]);
      } catch {
        setChunkerOptions([]);
      }
    })();
    void (async () => {
      try {
        const opts = await api.listVectorStores();
        setVectorStoreOptions(opts);
        const first = opts.find((o) => o.available);
        if (first) setVectorStores([first.id]);
      } catch {
        setVectorStoreOptions([]);
      }
    })();
    void (async () => {
      try {
        const opts = await api.listGenerators();
        setGeneratorOptions(opts);
        const first = opts.find((o) => o.available);
        if (first) setGenerators([first.id]);
      } catch {
        setGeneratorOptions([]);
      }
    })();
  }, []);

  const axes: SweepAxes = useMemo(
    () => ({
      parsers,
      chunkers,
      embedders,
      vector_stores: vectorStores,
      retrievers,
      generators,
    }),
    [parsers, chunkers, embedders, vectorStores, retrievers, generators],
  );

  const planEnabled =
    parsers.length > 0 &&
    chunkers.length > 0 &&
    embedders.length > 0 &&
    vectorStores.length > 0 &&
    retrievers.length > 0 &&
    generators.length > 0;

  // Empty-string -> null so the API call always sends a real null when
  // the operator hasn't picked anything. The eval endpoint reads null
  // as "use DEFAULT_JUDGE_ID".
  const judgeForApi: string | null = judge === "" ? null : judge;

  function applyDemoPreset() {
    setParsers([...DEMO_PRESET.parsers]);
    setChunkers(
      DEMO_PRESET.chunkers.filter((id) =>
        chunkerOptions.some((o) => o.id === id && o.available),
      ),
    );
    // Pick at most one bge and one cloud entry from the preset list.
    const availableEmbedders = DEMO_PRESET.embedders.filter((id) =>
      embedderOptions.some((o) => o.id === id && o.available),
    );
    const firstBge = availableEmbedders.find((id) => id.startsWith("bge:"));
    const firstCloud = availableEmbedders.find(
      (id) => !id.startsWith("bge:"),
    );
    setEmbedders(
      [firstBge, firstCloud].filter((id): id is string => Boolean(id)),
    );
    setVectorStores(
      DEMO_PRESET.vector_stores.filter((id) =>
        vectorStoreOptions.some((o) => o.id === id && o.available),
      ),
    );
    setRetrievers([...DEMO_PRESET.retrievers]);
    const firstSmallGen = DEMO_PRESET.generators_small.find((id) =>
      generatorOptions.some((o) => o.id === id && o.available),
    );
    const firstLargeGen = DEMO_PRESET.generators_large.find((id) =>
      generatorOptions.some((o) => o.id === id && o.available),
    );
    setGenerators(
      [firstSmallGen, firstLargeGen].filter((id): id is string => Boolean(id)),
    );
    // Clear any prior plan so the operator re-clicks Plan with the new
    // selection. Otherwise the estimate panel below would still show
    // the pre-preset numbers and look stale.
    setPlan(null);
    setError(null);
  }

  async function handlePlan() {
    if (!planEnabled) return;
    setPlanning(true);
    setError(null);
    try {
      setPlan(await api.planSweep(dataset.id, axes, judgeForApi));
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
      setPlan(null);
    } finally {
      setPlanning(false);
    }
  }

  async function handleConfirm() {
    if (!plan) return;
    setConfirming(true);
    setError(null);
    try {
      const sweep = await api.createSweep(dataset.id, plan.axes, judgeForApi);
      setCreated(sweep);
      onSweepCreated(sweep);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setConfirming(false);
    }
  }

  return (
    <div className="space-y-6 p-6">
      <PageHeader
        title="Sweep"
        description="Sweep runs one eval per combination across a cross-product of axes you pick (parser × chunker × embedder × vector store × retriever × generator), so you get a whole leaderboard's worth of rows from one click instead of running evals one at a time. The name comes from ML — Weights & Biases popularised “sweeps” for grid searches over hyperparameters — and from physics before that, where a “parameter sweep” means varying one knob across its range. Same idea, applied to RAG-pipeline axes."
        plainEnglish={
          <>
            A{" "}
            <Term define="A batch run that benchmarks many pipeline settings at once. You pick options for each step of the pipeline; the app multiplies them together to produce one row per combination on the Leaderboard.">
              sweep
            </Term>{" "}
            tries many combinations of settings at once. You tick boxes for
            each step of the pipeline; the app multiplies them together (so
            2 chunkers × 3 embedders × 4 search methods = 24 runs — this is
            the{" "}
            <Term define="Every selection in one axis paired with every selection in every other axis. Picking 2 + 3 + 4 options across three axes produces 2 × 3 × 4 = 24 combinations.">
              cross-product
            </Term>
            ) and tells you roughly how long it'll take and how much it'll
            cost before you commit. Once you confirm, every combination's
            score lands on the Leaderboard so you can compare them
            head-to-head.
          </>
        }
      />

      <Card>
        <CardHeader>
          <CardTitle>Axes</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
            <AxisGroup
              title="Parser"
              namePrefix="parser"
              options={PARSERS.map((p) => ({
                id: p.id,
                label: p.label,
                disabled: false,
              }))}
              selected={parsers}
              onChange={setParsers}
            />
            <AxisGroup
              title="Chunker"
              namePrefix="chunker"
              options={chunkerOptions.map((c) => ({
                id: c.id,
                label: c.label,
                disabled: !c.available,
                reason: c.reason,
              }))}
              selected={chunkers}
              onChange={setChunkers}
            />
            <AxisGroup
              title="Embedder"
              namePrefix="embedder"
              options={embedderOptions.map((e) => ({
                id: e.id,
                label: e.label,
                disabled: !e.available,
                reason: e.reason,
              }))}
              selected={embedders}
              onChange={setEmbedders}
            />
            <AxisGroup
              title="Vector store"
              namePrefix="vector_store"
              options={vectorStoreOptions.map((v) => ({
                id: v.id,
                label: v.label,
                disabled: !v.available,
                reason: v.reason,
              }))}
              selected={vectorStores}
              onChange={setVectorStores}
            />
            <AxisGroup
              title="Retriever"
              namePrefix="retriever"
              options={RETRIEVERS.map((r) => ({
                id: r.id,
                label: r.label,
                disabled: false,
              }))}
              selected={retrievers}
              onChange={setRetrievers}
            />
            <AxisGroup
              title="Generator"
              namePrefix="generator"
              options={generatorOptions.map((g) => ({
                id: g.id,
                label: g.label,
                disabled: !g.available,
                reason: g.reason,
              }))}
              selected={generators}
              onChange={setGenerators}
            />
          </div>
          <div className="mt-6 space-y-4">
            <fieldset className="space-y-1">
              <legend className="text-xs font-semibold uppercase text-slate-500">
                Judge
              </legend>
              <label className="flex items-center gap-2 text-sm">
                <span className="sr-only">Judge</span>
                <select
                  aria-label="Judge"
                  className="rounded border border-slate-300 bg-white px-2 py-1 font-mono text-sm"
                  value={judge}
                  onChange={(e) => setJudge(e.target.value)}
                >
                  <option value="">Default judge</option>
                  {generatorOptions.map((g) => (
                    <option key={g.id} value={g.id} disabled={!g.available}>
                      {g.label}
                      {g.available ? "" : ` — ${g.reason || "unavailable"}`}
                    </option>
                  ))}
                </select>
              </label>
              <p className="text-xs text-slate-500">
                Overrides the eval harness judge for every cell in this
                sweep. Leave on Default to use the API default.
              </p>
            </fieldset>
            <div className="flex flex-wrap items-center gap-3">
              <Button onClick={handlePlan} disabled={!planEnabled || planning}>
                {planning ? "Planning…" : "Plan"}
              </Button>
              <Button
                onClick={applyDemoPreset}
                aria-label="load demo preset"
                className="bg-white text-slate-700 border border-slate-300 hover:bg-slate-50"
              >
                Load demo preset
              </Button>
              {!planEnabled && (
                <p className="text-xs text-slate-500">
                  Pick at least one value per axis to plan a sweep.
                </p>
              )}
            </div>
            <p className="text-xs text-slate-500">
              <strong className="font-semibold text-slate-700">
                Demo preset:
              </strong>{" "}
              two chunkers (small structure-aware vs. layout-blind fixed),
              one local + one cloud embedder, two retrievers (plain dense
              vs. hybrid+rerank), one small + one large generator. Picked
              to surface visible spread on the Leaderboard; unavailable
              options are silently skipped.
            </p>
          </div>
        </CardContent>
      </Card>

      {error && (
        <Card>
          <CardContent>
            <p className="text-sm text-red-600">{error}</p>
          </CardContent>
        </Card>
      )}

      {plan && (
        <EstimatePanel
          plan={plan}
          confirming={confirming}
          onConfirm={handleConfirm}
        />
      )}

      {created && (
        <Card>
          <CardContent>
            <p className="text-sm text-emerald-700">
              Sweep #{created.id} queued with {plan?.total_cells ?? 0} cells.
              The Sweep Run page (#13) will show live progress when the
              executor lands.
            </p>
          </CardContent>
        </Card>
      )}

      <p className="text-xs text-slate-500">
        Why ingestions are listed: a different chunker, embedder, or vector
        store produces different chunks indexed in a different vector space,
        so each unique{" "}
        <span className="font-mono">
          (parser × chunker × embedder × vector store)
        </span>{" "}
        tuple has its own collection. Tuples you've already ingested are
        tagged <span className="text-emerald-700">cached</span> and reused
        as-is; new tuples have to be ingested first. Sweeping only over
        retriever / generator / judge keeps every cell cached.
      </p>
    </div>
  );
}

type AxisOption = {
  id: string;
  label: string;
  disabled: boolean;
  reason?: string;
};

function AxisGroup({
  title,
  namePrefix,
  options,
  selected,
  onChange,
}: {
  title: string;
  namePrefix: string;
  options: AxisOption[];
  selected: string[];
  onChange: (next: string[]) => void;
}) {
  function toggle(id: string) {
    if (selected.includes(id)) {
      onChange(selected.filter((s) => s !== id));
    } else {
      onChange([...selected, id]);
    }
  }
  return (
    <fieldset className="space-y-2">
      <legend className="text-xs font-semibold uppercase text-slate-500">
        {title}
      </legend>
      {options.length === 0 ? (
        <p className="text-xs text-slate-400">No options available.</p>
      ) : (
        <ul className="space-y-1">
          {options.map((opt) => (
            <li key={opt.id}>
              <label
                className={`flex items-center gap-2 text-sm ${
                  opt.disabled ? "text-slate-400" : "text-slate-800"
                }`}
              >
                <input
                  type="checkbox"
                  aria-label={`${namePrefix}: ${opt.id}`}
                  checked={selected.includes(opt.id)}
                  disabled={opt.disabled}
                  onChange={() => toggle(opt.id)}
                />
                <span className="truncate font-mono">{opt.label}</span>
                {opt.disabled && opt.reason && (
                  <span className="text-xs text-amber-600">— {opt.reason}</span>
                )}
              </label>
            </li>
          ))}
        </ul>
      )}
    </fieldset>
  );
}

function EstimatePanel({
  plan,
  confirming,
  onConfirm,
}: {
  plan: SweepPlan;
  confirming: boolean;
  onConfirm: () => void;
}) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Estimate</CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <dl className="grid grid-cols-2 gap-3 text-sm md:grid-cols-4">
          <Stat
            label="Total cells"
            value={plan.total_cells}
            testId="estimate-total-cells"
          />
          <Stat
            label="Unique ingestions"
            value={plan.unique_ingestions_count}
            testId="estimate-unique-ingestions"
          />
          <Stat
            label="Cached"
            value={plan.cached_ingestions_count}
            testId="estimate-cached"
          />
          <Stat
            label="New"
            value={plan.new_ingestions_count}
            testId="estimate-new"
          />
          <Stat
            label="Runtime estimate"
            value={`${formatMs(plan.estimate_runtime_ms)}`}
            testId="estimate-runtime-ms"
          />
          <Stat
            label="Cost estimate"
            value={`$${plan.estimate_cost_usd.toFixed(4)}`}
            testId="estimate-cost-usd"
          />
        </dl>

        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase text-slate-500">
            Axis breakdown
          </h3>
          <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-3">
            {Object.entries(plan.axis_breakdown).map(([axis, values]) => (
              <div key={axis}>
                <p className="font-semibold text-slate-700">{axis}</p>
                <ul className="mt-1 space-y-0.5">
                  {Object.entries(values).map(([v, count]) => (
                    <li
                      key={v}
                      className="flex justify-between gap-2 text-slate-600"
                    >
                      <span className="truncate font-mono">{v}</span>
                      <span>{count}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>

        <div>
          <h3 className="mb-2 text-xs font-semibold uppercase text-slate-500">
            Ingestions ({plan.unique_ingestions_count})
          </h3>
          <ul className="space-y-1 text-xs">
            {plan.unique_ingestions.map((i) => (
              <li
                key={i.content_hash}
                className="flex items-center justify-between gap-3"
              >
                <span className="truncate font-mono text-slate-700">
                  {i.parser} · {i.chunker} · {i.embedder} · {i.vector_store}
                </span>
                <span
                  className={
                    i.cached
                      ? "text-emerald-700"
                      : "text-amber-700"
                  }
                >
                  {i.cached ? "cached" : "new"}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <Button onClick={onConfirm} disabled={confirming || plan.total_cells === 0}>
          {confirming ? "Queuing…" : "Confirm and run"}
        </Button>
      </CardContent>
    </Card>
  );
}

function Stat({
  label,
  value,
  testId,
}: {
  label: string;
  value: number | string;
  testId: string;
}) {
  return (
    <div className="rounded border border-slate-200 bg-slate-50 px-3 py-2">
      <dt className="text-xs uppercase text-slate-500">{label}</dt>
      <dd className="font-mono text-base text-slate-900" data-testid={testId}>
        {value}
      </dd>
    </div>
  );
}

function formatMs(ms: number): string {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = s / 60;
  if (m < 60) return `${m.toFixed(1)} min`;
  return `${(m / 60).toFixed(1)} h`;
}
