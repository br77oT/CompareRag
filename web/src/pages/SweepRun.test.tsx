import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";
import { vi, beforeEach, afterEach, describe, it, expect } from "vitest";
import { SweepRun } from "./SweepRun";
import {
  api,
  type QueryCell,
  type SweepEvent,
  type SweepRow,
} from "@/lib/api";

const sweepFixture: SweepRow = {
  id: 42,
  dataset_id: 7,
  status: "queued",
  estimate_runtime_ms: 5000,
  estimate_cost_usd: 0,
  axes: {
    parsers: ["docling"],
    chunkers: ["structure:{}"],
    embedders: ["bge:BAAI/bge-small-en-v1.5"],
    vector_stores: ["local_qdrant"],
    retrievers: ["dense", "bm25"],
    generators: ["ollama:qwen2.5:7b-instruct"],
  },
  created_at: 1,
  started_at: null,
  completed_at: null,
  judge: null,
};

function cellFixture(overrides: Partial<QueryCell> = {}): QueryCell {
  return {
    id: 1,
    sweep_id: 42,
    parser: "docling",
    chunker: "structure:{}",
    embedder: "bge:BAAI/bge-small-en-v1.5",
    vector_store: "local_qdrant",
    retriever: "dense",
    generator: "ollama:qwen2.5:7b-instruct",
    content_hash: "abc",
    status: "queued",
    created_at: 1,
    started_at: null,
    completed_at: null,
    error_class: null,
    error_message: null,
    result_summary: null,
    ...overrides,
  };
}

// Replace EventSource with a controllable fake so the tests can push
// SSE events synchronously without spinning a real server.
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: Event) => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  push(event: SweepEvent) {
    if (this.onmessage && !this.closed) {
      this.onmessage(new MessageEvent("message", { data: JSON.stringify(event) }));
    }
  }

  close() {
    this.closed = true;
  }
}

describe("SweepRun page", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    (globalThis as unknown as { EventSource: typeof EventSource }).EventSource =
      FakeEventSource as unknown as typeof EventSource;
    vi.spyOn(api, "getSweep").mockResolvedValue(sweepFixture);
    vi.spyOn(api, "listSweepCells").mockResolvedValue([
      cellFixture({ id: 1, retriever: "dense" }),
      cellFixture({ id: 2, retriever: "bm25" }),
    ]);
    vi.spyOn(api, "runSweep").mockResolvedValue({
      sweep_id: 42,
      status: "done",
    });
    vi.spyOn(api, "cancelSweep").mockResolvedValue({
      sweep_id: 42,
      status: "cancelling",
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the heading + the sweep id + every queued cell", async () => {
    render(<SweepRun sweepId={42} onBack={() => {}} />);
    expect(
      await screen.findByRole("heading", { level: 1, name: /sweep run/i }),
    ).toBeInTheDocument();
    expect(screen.getByText(/#42/)).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getAllByTestId(/^cell-row-/)).toHaveLength(2);
    });
  });

  it("shows the Run button when the sweep is queued and dispatches runSweep", async () => {
    render(<SweepRun sweepId={42} onBack={() => {}} />);
    const runBtn = await screen.findByRole("button", { name: /^run$/i });
    fireEvent.click(runBtn);
    await waitFor(() => expect(api.runSweep).toHaveBeenCalledWith(42));
  });

  it("subscribes to SSE and updates each cell's status as events arrive", async () => {
    render(<SweepRun sweepId={42} onBack={() => {}} />);
    await waitFor(() => {
      expect(FakeEventSource.instances).toHaveLength(1);
    });

    const es = FakeEventSource.instances[0];
    act(() => {
      es.push({
        type: "cell_started",
        cell_id: 1,
        approach: {
          parser: "docling",
          chunker: "structure:{}",
          embedder: "bge:BAAI/bge-small-en-v1.5",
          vector_store: "local_qdrant",
          retriever: "dense",
          generator: "ollama:qwen2.5:7b-instruct",
        },
        started_at: 1,
      });
    });
    expect(await screen.findByTestId("cell-row-1")).toHaveTextContent(/running/i);

    act(() => {
      es.push({
        type: "cell_done",
        cell_id: 1,
        result_summary: {
          qa_score: 0.85,
          connection_score: null,
          claim_score: null,
          total_latency_ms: 12.5,
          cost_usd: 0.0,
        },
        completed_at: 2,
      });
    });
    expect(await screen.findByTestId("cell-row-1")).toHaveTextContent(/done/i);
    // The qa_score lands in the row's summary area.
    expect(screen.getByTestId("cell-row-1")).toHaveTextContent("0.85");
  });

  it("renders cell-failed events with the error message", async () => {
    render(<SweepRun sweepId={42} onBack={() => {}} />);
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0];
    act(() => {
      es.push({
        type: "cell_failed",
        cell_id: 2,
        error_class: "ValueError",
        error_message: "no goldens",
        completed_at: 1,
      });
    });
    const row = await screen.findByTestId("cell-row-2");
    expect(row).toHaveTextContent(/failed/i);
    expect(row).toHaveTextContent(/no goldens/);
  });

  it("closes the SSE stream on sweep_done", async () => {
    render(<SweepRun sweepId={42} onBack={() => {}} />);
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0];
    act(() => {
      es.push({
        type: "sweep_done",
        sweep_id: 42,
        total_cells: 2,
        succeeded: 2,
        failed: 0,
        cancelled: 0,
        total_runtime_ms: 100,
        total_cost_usd: 0,
      });
    });
    await waitFor(() => expect(es.closed).toBe(true));
    // Headline summary surfaces the succeeded / failed counts.
    expect(screen.getByTestId("sweep-summary")).toHaveTextContent(/2.*succeeded/i);
  });

  it("dispatches cancelSweep when the Cancel button is clicked", async () => {
    vi.spyOn(api, "getSweep").mockResolvedValue({
      ...sweepFixture,
      status: "running",
    });
    render(<SweepRun sweepId={42} onBack={() => {}} />);
    const cancelBtn = await screen.findByRole("button", { name: /cancel/i });
    fireEvent.click(cancelBtn);
    await waitFor(() => expect(api.cancelSweep).toHaveBeenCalledWith(42));
  });
});
