import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { Eval } from "./Eval";
import { api } from "@/lib/api";

const dataset = {
  id: 7,
  name: "ds-7",
  corpus_path: "/p",
  created_at: 0,
  embedder: "",
};

const doneIngestion = {
  id: 11,
  parser: "docling",
  chunker: "structure:{}",
  embedder: "bge:BAAI/bge-small-en-v1.5",
  vector_store: "local_qdrant",
  content_hash: "h",
  collection: "c",
  status: "done",
  timings: {},
  chunks_ingested: 5,
  created_at: 0,
};

// Same FakeEventSource shape as Goldens.test.tsx — pushed events flow
// through ``onmessage`` synchronously.
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  readyState = 1;
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  onmessage: ((e: MessageEvent) => void) | null = null;
  onerror: ((e: Event) => void) | null = null;

  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  push(event: unknown) {
    if (this.onmessage && this.readyState === FakeEventSource.OPEN) {
      this.onmessage(
        new MessageEvent("message", { data: JSON.stringify(event) }),
      );
    }
  }

  close() {
    this.readyState = FakeEventSource.CLOSED;
  }
}

function fakeResult(overrides: Partial<Record<string, unknown>> = {}) {
  return {
    id: 1,
    dataset_id: 7,
    dimension: "qa",
    parser: "docling",
    chunker: "structure:{}",
    embedder: "bge:BAAI/bge-small-en-v1.5",
    retriever: "dense",
    generator: "ollama:qwen2.5:7b-instruct",
    vector_store: "local_qdrant",
    sample_count: 5,
    recall_at_k: 0.8,
    mrr: 0.6,
    ndcg_at_k: 0.7,
    faithfulness: 0.9,
    answer_relevancy: 0.85,
    citation_accuracy: 0.75,
    stage_p50_ms: { generate: 100 },
    stage_p95_ms: { generate: 200 },
    total_cost_usd: 0.05,
    judge_model: "ollama:qwen2.5:14b-instruct",
    judge_bias_flag: true,
    sample_trace_id: null,
    created_at: 0,
    ...overrides,
  };
}

describe("Eval page", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    (globalThis as unknown as { EventSource: typeof EventSource }).EventSource =
      FakeEventSource as unknown as typeof EventSource;
    vi.spyOn(api, "listResults").mockResolvedValue([]);
    vi.spyOn(api, "listIngestions").mockResolvedValue([doneIngestion]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("streams /evals/run-stream progress and renders the final metrics", async () => {
    const startMock = vi
      .spyOn(api, "runEvalStream")
      .mockResolvedValue({ job_id: "eval-job-1", total: 2 });

    render(<Eval dataset={dataset} onGotoIngest={() => {}} />);
    const button = await screen.findByRole("button", { name: /run eval/i });
    fireEvent.click(button);

    await waitFor(() => expect(startMock).toHaveBeenCalledTimes(1));
    const [, body] = startMock.mock.calls[0];
    expect(body.retriever).toBe("dense");
    expect(body.chunker).toBe("structure:{}");
    expect(body.embedder).toBe("bge:BAAI/bge-small-en-v1.5");

    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0];
    expect(es.url).toContain("evals/run-stream/eval-job-1/events");

    act(() => {
      es.push({ type: "eval_item", index: 1, total: 2 });
    });
    const bar = screen.getByRole("progressbar");
    expect(bar).toHaveAttribute("aria-valuenow", "1");
    expect(bar).toHaveAttribute("aria-valuemax", "2");

    act(() => {
      es.push({ type: "eval_judging", samples: 2 });
    });
    expect(
      screen.getByRole("button", { name: /judging/i }),
    ).toBeDisabled();

    act(() => {
      es.push({ type: "eval_done", result: fakeResult() });
    });
    expect(await screen.findByText(/recall@k/i)).toBeInTheDocument();
    expect(screen.getByText("0.800")).toBeInTheDocument();
    expect(screen.getByText(/self-preference/i)).toBeInTheDocument();
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("surfaces a streaming eval_error as a visible banner", async () => {
    vi.spyOn(api, "runEvalStream").mockResolvedValue({
      job_id: "eval-err",
      total: 1,
    });

    render(<Eval dataset={dataset} onGotoIngest={() => {}} />);
    const button = await screen.findByRole("button", { name: /run eval/i });
    fireEvent.click(button);

    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const es = FakeEventSource.instances[0];
    act(() => {
      es.push({
        type: "eval_error",
        message: "no golden QA file for dataset 'ds-7'",
      });
    });
    expect(
      await screen.findByText(/no golden qa file/i),
    ).toBeInTheDocument();
  });

  it("hides the form and shows a Go-to-Ingest gate when no ingestion is done", async () => {
    vi.spyOn(api, "listIngestions").mockResolvedValue([]);
    const goIngest = vi.fn();
    render(<Eval dataset={dataset} onGotoIngest={goIngest} />);

    // The amber gate banner replaces the form entirely; no Run-eval
    // button is rendered.
    expect(
      await screen.findByText(/no done ingestions/i),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: /^run eval$/i }),
    ).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /go to ingest/i }));
    expect(goIngest).toHaveBeenCalledTimes(1);
  });
});
