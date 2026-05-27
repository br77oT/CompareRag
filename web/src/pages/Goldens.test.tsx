import {
  render,
  screen,
  fireEvent,
  waitFor,
  act,
} from "@testing-library/react";
import { vi } from "vitest";
import { Goldens } from "./Goldens";
import { api } from "@/lib/api";

const dataset = {
  id: 7,
  name: "ds-7",
  corpus_path: "/p",
  created_at: 1,
  embedder: "",
};

// Drop-in EventSource replacement for the synthesize-all SSE stream.
// Tests push events through ``push`` synchronously; the production
// stream is real and reconnects on transport blips.
class FakeEventSource {
  static instances: FakeEventSource[] = [];
  url: string;
  readyState = 1; // OPEN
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

describe("Goldens page", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    (globalThis as unknown as { EventSource: typeof EventSource }).EventSource =
      FakeEventSource as unknown as typeof EventSource;
    vi.spyOn(api, "listResults").mockResolvedValue([]);
    vi.spyOn(api, "listIngestions").mockResolvedValue([
      {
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
      },
    ]);
    // Slice 17: golden-data tabs make API calls on mount even if their
    // tab isn't active (so switching feels instant). Default-stub all
    // three with empty arrays.
    vi.spyOn(api, "listQaGoldens").mockResolvedValue([]);
    vi.spyOn(api, "listConnectionGoldens").mockResolvedValue([]);
    vi.spyOn(api, "listClaimGoldens").mockResolvedValue([]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the heading and description", async () => {
    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    expect(
      await screen.findByRole("heading", { level: 1, name: /^goldens$/i }),
    ).toBeInTheDocument();
    // Dataset name lives in the App rail now, not on this page; the page
    // header is title + description only.
    expect(
      screen.getByText(/golden eval entries/i),
    ).toBeInTheDocument();
  });

  it("posts the configured approach to /evals/run and renders the resulting metrics", async () => {
    const runMock = vi.spyOn(api, "runEval").mockResolvedValue(fakeResult());

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    // Slice 17: the Run-eval form is on its own sub-tab now.
    fireEvent.click(
      await screen.findByRole("tab", { name: /run eval/i }),
    );
    const button = await screen.findByRole("button", { name: /run eval/i });
    fireEvent.click(button);

    await waitFor(() => expect(runMock).toHaveBeenCalledTimes(1));
    const [, body] = runMock.mock.calls[0];
    expect(body.retriever).toBe("dense");
    expect(body.chunker).toBe("structure:{}");
    expect(body.embedder).toBe("bge:BAAI/bge-small-en-v1.5");

    expect(await screen.findByText(/recall@k/i)).toBeInTheDocument();
    expect(screen.getByText("0.800")).toBeInTheDocument();
    expect(screen.getByText(/self-preference/i)).toBeInTheDocument();
  });

  it("surfaces a 404 from the API as a visible error", async () => {
    vi.spyOn(api, "runEval").mockRejectedValue(
      new Error("no golden QA file for dataset 'ds-7'"),
    );

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    fireEvent.click(
      await screen.findByRole("tab", { name: /run eval/i }),
    );
    const button = await screen.findByRole("button", { name: /run eval/i });
    fireEvent.click(button);

    expect(
      await screen.findByText(/no golden qa file/i),
    ).toBeInTheDocument();
  });

  it("disables the Run Eval button when no ingestion is selected", async () => {
    vi.spyOn(api, "listIngestions").mockResolvedValue([]);
    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    fireEvent.click(
      await screen.findByRole("tab", { name: /run eval/i }),
    );
    const button = await screen.findByRole("button", { name: /run eval/i });
    expect(button).toBeDisabled();
  });

  // --- Slice 17: editor tabs ----------------------------------------

  it("renders the QA tab with existing entries and allows save", async () => {
    vi.spyOn(api, "listQaGoldens").mockResolvedValue([
      {
        id: "qa-1",
        question: "what is x?",
        answer_texts: ["x is a thing"],
        answer_chunk_ids: ["c_1"],
        difficulty: "easy",
        tags: [],
        source: "curated",
        notes: null,
      },
    ]);
    const putMock = vi.spyOn(api, "putQaGoldens").mockResolvedValue([]);

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    // QA tab is the default landing tab.
    expect(
      await screen.findByDisplayValue("what is x?"),
    ).toBeInTheDocument();

    // Save sends the array back to the API.
    fireEvent.click(screen.getByRole("button", { name: /save qa goldens/i }));
    await waitFor(() => expect(putMock).toHaveBeenCalledTimes(1));
    const [, entries] = putMock.mock.calls[0];
    expect(entries).toHaveLength(1);
    expect(entries[0].id).toBe("qa-1");
  });

  it("Add and Delete buttons mutate the QA editor list", async () => {
    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    await screen.findByRole("tab", { name: /^qa$/i });

    // No rows initially.
    expect(screen.queryAllByRole("group", { name: /qa entry/i })).toHaveLength(
      0,
    );

    fireEvent.click(screen.getByRole("button", { name: /add qa entry/i }));
    expect(screen.getAllByRole("group", { name: /qa entry/i })).toHaveLength(
      1,
    );

    fireEvent.click(screen.getByRole("button", { name: /delete qa entry/i }));
    expect(screen.queryAllByRole("group", { name: /qa entry/i })).toHaveLength(
      0,
    );
  });

  it("synthesizes new QA entries via the API", async () => {
    const synthMock = vi
      .spyOn(api, "synthesizeQaGoldens")
      .mockResolvedValue([
        {
          id: "qa-new-1",
          question: "synthesized?",
          answer_texts: ["a"],
          answer_chunk_ids: ["c_9"],
          difficulty: "easy",
          tags: ["synthetic"],
          source: "synthetic",
          notes: null,
        },
      ]);
    // After synthesize, the page refetches the full list; mock the
    // refreshed payload.
    vi.spyOn(api, "listQaGoldens")
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: "qa-new-1",
          question: "synthesized?",
          answer_texts: ["a"],
          answer_chunk_ids: ["c_9"],
          difficulty: "easy",
          tags: ["synthetic"],
          source: "synthetic",
          notes: null,
        },
      ]);

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    await screen.findByRole("tab", { name: /^qa$/i });

    const nInput = await screen.findByLabelText(/synthesize n/i);
    fireEvent.change(nInput, { target: { value: "3" } });
    fireEvent.click(
      screen.getByRole("button", { name: /generate synthetic qa/i }),
    );
    await waitFor(() => expect(synthMock).toHaveBeenCalledTimes(1));
    expect(synthMock).toHaveBeenCalledWith(7, 3);

    // The refreshed list shows the new entry.
    await waitFor(() =>
      expect(screen.getByDisplayValue("synthesized?")).toBeInTheDocument(),
    );
  });

  it("step-2 stepper action POSTs synthesize-all, drives progress, refreshes lists on synth_done", async () => {
    const synthMock = vi
      .spyOn(api, "synthesizeAllGoldens")
      .mockResolvedValue({ job_id: "job-123" });
    // After synth_done we refresh all three lists. First mount fetches
    // empties; the refresh-after-done calls land afterwards.
    vi.spyOn(api, "listQaGoldens")
      .mockResolvedValueOnce([])
      .mockResolvedValue([
        {
          id: "qa-stepper-1",
          question: "from the stepper?",
          answer_texts: ["a"],
          answer_chunk_ids: ["c_1"],
          difficulty: "easy",
          tags: ["synthetic"],
          source: "synthetic",
          notes: null,
        },
      ]);

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);

    const generate = await screen.findByRole("button", {
      name: /generate 10 goldens \(all 3\)/i,
    });
    fireEvent.click(generate);

    await waitFor(() => expect(synthMock).toHaveBeenCalledTimes(1));
    expect(synthMock).toHaveBeenCalledWith(7, 10);

    // EventSource is created with the orchestrator's events URL.
    await waitFor(() =>
      expect(FakeEventSource.instances).toHaveLength(1),
    );
    const es = FakeEventSource.instances[0];
    expect(es.url).toContain("synthesize-all/job-123/events");

    // synth_started → label switches to "Generating QA 0/10…".
    act(() => {
      es.push({ type: "synth_started", dimension: "qa", total: 10 });
    });
    expect(
      screen.getByRole("button", { name: /generating qa 0\/10/i }),
    ).toBeDisabled();

    // synth_item bumps the counter + the progress bar's aria-valuenow.
    act(() => {
      es.push({
        type: "synth_item",
        dimension: "qa",
        index: 3,
        total: 10,
        id: "qa-0003",
      });
    });
    const bar = screen.getByRole("progressbar");
    expect(bar).toHaveAttribute("aria-valuenow", "3");
    expect(bar).toHaveAttribute("aria-valuemax", "10");

    // synth_done refreshes all three lists and clears the progress
    // state. The refreshed QA list shows the new entry.
    act(() => {
      es.push({
        type: "synth_done",
        counts: { qa: 1, connections: 1, claims: 1 },
      });
    });
    await waitFor(() =>
      expect(
        screen.getByDisplayValue("from the stepper?"),
      ).toBeInTheDocument(),
    );
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument();
  });

  it("surfaces synth errors from the stepper as a visible banner", async () => {
    vi.spyOn(api, "synthesizeAllGoldens").mockResolvedValue({
      job_id: "job-err",
    });

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    const generate = await screen.findByRole("button", {
      name: /generate 10 goldens \(all 3\)/i,
    });
    fireEvent.click(generate);

    await waitFor(() =>
      expect(FakeEventSource.instances).toHaveLength(1),
    );
    const es = FakeEventSource.instances[0];
    act(() => {
      es.push({
        type: "synth_error",
        dimension: null,
        message: "no completed ingestion for this dataset",
      });
    });

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent(/no completed ingestion/i);
  });

  it("surfaces orchestrator POST failures without opening an SSE stream", async () => {
    vi.spyOn(api, "synthesizeAllGoldens").mockRejectedValue(
      new Error("dataset not found"),
    );

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    fireEvent.click(
      await screen.findByRole("button", {
        name: /generate 10 goldens \(all 3\)/i,
      }),
    );

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent(/dataset not found/i);
    expect(FakeEventSource.instances).toHaveLength(0);
  });

  it("renders the Connections tab and saves the edited list", async () => {
    vi.spyOn(api, "listConnectionGoldens").mockResolvedValue([
      {
        id: "conn-1",
        idea_a: "a",
        idea_b: "b",
        expected_links: [
          { claim_summary: "a links to b", expected_chunk_ids: ["c_1"] },
        ],
        notes: null,
      },
    ]);
    const putMock = vi
      .spyOn(api, "putConnectionGoldens")
      .mockResolvedValue([]);

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    fireEvent.click(
      await screen.findByRole("tab", { name: /^connections$/i }),
    );
    expect(
      await screen.findByDisplayValue("a links to b"),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: /save connections goldens/i }),
    );
    await waitFor(() => expect(putMock).toHaveBeenCalledTimes(1));
    const [, entries] = putMock.mock.calls[0];
    expect(entries[0].id).toBe("conn-1");
  });

  it("renders the Claims tab and saves the edited list", async () => {
    vi.spyOn(api, "listClaimGoldens").mockResolvedValue([
      {
        id: "claim-1",
        claim: "the sky is blue",
        expected_stance: "supported",
        expected_evidence: [{ chunk_id: "c_1", label: "support" }],
        notes: null,
      },
    ]);
    const putMock = vi.spyOn(api, "putClaimGoldens").mockResolvedValue([]);

    render(<Goldens dataset={dataset} onGotoIngest={() => {}} />);
    fireEvent.click(await screen.findByRole("tab", { name: /^claims$/i }));
    expect(
      await screen.findByDisplayValue("the sky is blue"),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByRole("button", { name: /save claims goldens/i }),
    );
    await waitFor(() => expect(putMock).toHaveBeenCalledTimes(1));
    const [, entries] = putMock.mock.calls[0];
    expect(entries[0].id).toBe("claim-1");
    expect(entries[0].expected_stance).toBe("supported");
  });
});
