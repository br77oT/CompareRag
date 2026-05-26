import { render, screen, fireEvent, waitFor } from "@testing-library/react";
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

  it("renders the heading and current dataset name", async () => {
    render(<Goldens dataset={dataset} />);
    expect(
      await screen.findByRole("heading", { level: 1, name: /^goldens$/i }),
    ).toBeInTheDocument();
    expect(screen.getByText(/ds-7/)).toBeInTheDocument();
  });

  it("posts the configured approach to /evals/run and renders the resulting metrics", async () => {
    const runMock = vi.spyOn(api, "runEval").mockResolvedValue(fakeResult());

    render(<Goldens dataset={dataset} />);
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

    render(<Goldens dataset={dataset} />);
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
    render(<Goldens dataset={dataset} />);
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

    render(<Goldens dataset={dataset} />);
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
    render(<Goldens dataset={dataset} />);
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

    render(<Goldens dataset={dataset} />);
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

    render(<Goldens dataset={dataset} />);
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

    render(<Goldens dataset={dataset} />);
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
