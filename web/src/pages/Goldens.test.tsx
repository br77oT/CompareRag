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
    const button = await screen.findByRole("button", { name: /run eval/i });
    fireEvent.click(button);

    await waitFor(() => expect(runMock).toHaveBeenCalledTimes(1));
    const [, body] = runMock.mock.calls[0];
    expect(body.retriever).toBe("dense");
    expect(body.chunker).toBe("structure:{}");
    expect(body.embedder).toBe("bge:BAAI/bge-small-en-v1.5");

    // Metric values render in the result panel.
    expect(await screen.findByText(/recall@k/i)).toBeInTheDocument();
    expect(screen.getByText("0.800")).toBeInTheDocument();
    // The bias flag surfaces a visible warning.
    expect(screen.getByText(/self-preference/i)).toBeInTheDocument();
  });

  it("surfaces a 404 from the API as a visible error", async () => {
    vi.spyOn(api, "runEval").mockRejectedValue(
      new Error("no golden QA file for dataset 'ds-7'"),
    );

    render(<Goldens dataset={dataset} />);
    const button = await screen.findByRole("button", { name: /run eval/i });
    fireEvent.click(button);

    expect(
      await screen.findByText(/no golden qa file/i),
    ).toBeInTheDocument();
  });

  it("disables the Run Eval button when no ingestion is selected", async () => {
    vi.spyOn(api, "listIngestions").mockResolvedValue([]);
    render(<Goldens dataset={dataset} />);
    const button = await screen.findByRole("button", { name: /run eval/i });
    expect(button).toBeDisabled();
  });
});
