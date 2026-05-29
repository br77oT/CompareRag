import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { vi } from "vitest";
import { Sweep } from "./Sweep";
import { api, type SweepPlan } from "@/lib/api";

const dataset = {
  id: 7,
  name: "ds-7",
  corpus_path: "/p",
  created_at: 1,
  embedder: "",
};

function fakePlan(overrides: Partial<SweepPlan> = {}): SweepPlan {
  return {
    total_cells: 2,
    unique_ingestions_count: 1,
    cached_ingestions_count: 0,
    new_ingestions_count: 1,
    estimate_runtime_ms: 7000,
    estimate_cost_usd: 0,
    cells: [
      {
        parser: "docling",
        chunker: "structure:{}",
        embedder: "bge:BAAI/bge-small-en-v1.5",
        vector_store: "local_qdrant",
        retriever: "dense",
        generator: "ollama:qwen2.5:7b-instruct",
        content_hash: "abc",
        estimate_runtime_ms: 1000,
        estimate_cost_usd: 0,
      },
      {
        parser: "docling",
        chunker: "structure:{}",
        embedder: "bge:BAAI/bge-small-en-v1.5",
        vector_store: "local_qdrant",
        retriever: "bm25",
        generator: "ollama:qwen2.5:7b-instruct",
        content_hash: "abc",
        estimate_runtime_ms: 1000,
        estimate_cost_usd: 0,
      },
    ],
    unique_ingestions: [
      {
        parser: "docling",
        chunker: "structure:{}",
        embedder: "bge:BAAI/bge-small-en-v1.5",
        vector_store: "local_qdrant",
        content_hash: "abc",
        cached: false,
      },
    ],
    axis_breakdown: {
      parsers: { docling: 2 },
      chunkers: { "structure:{}": 2 },
      embedders: { "bge:BAAI/bge-small-en-v1.5": 2 },
      vector_stores: { local_qdrant: 2 },
      retrievers: { dense: 1, bm25: 1 },
      generators: { "ollama:qwen2.5:7b-instruct": 2 },
    },
    axes: {
      parsers: ["docling"],
      chunkers: ["structure:{}"],
      embedders: ["bge:BAAI/bge-small-en-v1.5"],
      vector_stores: ["local_qdrant"],
      retrievers: ["dense", "bm25"],
      generators: ["ollama:qwen2.5:7b-instruct"],
    },
    ...overrides,
  };
}

describe("Sweep page", () => {
  beforeEach(() => {
    vi.spyOn(api, "listEmbedders").mockResolvedValue([
      {
        id: "bge:BAAI/bge-small-en-v1.5",
        label: "BGE small",
        available: true,
        reason: "",
        dimension: 384,
      },
    ]);
    vi.spyOn(api, "listChunkers").mockResolvedValue([
      {
        id: "structure:{}",
        label: "Structure-aware",
        available: true,
        reason: "",
      },
    ]);
    vi.spyOn(api, "listVectorStores").mockResolvedValue([
      { id: "local_qdrant", label: "Local Qdrant", available: true, reason: "" },
    ]);
    vi.spyOn(api, "listGenerators").mockResolvedValue([
      {
        id: "ollama:qwen2.5:7b-instruct",
        label: "Qwen 2.5 7B",
        available: true,
        reason: "",
      },
    ]);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the heading and description", async () => {
    render(<Sweep dataset={dataset} onSweepCreated={() => {}} />);
    expect(
      await screen.findByRole("heading", { level: 1, name: /^sweep$/i }),
    ).toBeInTheDocument();
    // Dataset name lives in the App rail now, not on this page.
    expect(
      screen.getByText(/one eval per combination across a cross-product/i),
    ).toBeInTheDocument();
  });

  it("shows the planned estimate after clicking Plan", async () => {
    const planMock = vi.spyOn(api, "planSweep").mockResolvedValue(fakePlan());

    render(<Sweep dataset={dataset} onSweepCreated={() => {}} />);
    // Select two retrievers so the cross-product is non-trivial.
    const dense = await screen.findByLabelText(/^retriever: dense$/i);
    const bm25 = screen.getByLabelText(/^retriever: bm25$/i);
    fireEvent.click(dense);
    fireEvent.click(bm25);

    const planBtn = screen.getByRole("button", { name: /^plan$/i });
    fireEvent.click(planBtn);

    await waitFor(() => expect(planMock).toHaveBeenCalledTimes(1));
    // Estimate breakdown surfaces the headline numbers.
    expect(await screen.findByText(/total cells/i)).toBeInTheDocument();
    expect(screen.getByTestId("estimate-total-cells")).toHaveTextContent("2");
    expect(screen.getByTestId("estimate-unique-ingestions")).toHaveTextContent(
      "1",
    );
    expect(screen.getByTestId("estimate-cached")).toHaveTextContent("0");
    expect(screen.getByTestId("estimate-runtime-ms")).toBeInTheDocument();
    expect(screen.getByTestId("estimate-cost-usd")).toBeInTheDocument();
  });

  it("confirms and persists a sweep, calling createSweep with the same axes", async () => {
    vi.spyOn(api, "planSweep").mockResolvedValue(fakePlan());
    const createMock = vi.spyOn(api, "createSweep").mockResolvedValue({
      id: 42,
      dataset_id: dataset.id,
      status: "queued",
      estimate_runtime_ms: 7000,
      estimate_cost_usd: 0,
      axes: fakePlan().axes,
      created_at: 0,
      started_at: null,
      completed_at: null,
      judge: null,
    });
    const onCreated = vi.fn();

    render(<Sweep dataset={dataset} onSweepCreated={onCreated} />);
    fireEvent.click(await screen.findByLabelText(/^retriever: dense$/i));
    fireEvent.click(screen.getByLabelText(/^retriever: bm25$/i));
    fireEvent.click(screen.getByRole("button", { name: /^plan$/i }));

    const confirm = await screen.findByRole("button", {
      name: /confirm and run/i,
    });
    fireEvent.click(confirm);

    await waitFor(() => expect(createMock).toHaveBeenCalledTimes(1));
    const [, axes] = createMock.mock.calls[0];
    expect(axes.retrievers).toEqual(["dense", "bm25"]);
    expect(axes.parsers).toEqual(["docling"]);
    expect(onCreated).toHaveBeenCalledWith(
      expect.objectContaining({ id: 42, status: "queued" }),
    );
  });

  it("disables Plan when an axis is fully de-selected", async () => {
    render(<Sweep dataset={dataset} onSweepCreated={() => {}} />);
    // Axes default to first-available; un-ticking the embedder leaves
    // that axis empty so the cross-product would collapse to 0.
    const embedderBox = await screen.findByLabelText(
      /^embedder: bge:BAAI\/bge-small-en-v1\.5$/i,
    );
    fireEvent.click(embedderBox);
    expect(screen.getByRole("button", { name: /^plan$/i })).toBeDisabled();
  });

  it("round-trips a chosen judge through plan + createSweep", async () => {
    const planMock = vi.spyOn(api, "planSweep").mockResolvedValue(fakePlan());
    const createMock = vi.spyOn(api, "createSweep").mockResolvedValue({
      id: 99,
      dataset_id: dataset.id,
      status: "queued",
      estimate_runtime_ms: 1,
      estimate_cost_usd: 0,
      axes: fakePlan().axes,
      created_at: 0,
      started_at: null,
      completed_at: null,
      judge: "ollama:qwen2.5:7b-instruct",
    });
    // Judge select is populated from /generators — same list the
    // generator axis uses.
    render(<Sweep dataset={dataset} onSweepCreated={() => {}} />);
    fireEvent.click(await screen.findByLabelText(/^retriever: dense$/i));

    const judgeSelect = await screen.findByLabelText(/^judge$/i);
    fireEvent.change(judgeSelect, {
      target: { value: "ollama:qwen2.5:7b-instruct" },
    });

    fireEvent.click(screen.getByRole("button", { name: /^plan$/i }));
    await waitFor(() => expect(planMock).toHaveBeenCalledTimes(1));
    expect(planMock.mock.calls[0][2]).toBe("ollama:qwen2.5:7b-instruct");

    fireEvent.click(
      await screen.findByRole("button", { name: /confirm and run/i }),
    );
    await waitFor(() => expect(createMock).toHaveBeenCalledTimes(1));
    expect(createMock.mock.calls[0][2]).toBe("ollama:qwen2.5:7b-instruct");
  });

  it("defaults the judge select to 'default judge' (null)", async () => {
    const createMock = vi.spyOn(api, "createSweep").mockResolvedValue({
      id: 100,
      dataset_id: dataset.id,
      status: "queued",
      estimate_runtime_ms: 1,
      estimate_cost_usd: 0,
      axes: fakePlan().axes,
      created_at: 0,
      started_at: null,
      completed_at: null,
      judge: null,
    });
    vi.spyOn(api, "planSweep").mockResolvedValue(fakePlan());
    render(<Sweep dataset={dataset} onSweepCreated={() => {}} />);
    fireEvent.click(await screen.findByLabelText(/^retriever: dense$/i));
    fireEvent.click(screen.getByRole("button", { name: /^plan$/i }));
    fireEvent.click(
      await screen.findByRole("button", { name: /confirm and run/i }),
    );
    await waitFor(() => expect(createMock).toHaveBeenCalledTimes(1));
    expect(createMock.mock.calls[0][2]).toBeNull();
  });

  it("highlights the cached-vs-new ingestion breakdown when the dataset already has runs", async () => {
    vi.spyOn(api, "planSweep").mockResolvedValue(
      fakePlan({
        cached_ingestions_count: 1,
        new_ingestions_count: 0,
        unique_ingestions: [
          {
            parser: "docling",
            chunker: "structure:{}",
            embedder: "bge:BAAI/bge-small-en-v1.5",
            vector_store: "local_qdrant",
            content_hash: "abc",
            cached: true,
          },
        ],
      }),
    );
    render(<Sweep dataset={dataset} onSweepCreated={() => {}} />);
    fireEvent.click(await screen.findByLabelText(/^retriever: dense$/i));
    fireEvent.click(screen.getByRole("button", { name: /^plan$/i }));

    expect(await screen.findByTestId("estimate-cached")).toHaveTextContent("1");
    expect(screen.getByTestId("estimate-new")).toHaveTextContent("0");
  });
});
