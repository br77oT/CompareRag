import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import { vi } from "vitest";
import { Leaderboard } from "./Leaderboard";
import { api, type EvalResult } from "@/lib/api";

const dataset = {
  id: 7,
  name: "ds-7",
  corpus_path: "/p",
  created_at: 1,
  embedder: "",
};

function makeResult(overrides: Partial<EvalResult> = {}): EvalResult {
  return {
    id: 1,
    dataset_id: 7,
    dimension: "qa",
    parser: "docling",
    chunker: "structure:{}",
    embedder: "bge:bge-small",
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
    stage_p50_ms: { embed_query: 10, dense_search: 20 },
    stage_p95_ms: { embed_query: 12, dense_search: 25 },
    total_cost_usd: 0.05,
    judge_model: "ollama:qwen2.5:14b-instruct",
    judge_bias_flag: false,
    sample_trace_id: 42,
    created_at: 0,
    ...overrides,
  };
}

describe("Leaderboard", () => {
  beforeEach(() => {
    vi.spyOn(api, "listIngestions").mockResolvedValue([]);
  });
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("renders an empty-state when there are no results", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    expect(
      await screen.findByText(/no results yet/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/run an eval/i)).toBeInTheDocument();
  });

  it("renders one row per Result with the approach + metric columns", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({
        id: 1,
        retriever: "dense",
        recall_at_k: 0.41,
        faithfulness: 0.55,
      }),
      makeResult({
        id: 2,
        retriever: "hybrid",
        recall_at_k: 0.91,
        faithfulness: 0.66,
      }),
    ]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    const table = await screen.findByRole("table");
    const body = within(table).getAllByRole("row");
    // 1 header + 2 data rows
    expect(body.length).toBe(3);
    expect(within(table).getByText("dense")).toBeInTheDocument();
    expect(within(table).getByText("hybrid")).toBeInTheDocument();
    expect(within(table).getByText("0.410")).toBeInTheDocument();
    expect(within(table).getByText("0.910")).toBeInTheDocument();
  });

  it("sorts the table ascending then descending when a column header is clicked", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({ id: 1, retriever: "dense", recall_at_k: 0.4 }),
      makeResult({ id: 2, retriever: "hybrid", recall_at_k: 0.9 }),
      makeResult({ id: 3, retriever: "bm25", recall_at_k: 0.1 }),
    ]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    const header = await screen.findByRole("columnheader", { name: /recall@5/i });

    function bodyRetrievers() {
      const table = screen.getByRole("table");
      const rows = within(table).getAllByRole("row").slice(1);
      return rows.map((r) => within(r).getByTestId("col-retriever").textContent);
    }

    // First click sorts ascending: 0.1 < 0.4 < 0.9
    fireEvent.click(within(header).getByRole("button"));
    expect(bodyRetrievers()).toEqual(["bm25", "dense", "hybrid"]);
    // Second click flips to descending.
    fireEvent.click(within(header).getByRole("button"));
    expect(bodyRetrievers()).toEqual(["hybrid", "dense", "bm25"]);
  });

  it("sorts by string columns (retriever) too", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({ id: 1, retriever: "dense" }),
      makeResult({ id: 2, retriever: "bm25" }),
      makeResult({ id: 3, retriever: "hybrid" }),
    ]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    const header = await screen.findByRole("columnheader", { name: /^retriever$/i });
    fireEvent.click(within(header).getByRole("button"));

    const table = screen.getByRole("table");
    const rows = within(table).getAllByRole("row").slice(1);
    const order = rows.map((r) => within(r).getByTestId("col-retriever").textContent);
    expect(order).toEqual(["bm25", "dense", "hybrid"]);
  });

  it("clicking a row calls onViewTrace with the row's sample_trace_id", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({ id: 1, sample_trace_id: 42 }),
    ]);
    const onView = vi.fn();
    render(<Leaderboard dataset={dataset} onViewTrace={onView} />);
    const table = await screen.findByRole("table");
    const dataRow = within(table).getAllByRole("row")[1];
    fireEvent.click(dataRow);
    await waitFor(() => expect(onView).toHaveBeenCalledWith(42));
  });

  it("rows with no sample_trace_id are not clickable", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({ id: 1, sample_trace_id: null }),
    ]);
    const onView = vi.fn();
    render(<Leaderboard dataset={dataset} onViewTrace={onView} />);
    const table = await screen.findByRole("table");
    const dataRow = within(table).getAllByRole("row")[1];
    fireEvent.click(dataRow);
    expect(onView).not.toHaveBeenCalled();
  });

  it("renders p50 and p95 per-stage latency columns", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({
        id: 1,
        stage_p50_ms: { embed_query: 11, dense_search: 22 },
        stage_p95_ms: { embed_query: 13, dense_search: 28 },
      }),
    ]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    await screen.findByRole("table");
    expect(
      screen.getByRole("columnheader", { name: /p50 embed_query/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("columnheader", { name: /p95 embed_query/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("columnheader", { name: /p50 dense_search/i }),
    ).toBeInTheDocument();
    expect(screen.getByText("11")).toBeInTheDocument();
    expect(screen.getByText("28")).toBeInTheDocument();
  });

  it("renders the p50 ingest column from the matching IngestionRun's timings", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({
        id: 1,
        parser: "docling",
        chunker: "structure:{}",
        embedder: "bge:bge-small",
        vector_store: "local_qdrant",
      }),
    ]);
    vi.spyOn(api, "listIngestions").mockResolvedValue([
      {
        id: 1,
        parser: "docling",
        chunker: "structure:{}",
        embedder: "bge:bge-small",
        vector_store: "local_qdrant",
        content_hash: "h",
        collection: "c",
        status: "done",
        timings: { parse: 100, chunk: 50, embed: 250 },
        chunks_ingested: 1,
        created_at: 0,
      },
    ]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    await screen.findByRole("table");
    expect(
      screen.getByRole("columnheader", { name: /p50 ingest/i }),
    ).toBeInTheDocument();
    // 100 + 50 + 250 = 400 ms total ingest
    expect(screen.getByText("400")).toBeInTheDocument();
  });

  it("flags judge-bias rows with a warning marker", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({ id: 1, judge_bias_flag: true }),
    ]);
    render(<Leaderboard dataset={dataset} onViewTrace={() => {}} />);
    expect(await screen.findByRole("table")).toBeInTheDocument();
    // The bias flag surfaces a marker on the row — exact glyph is
    // styling, but the row carries a "judge bias" aria-label so
    // accessibility tools and tests find it.
    expect(screen.getByLabelText(/judge bias/i)).toBeInTheDocument();
  });
});
