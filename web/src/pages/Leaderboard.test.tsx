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
    localStorage.clear();
  });
  afterEach(() => {
    vi.restoreAllMocks();
    localStorage.clear();
  });

  it("renders an empty-state when there are no results", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([]);
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={onView}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={onView}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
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
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    expect(await screen.findByRole("table")).toBeInTheDocument();
    // The bias flag surfaces a marker on the row — exact glyph is
    // styling, but the row carries a "judge bias" aria-label so
    // accessibility tools and tests find it.
    expect(screen.getByLabelText(/judge bias/i)).toBeInTheDocument();
  });

  // Slice 11: composite SCORE column + tunable weights panel.
  it("renders SCORE as the leftmost data column", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([makeResult({ id: 1 })]);
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    const table = await screen.findByRole("table");
    const headers = within(table).getAllByRole("columnheader");
    // Column 0 is the rank ("#"); SCORE sits in column 1, then the
    // approach columns starting at "parser".
    expect(headers[0]).toHaveTextContent("#");
    expect(headers[1]).toHaveTextContent(/score/i);
    expect(headers[2]).toHaveTextContent(/parser/i);
  });

  it("re-ranks rows when a weight slider is moved", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      // ``hi-recall`` has the best recall but the worst faithfulness;
      // ``hi-faith`` is the inverse. Default weights favour the first.
      makeResult({
        id: 1,
        retriever: "hi-recall",
        recall_at_k: 1.0,
        mrr: 0,
        ndcg_at_k: 0,
        faithfulness: 0,
        answer_relevancy: 0,
        citation_accuracy: 0,
      }),
      makeResult({
        id: 2,
        retriever: "hi-faith",
        recall_at_k: 0,
        mrr: 0,
        ndcg_at_k: 0,
        faithfulness: 1.0,
        answer_relevancy: 0,
        citation_accuracy: 0,
      }),
    ]);
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");

    function retrieverOrder() {
      const table = screen.getByRole("table");
      const rows = within(table).getAllByRole("row").slice(1);
      return rows.map((r) => within(r).getByTestId("col-retriever").textContent);
    }

    // Default sort is SCORE desc — both rows have weight × value sums:
    //   hi-recall: 0.15 × 1.0 = 0.15
    //   hi-faith:  0.15 × 1.0 = 0.15
    // So they tie. Push recall to 0 and faithfulness to 1.0 to break the
    // tie in favour of hi-faith.
    const recallSlider = screen.getByLabelText(/weight: recall@5/i);
    fireEvent.change(recallSlider, { target: { value: "0" } });
    const faithSlider = screen.getByLabelText(/weight: faithfulness/i);
    fireEvent.change(faithSlider, { target: { value: "1" } });
    await waitFor(() => {
      expect(retrieverOrder()[0]).toBe("hi-faith");
    });

    // Now amplify recall and drop faith — the order should flip.
    fireEvent.change(faithSlider, { target: { value: "0" } });
    fireEvent.change(recallSlider, { target: { value: "1" } });
    await waitFor(() => {
      expect(retrieverOrder()[0]).toBe("hi-recall");
    });
  });

  it("Reset button restores default weights", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([makeResult({ id: 1 })]);
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");

    const recallSlider = screen.getByLabelText(/weight: recall@5/i) as HTMLInputElement;
    fireEvent.change(recallSlider, { target: { value: "0.42" } });
    expect(recallSlider.value).toBe("0.42");
    fireEvent.click(screen.getByRole("button", { name: /reset weights/i }));
    expect(recallSlider.value).toBe("0.15");
  });

  it("persists weights in localStorage per dataset", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([makeResult({ id: 1 })]);
    const { unmount } = render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");

    const recallSlider = screen.getByLabelText(/weight: recall@5/i) as HTMLInputElement;
    fireEvent.change(recallSlider, { target: { value: "0.33" } });

    // Persisted under a dataset-scoped key.
    const key = `benchrag.leaderboard.weights.${dataset.id}`;
    const stored = JSON.parse(localStorage.getItem(key) ?? "{}");
    expect(stored.recall_at_k).toBeCloseTo(0.33, 5);

    unmount();

    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");
    const recallSlider2 = screen.getByLabelText(/weight: recall@5/i) as HTMLInputElement;
    expect(recallSlider2.value).toBe("0.33");
  });

  it("renders connection and claim columns with real values when present and 'n/a' otherwise", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([
      makeResult({ id: 1, connection_score: 0.65, claim_score: 0.42 }),
      makeResult({ id: 2, connection_score: null, claim_score: null }),
    ]);
    render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");
    expect(
      screen.getByRole("columnheader", { name: /^connection$/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole("columnheader", { name: /^claim$/i }),
    ).toBeInTheDocument();
    expect(screen.getByText("0.650")).toBeInTheDocument();
    expect(screen.getByText("0.420")).toBeInTheDocument();
    const naCells = screen.getAllByText("n/a");
    // Each null-column produces an "n/a" cell on the second row -> 2 total.
    expect(naCells.length).toBeGreaterThanOrEqual(2);
  });

  it("weights are scoped per dataset (a second dataset starts with defaults)", async () => {
    vi.spyOn(api, "listResults").mockResolvedValue([makeResult({ id: 1 })]);
    const { unmount } = render(
      <Leaderboard
        dataset={dataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");
    fireEvent.change(screen.getByLabelText(/weight: recall@5/i), {
      target: { value: "0.5" },
    });
    unmount();

    const otherDataset = { ...dataset, id: 99 };
    render(
      <Leaderboard
        dataset={otherDataset}
        onViewTrace={() => {}}
        onGotoEval={() => {}}
      />,
    );
    await screen.findByRole("table");
    const recallSlider = screen.getByLabelText(/weight: recall@5/i) as HTMLInputElement;
    // Other dataset still on defaults.
    expect(recallSlider.value).toBe("0.15");
  });
});
