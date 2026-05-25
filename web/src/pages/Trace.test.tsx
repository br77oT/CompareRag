import { render, screen, waitFor } from "@testing-library/react";
import { Trace } from "./Trace";

describe("Trace page", () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  function mockTraceResponse(payload: unknown) {
    globalThis.fetch = vi.fn().mockImplementation(async () => ({
      ok: true,
      status: 200,
      statusText: "OK",
      json: async () => payload,
    })) as unknown as typeof fetch;
  }

  it("renders per-stage durations and retrieval scores", async () => {
    mockTraceResponse({
      id: 42,
      dataset_id: 1,
      stages: [
        { stage_name: "embed_query", started_at: 1.0, duration_ms: 12 },
        { stage_name: "dense_search", started_at: 1.012, duration_ms: 34 },
        { stage_name: "generate", started_at: 1.046, duration_ms: 800 },
      ],
      retrieval_results: [
        { chunk_id: "c_x", text: "snippet", score: 0.87, heading_path: ["S"], page: 3 },
      ],
      prompt: "Sources: ...\nQuestion: what?",
      prompt_tokens: 120,
      completion_tokens: 30,
      answer: "the answer",
      created_at: 1.846,
      retriever: "dense",
      generator: "openai:gpt-4o-mini",
      cost_usd: 0.0125,
      prices_as_of: "2026-05-01",
    });

    render(<Trace traceId={42} />);

    await waitFor(() => expect(screen.getByText(/Trace #42/i)).toBeInTheDocument());
    expect(screen.getByText("embed_query")).toBeInTheDocument();
    expect(screen.getByText("dense_search")).toBeInTheDocument();
    expect(screen.getByText("generate")).toBeInTheDocument();
    expect(screen.getByText("12 ms")).toBeInTheDocument();
    expect(screen.getByText("34 ms")).toBeInTheDocument();
    expect(screen.getByText("800 ms")).toBeInTheDocument();
    expect(screen.getByText(/846 ms total/)).toBeInTheDocument();
    // Slice 04: Trace shows which retriever was used.
    expect(screen.getByText(/retriever:/i)).toBeInTheDocument();
    expect(screen.getByText("dense")).toBeInTheDocument();
    // Slice 05: Trace shows which generator was used.
    expect(screen.getByText(/generator:/i)).toBeInTheDocument();
    expect(screen.getByText("openai:gpt-4o-mini")).toBeInTheDocument();
    // Slice 08: cost in USD with the "prices as of" disclaimer.
    expect(screen.getByText(/cost: \$0.0125/)).toBeInTheDocument();
    expect(screen.getByText(/prices as of 2026-05-01/)).toBeInTheDocument();
    // Retrieval scores
    expect(screen.getByText("c_x")).toBeInTheDocument();
    expect(screen.getByText("0.870")).toBeInTheDocument();
    // Prompt + token counts
    expect(screen.getByText(/120 prompt \/ 30 completion tokens/)).toBeInTheDocument();
    expect(screen.getByText(/Sources: .../)).toBeInTheDocument();
    expect(screen.getByText("the answer")).toBeInTheDocument();
  });

  it("shows an error if the trace fetch fails", async () => {
    globalThis.fetch = vi.fn().mockImplementation(async () => ({
      ok: false,
      status: 404,
      statusText: "Not Found",
      json: async () => ({ detail: "trace 99 not found" }),
    })) as unknown as typeof fetch;

    render(<Trace traceId={99} />);
    await waitFor(() =>
      expect(screen.getByText(/trace 99 not found/i)).toBeInTheDocument(),
    );
  });
});
