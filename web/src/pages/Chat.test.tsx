import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Chat } from "./Chat";

const dataset = { id: 7, name: "ds-7", corpus_path: "/p", created_at: 1, embedder: "" };

const doneRun = {
  id: 1,
  parser: "docling",
  chunker: 'structure:{"target_tokens":512}',
  embedder: "bge:BAAI/bge-small-en-v1.5",
  vector_store: "local_qdrant",
  content_hash: "abc",
  collection: "dataset_7__abc",
  status: "done",
  timings: { parse: 12, chunk: 4, embed: 200 },
  chunks_ingested: 7,
  created_at: 1,
};

describe("Chat page", () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  function mockFetch(handler: (url: string, init: RequestInit) => unknown) {
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        const data = handler(url, init);
        const ok =
          typeof data === "object" && data !== null && "__error" in (data as object)
            ? false
            : true;
        return {
          ok,
          statusText: "stub",
          status: ok ? 200 : 500,
          json: async () =>
            ok ? data : { detail: (data as { __error: string }).__error },
        };
      }) as unknown as typeof fetch;
  }

  it("shows the Ingest-first callout and disables Ask when the dataset has no done ingestions", async () => {
    const onGotoIngest = vi.fn();
    mockFetch((url) => {
      if (url === "/api/generators") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      return [];
    });
    render(<Chat dataset={dataset} onGotoIngest={onGotoIngest} />);
    expect(await screen.findByText(/no ingestions yet/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ingest something first/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^ask$/i })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /ingest something first/i }));
    expect(onGotoIngest).toHaveBeenCalled();
  });

  it("lists done ingestions in the Ingestion dropdown, defaulting to the most recent", async () => {
    mockFetch((url) => {
      if (url === "/api/generators") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return [
          { ...doneRun, id: 1, chunker: 'structure:{"target_tokens":512}' },
          { ...doneRun, id: 2, chunker: 'fixed:{"size":256,"overlap":32}' },
        ];
      return [];
    });
    render(<Chat dataset={dataset} />);
    const select = (await screen.findByLabelText(/ingestion/i)) as HTMLSelectElement;
    await waitFor(() => expect(select.value).toBe("2"));
  });

  it("posts /datasets/:id/query and renders the answer with the selected ingestion's tuple", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
        if (url === "/api/generators") return { ok: true, json: async () => [] };
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        if (url === "/api/datasets/7/query") {
          return {
            ok: true,
            json: async () => ({
              answer: "the answer",
              retrieved: [
                {
                  chunk_id: "c_x",
                  text: "snippet",
                  score: 0.87,
                  heading_path: ["S"],
                  page: 1,
                  doc_id: null,
                  bbox: null,
                },
              ],
              trace_id: 42,
              retriever: "dense",
              generator: "ollama:qwen2.5:7b-instruct",
            }),
          };
        }
        return { ok: true, json: async () => ({}) };
      }) as unknown as typeof fetch;

    render(<Chat dataset={dataset} />);
    // Wait for the ingestion dropdown to render with the done run.
    await screen.findByLabelText(/ingestion/i);
    fireEvent.change(screen.getByLabelText(/question/i), {
      target: { value: "what?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(screen.getByText("the answer")).toBeInTheDocument());
    expect(screen.getByText("c_x")).toBeInTheDocument();
    const queryCall = calls.find((c) => c.url.endsWith("/query"))!;
    const body = JSON.parse(queryCall.init.body as string);
    expect(body.question).toBe("what?");
    expect(body.chunker).toBe(doneRun.chunker);
    expect(body.embedder).toBe(doneRun.embedder);
    expect(body.vector_store).toBe(doneRun.vector_store);
  });

  it("forwards the selected retriever in the query body", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
        if (url === "/api/generators") return { ok: true, json: async () => [] };
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        return {
          ok: true,
          json: async () => ({
            answer: "ok",
            retrieved: [],
            trace_id: 1,
            retriever: "hybrid",
            generator: "ollama:qwen2.5:7b-instruct",
          }),
        };
      }) as unknown as typeof fetch;

    render(<Chat dataset={dataset} />);
    await screen.findByLabelText(/ingestion/i);
    fireEvent.change(screen.getByLabelText(/retriever/i), {
      target: { value: "hybrid" },
    });
    fireEvent.change(screen.getByLabelText(/question/i), {
      target: { value: "what?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.includes("/query"))).toBeTruthy());
    const body = JSON.parse(calls.find((c) => c.url.includes("/query"))!.init.body as string);
    expect(body.retriever).toBe("hybrid");
  });

  it("renders the generator dropdown, disables unavailable backends, and forwards selection", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        if (url === "/api/generators") {
          return {
            ok: true,
            json: async () => [
              {
                id: "ollama:qwen2.5:7b-instruct",
                label: "ollama:qwen2.5:7b-instruct",
                available: true,
                reason: "",
              },
              {
                id: "openai:gpt-4o-mini",
                label: "openai:gpt-4o-mini",
                available: true,
                reason: "",
              },
              {
                id: "anthropic:claude-haiku-4-5",
                label: "anthropic:claude-haiku-4-5",
                available: false,
                reason: "set ANTHROPIC_API_KEY to enable",
              },
            ],
          };
        }
        return {
          ok: true,
          json: async () => ({
            answer: "ok",
            retrieved: [],
            trace_id: 1,
            retriever: "dense",
            generator: "openai:gpt-4o-mini",
          }),
        };
      }) as unknown as typeof fetch;

    render(<Chat dataset={dataset} />);
    await screen.findByLabelText(/ingestion/i);
    await screen.findByRole("option", {
      name: /anthropic:claude-haiku.*ANTHROPIC_API_KEY/i,
    });

    const select = screen.getByLabelText(/^generator$/i) as HTMLSelectElement;
    expect(select.value).toBe("ollama:qwen2.5:7b-instruct");
    const anthropicOption = screen.getByRole("option", {
      name: /anthropic:claude-haiku/i,
    }) as HTMLOptionElement;
    expect(anthropicOption.disabled).toBe(true);

    fireEvent.change(select, { target: { value: "openai:gpt-4o-mini" } });
    fireEvent.change(screen.getByLabelText(/question/i), {
      target: { value: "what?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.includes("/query"))).toBeTruthy());
    const body = JSON.parse(calls.find((c) => c.url.includes("/query"))!.init.body as string);
    expect(body.generator).toBe("openai:gpt-4o-mini");
  });

  it("shows a View Trace link with the response trace_id", async () => {
    mockFetch((url) => {
      if (url === "/api/generators") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      if (url === "/api/datasets/7/query") {
        return {
          answer: "the answer",
          retrieved: [
            {
              chunk_id: "c_x",
              text: "snippet",
              score: 0.87,
              heading_path: [],
              page: null,
              doc_id: null,
              bbox: null,
            },
          ],
          trace_id: 99,
          retriever: "dense",
          generator: "ollama:qwen2.5:7b-instruct",
        };
      }
      return null;
    });

    const onViewTrace = vi.fn();
    render(<Chat dataset={dataset} onViewTrace={onViewTrace} />);
    await screen.findByLabelText(/ingestion/i);
    fireEvent.change(screen.getByLabelText(/question/i), {
      target: { value: "what?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    const link = await screen.findByRole("button", { name: /view trace/i });
    fireEvent.click(link);
    expect(onViewTrace).toHaveBeenCalledWith(99);
  });

  it("Compare retrievers renders a column per retriever with hits, retrieval time, and a trace link", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
        if (url === "/api/generators") return { ok: true, json: async () => [] };
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        if (url === "/api/datasets/7/retrieve_compare") {
          return {
            ok: true,
            json: async () => ({
              question: "what?",
              results: [
                {
                  retriever: "dense",
                  hits: [
                    {
                      chunk_id: "c_d1",
                      text: "dense snippet",
                      score: 0.91,
                      heading_path: ["Intro"],
                      page: 1,
                      doc_id: null,
                      bbox: null,
                    },
                  ],
                  stage_timings: [
                    { stage_name: "embed_query", duration_ms: 5 },
                    { stage_name: "dense_search", duration_ms: 7 },
                  ],
                  trace_id: 101,
                },
                {
                  retriever: "bm25",
                  hits: [
                    {
                      chunk_id: "c_b1",
                      text: "bm25 snippet",
                      score: 3.4,
                      heading_path: [],
                      page: 2,
                      doc_id: null,
                      bbox: null,
                    },
                  ],
                  stage_timings: [
                    { stage_name: "encode_sparse", duration_ms: 1 },
                    { stage_name: "sparse_search", duration_ms: 4 },
                  ],
                  trace_id: 102,
                },
                {
                  retriever: "hybrid",
                  hits: [],
                  stage_timings: [{ stage_name: "fuse", duration_ms: 2 }],
                  trace_id: 103,
                },
                {
                  retriever: "hybrid_rerank",
                  hits: [],
                  stage_timings: [{ stage_name: "rerank", duration_ms: 9 }],
                  trace_id: 104,
                },
              ],
            }),
          };
        }
        return { ok: true, json: async () => ({}) };
      }) as unknown as typeof fetch;

    const onViewTrace = vi.fn();
    render(<Chat dataset={dataset} onViewTrace={onViewTrace} />);
    await screen.findByLabelText(/ingestion/i);
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /compare retrievers/i }));

    await screen.findByRole("heading", { name: /^dense$/i });
    expect(screen.getByRole("heading", { name: /^bm25$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /hybrid \(rrf\)/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /hybrid \+ rerank/i })).toBeInTheDocument();

    expect(screen.getByText("c_d1")).toBeInTheDocument();
    expect(screen.getByText(/dense snippet/i)).toBeInTheDocument();
    expect(screen.getByText("c_b1")).toBeInTheDocument();
    expect(screen.getByText(/12 ms/i)).toBeInTheDocument();

    const traceLinks = screen.getAllByRole("button", { name: /view trace/i });
    expect(traceLinks).toHaveLength(4);
    fireEvent.click(traceLinks[0]);
    expect(onViewTrace).toHaveBeenCalledWith(101);

    const body = JSON.parse(
      calls.find((c) => c.url.endsWith("/retrieve_compare"))!.init.body as string,
    );
    expect(body.question).toBe("what?");
    expect(body.retrievers).toEqual(["dense", "bm25", "hybrid", "hybrid_rerank"]);
    // The compare body should also carry the selected ingestion tuple.
    expect(body.chunker).toBe(doneRun.chunker);
    expect(body.embedder).toBe(doneRun.embedder);
    expect(body.vector_store).toBe(doneRun.vector_store);
  });

  it("Compare retrievers button is disabled with no ingestion or no question", async () => {
    mockFetch((url) => {
      if (url === "/api/generators") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      return [];
    });
    render(<Chat dataset={dataset} />);
    await screen.findByText(/no ingestions yet/i);
    expect(
      screen.getByRole("button", { name: /compare retrievers/i }),
    ).toBeDisabled();
  });

  it("surfaces API errors", async () => {
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string) => {
        if (url === "/api/generators")
          return { ok: true, json: async () => [] };
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        return {
          ok: false,
          statusText: "Server Error",
          json: async () => ({ detail: "no documents ingested yet" }),
        };
      }) as unknown as typeof fetch;

    render(<Chat dataset={dataset} />);
    await screen.findByLabelText(/ingestion/i);
    fireEvent.change(screen.getByLabelText(/question/i), {
      target: { value: "what?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() =>
      expect(screen.getByText(/no documents ingested yet/i)).toBeInTheDocument(),
    );
  });

  it("renders the Ask/Connect/Claim mode toggle", async () => {
    mockFetch((url) => {
      if (url === "/api/generators") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<Chat dataset={dataset} />);
    await screen.findByLabelText(/ingestion/i);
    expect(screen.getByRole("tab", { name: /mode: ask/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /mode: connect/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /mode: claim/i })).toBeInTheDocument();
  });

  it("Connect mode posts to /datasets/:id/connect and renders the report", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
        if (url === "/api/generators") return { ok: true, json: async () => [] };
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        if (url === "/api/datasets/7/connect") {
          return {
            ok: true,
            json: async () => ({
              idea_a: "attention",
              idea_b: "memory",
              links: [
                {
                  claim: "Flash attention reorders ops to reduce peak memory.",
                  confidence: 0.82,
                  evidence: [
                    { chunk_id: "c_42", quote: "reorder ops" },
                  ],
                },
              ],
              no_connection_found: false,
            }),
          };
        }
        return { ok: true, json: async () => ({}) };
      }) as unknown as typeof fetch;

    render(<Chat dataset={dataset} />);
    await screen.findByLabelText(/ingestion/i);
    fireEvent.click(screen.getByRole("tab", { name: /mode: connect/i }));
    fireEvent.change(screen.getByLabelText(/idea a/i), { target: { value: "attention" } });
    fireEvent.change(screen.getByLabelText(/idea b/i), { target: { value: "memory" } });
    fireEvent.click(screen.getByRole("button", { name: /find connections/i }));

    await waitFor(() =>
      expect(screen.getByText(/Flash attention reorders/)).toBeInTheDocument(),
    );
    expect(screen.getByText(/c_42/)).toBeInTheDocument();
    const connectCall = calls.find((c) => c.url.endsWith("/connect"))!;
    const body = JSON.parse(connectCall.init.body as string);
    expect(body.idea_a).toBe("attention");
    expect(body.idea_b).toBe("memory");
    expect(body.chunker).toBe(doneRun.chunker);
  });

  it("Claim mode posts to /datasets/:id/claim and renders the verdict", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
        if (url === "/api/generators") return { ok: true, json: async () => [] };
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
          return { ok: true, json: async () => [doneRun] };
        if (url === "/api/datasets/7/claim") {
          return {
            ok: true,
            json: async () => ({
              claim: "X is true",
              stance: "refuted",
              confidence: 0.7,
              rationale: "see chapter 12",
              evidence: [
                { chunk_id: "c_99", quote: "counter-evidence", label: "refute" },
              ],
            }),
          };
        }
        return { ok: true, json: async () => ({}) };
      }) as unknown as typeof fetch;

    render(<Chat dataset={dataset} />);
    await screen.findByLabelText(/ingestion/i);
    fireEvent.click(screen.getByRole("tab", { name: /mode: claim/i }));
    fireEvent.change(screen.getByLabelText(/^claim$/i), {
      target: { value: "X is true" },
    });
    fireEvent.click(screen.getByRole("button", { name: /adjudicate/i }));

    await waitFor(() =>
      expect(screen.getByLabelText(/stance: refuted/i)).toBeInTheDocument(),
    );
    expect(screen.getByText(/see chapter 12/)).toBeInTheDocument();
    expect(screen.getByText("c_99")).toBeInTheDocument();
    const claimCall = calls.find((c) => c.url.endsWith("/claim"))!;
    const body = JSON.parse(claimCall.init.body as string);
    expect(body.claim).toBe("X is true");
  });
});
