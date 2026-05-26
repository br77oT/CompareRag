import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Chat } from "./Chat";

describe("Chat page", () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  function mockFetch(handler: (url: string, init: RequestInit) => unknown) {
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      const data = handler(url, init);
      const ok =
        typeof data === "object" && data !== null && "__error" in (data as object) ? false : true;
      return {
        ok,
        statusText: "stub",
        status: ok ? 200 : 500,
        json: async () =>
          ok ? data : { detail: (data as { __error: string }).__error },
      };
    }) as unknown as typeof fetch;
  }

  it("renders ingest and ask sections, requires a dataset", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") return [];
      if (url === "/api/generators") return [];
      if (url === "/api/embedders") return [];
      if (url === "/api/chunkers") return [];
      if (url === "/api/vector_stores") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      return [];
    });
    render(<Chat />);
    expect(await screen.findByText(/no datasets yet/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/pdf path/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/question/i)).toBeInTheDocument();
    // Ask button is disabled when no dataset is selected.
    expect(screen.getByRole("button", { name: /^ask$/i })).toBeDisabled();
  });

  it("calls /api/datasets/:id/query and renders the answer", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") {
        return [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }];
      }
      if (url === "/api/generators") return [];
      if (url === "/api/embedders") return [];
      if (url === "/api/chunkers") return [];
      if (url === "/api/vector_stores") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      if (url === "/api/datasets/7/query") {
        return {
          answer: "the answer",
          retrieved: [
            { chunk_id: "c_x", text: "snippet", score: 0.87, heading_path: ["S"], page: 1 },
          ],
          trace_id: 42,
          retriever: "dense",
          generator: "ollama:qwen2.5:7b-instruct",
        };
      }
      return null;
    });

    render(<Chat />);
    // Wait for the dataset list to populate so the question button enables.
    await screen.findByDisplayValue("ds-7");
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(screen.getByText("the answer")).toBeInTheDocument());
    expect(screen.getByText("c_x")).toBeInTheDocument();
    expect(globalThis.fetch).toHaveBeenCalledWith(
      "/api/datasets/7/query",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("forwards the selected retriever in the query body", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      calls.push({ url, init });
      if (url === "/api/datasets") {
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (url === "/api/generators") return { ok: true, json: async () => [] };
      if (url === "/api/embedders") return { ok: true, json: async () => [] };
      if (url === "/api/chunkers") return { ok: true, json: async () => [] };
      if (url === "/api/vector_stores")
        return { ok: true, json: async () => [] };
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return { ok: true, json: async () => [] };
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

    render(<Chat />);
    await screen.findByDisplayValue("ds-7");

    fireEvent.change(screen.getByLabelText(/retriever/i), {
      target: { value: "hybrid" },
    });
    fireEvent.change(screen.getByLabelText(/question/i), {
      target: { value: "what?" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.includes("/query"))).toBeTruthy());
    const queryCall = calls.find((c) => c.url.includes("/query"))!;
    const body = JSON.parse(queryCall.init.body as string);
    expect(body.retriever).toBe("hybrid");
    expect(body.question).toBe("what?");
  });

  it("renders the generator dropdown, disables unavailable backends, and forwards selection", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      calls.push({ url, init });
      if (url === "/api/datasets") {
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (url === "/api/embedders") return { ok: true, json: async () => [] };
      if (url === "/api/chunkers") return { ok: true, json: async () => [] };
      if (url === "/api/vector_stores")
        return { ok: true, json: async () => [] };
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return { ok: true, json: async () => [] };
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

    render(<Chat />);
    await screen.findByDisplayValue("ds-7");
    // Wait for generators to load (anthropic option appears with its reason).
    await screen.findByRole("option", {
      name: /anthropic:claude-haiku.*ANTHROPIC_API_KEY/i,
    });

    const select = screen.getByLabelText(/^generator$/i) as HTMLSelectElement;
    // First available generator is pre-selected.
    expect(select.value).toBe("ollama:qwen2.5:7b-instruct");
    // Unavailable backend is disabled in the option list.
    const anthropicOption = screen.getByRole("option", {
      name: /anthropic:claude-haiku/i,
    }) as HTMLOptionElement;
    expect(anthropicOption.disabled).toBe(true);

    fireEvent.change(select, { target: { value: "openai:gpt-4o-mini" } });
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.includes("/query"))).toBeTruthy());
    const queryCall = calls.find((c) => c.url.includes("/query"))!;
    const body = JSON.parse(queryCall.init.body as string);
    expect(body.generator).toBe("openai:gpt-4o-mini");
  });

  it("renders the embedder dropdown, disables unavailable backends, and forwards selection on ingest", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      calls.push({ url, init });
      if (url === "/api/datasets") {
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (url === "/api/generators") return { ok: true, json: async () => [] };
      if (url === "/api/chunkers") return { ok: true, json: async () => [] };
      if (url === "/api/vector_stores")
        return { ok: true, json: async () => [] };
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return { ok: true, json: async () => [] };
      if (url === "/api/embedders") {
        return {
          ok: true,
          json: async () => [
            {
              id: "bge:BAAI/bge-small-en-v1.5",
              label: "bge:BAAI/bge-small-en-v1.5",
              available: true,
              reason: "",
              dimension: 384,
            },
            {
              id: "openai:text-embedding-3-small",
              label: "openai:text-embedding-3-small",
              available: true,
              reason: "",
              dimension: 1536,
            },
            {
              id: "cohere:embed-english-v3.0",
              label: "cohere:embed-english-v3.0",
              available: false,
              reason: "set COHERE_API_KEY to enable",
              dimension: 1024,
            },
          ],
        };
      }
      if (url === "/api/datasets/7/ingest") {
        return {
          ok: true,
          json: async () => ({
            chunks_ingested: 3,
            collection: "dataset_7__abc",
            parser: "docling",
            chunker: 'structure:{"target_tokens":512}',
            embedder: "openai:text-embedding-3-small",
            cached: false,
          }),
        };
      }
      return { ok: true, json: async () => ({}) };
    }) as unknown as typeof fetch;

    render(<Chat />);
    await screen.findByDisplayValue("ds-7");

    // Wait for the embedder dropdown to load (cohere option carries its reason).
    await screen.findByRole("option", {
      name: /cohere:embed-english.*COHERE_API_KEY/i,
    });

    const select = screen.getByLabelText(/^embedder$/i) as HTMLSelectElement;
    // First available embedder is pre-selected.
    expect(select.value).toBe("bge:BAAI/bge-small-en-v1.5");
    // Unavailable backend is disabled in the option list.
    const cohereOption = screen.getByRole("option", {
      name: /cohere:embed-english/i,
    }) as HTMLOptionElement;
    expect(cohereOption.disabled).toBe(true);

    fireEvent.change(select, { target: { value: "openai:text-embedding-3-small" } });
    fireEvent.change(screen.getByLabelText(/pdf path/i), {
      target: { value: "/tmp/x.pdf" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ingest$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.endsWith("/ingest"))).toBeTruthy());
    const ingestCall = calls.find((c) => c.url.endsWith("/ingest"))!;
    const body = JSON.parse(ingestCall.init.body as string);
    expect(body.embedder).toBe("openai:text-embedding-3-small");
    expect(body.path).toBe("/tmp/x.pdf");
  });

  it("renders the chunker dropdown, forwards selection on ingest, and shows a Cached badge", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      calls.push({ url, init });
      if (url === "/api/datasets") {
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (url === "/api/generators") return { ok: true, json: async () => [] };
      if (url === "/api/embedders") {
        return {
          ok: true,
          json: async () => [
            {
              id: "bge:BAAI/bge-small-en-v1.5",
              label: "bge:BAAI/bge-small-en-v1.5",
              available: true,
              reason: "",
              dimension: 384,
            },
          ],
        };
      }
      if (url === "/api/chunkers") {
        return {
          ok: true,
          json: async () => [
            {
              id: 'structure:{"target_tokens":512}',
              label: 'structure:{"target_tokens":512}',
              available: true,
              reason: "",
            },
            {
              id: 'fixed:{"size":256,"overlap":32}',
              label: 'fixed:{"size":256,"overlap":32}',
              available: true,
              reason: "",
            },
          ],
        };
      }
      if (url === "/api/vector_stores") {
        return {
          ok: true,
          json: async () => [
            {
              id: "local_qdrant",
              label: "Local Qdrant",
              available: true,
              reason: "",
            },
          ],
        };
      }
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) {
        // Existing run for (docling, structure:512, bge:small, local_qdrant)
        // — the first available chunker + embedder + vector_store ends up
        // pre-selected, so the badge should render on mount.
        return {
          ok: true,
          json: async () => [
            {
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
            },
          ],
        };
      }
      if (url === "/api/datasets/7/ingest") {
        return {
          ok: true,
          json: async () => ({
            chunks_ingested: 7,
            collection: "dataset_7__abc",
            parser: "docling",
            chunker: 'fixed:{"size":256,"overlap":32}',
            embedder: "bge:BAAI/bge-small-en-v1.5",
            cached: false,
          }),
        };
      }
      return { ok: true, json: async () => ({}) };
    }) as unknown as typeof fetch;

    render(<Chat />);
    await screen.findByDisplayValue("ds-7");
    // Cached badge renders once ingestions + chunkers + embedders settle.
    await screen.findByLabelText(/cached/i);

    const select = screen.getByLabelText(/^chunker$/i) as HTMLSelectElement;
    expect(select.value).toBe('structure:{"target_tokens":512}');

    // Switch to a chunker with no prior IngestionRun -> Cached badge disappears.
    fireEvent.change(select, { target: { value: 'fixed:{"size":256,"overlap":32}' } });
    expect(screen.queryByLabelText(/cached/i)).toBeNull();

    fireEvent.change(screen.getByLabelText(/pdf path/i), {
      target: { value: "/tmp/x.pdf" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ingest$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.endsWith("/ingest"))).toBeTruthy());
    const ingestCall = calls.find((c) => c.url.endsWith("/ingest"))!;
    const body = JSON.parse(ingestCall.init.body as string);
    expect(body.chunker).toBe('fixed:{"size":256,"overlap":32}');
    expect(body.embedder).toBe("bge:BAAI/bge-small-en-v1.5");
  });

  it("renders the vector store dropdown, disables unavailable backends, and forwards selection on ingest", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      calls.push({ url, init });
      if (url === "/api/datasets") {
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (url === "/api/generators") return { ok: true, json: async () => [] };
      if (url === "/api/embedders") {
        return {
          ok: true,
          json: async () => [
            {
              id: "bge:BAAI/bge-small-en-v1.5",
              label: "bge:BAAI/bge-small-en-v1.5",
              available: true,
              reason: "",
              dimension: 384,
            },
          ],
        };
      }
      if (url === "/api/chunkers") {
        return {
          ok: true,
          json: async () => [
            {
              id: 'structure:{"target_tokens":512}',
              label: 'structure:{"target_tokens":512}',
              available: true,
              reason: "",
            },
          ],
        };
      }
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return { ok: true, json: async () => [] };
      if (url === "/api/vector_stores") {
        return {
          ok: true,
          json: async () => [
            {
              id: "local_qdrant",
              label: "Local Qdrant (docker compose)",
              available: true,
              reason: "",
            },
            {
              id: "qdrant_cloud",
              label: "Qdrant Cloud",
              available: false,
              reason: "set QDRANT_CLOUD_URL and QDRANT_CLOUD_API_KEY to enable",
            },
            {
              id: "pinecone",
              label: "Pinecone (serverless)",
              available: false,
              reason: "set PINECONE_API_KEY and PINECONE_ENVIRONMENT to enable",
            },
          ],
        };
      }
      if (url === "/api/datasets/7/ingest") {
        return {
          ok: true,
          json: async () => ({
            chunks_ingested: 3,
            collection: "dataset_7__abc",
            parser: "docling",
            chunker: 'structure:{"target_tokens":512}',
            embedder: "bge:BAAI/bge-small-en-v1.5",
            vector_store: "local_qdrant",
            cached: false,
          }),
        };
      }
      return { ok: true, json: async () => ({}) };
    }) as unknown as typeof fetch;

    render(<Chat />);
    await screen.findByDisplayValue("ds-7");

    // Wait for the vector_store dropdown to load (cloud rows carry their reason).
    await screen.findByRole("option", {
      name: /Qdrant Cloud.*QDRANT_CLOUD_URL/i,
    });

    const select = screen.getByLabelText(/^vector store$/i) as HTMLSelectElement;
    // First available store is pre-selected (local_qdrant is always available).
    expect(select.value).toBe("local_qdrant");
    // Unavailable backend is disabled in the option list.
    const pineconeOption = screen.getByRole("option", {
      name: /Pinecone.*PINECONE_API_KEY/i,
    }) as HTMLOptionElement;
    expect(pineconeOption.disabled).toBe(true);

    fireEvent.change(screen.getByLabelText(/pdf path/i), {
      target: { value: "/tmp/x.pdf" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ingest$/i }));

    await waitFor(() => expect(calls.find((c) => c.url.endsWith("/ingest"))).toBeTruthy());
    const ingestCall = calls.find((c) => c.url.endsWith("/ingest"))!;
    const body = JSON.parse(ingestCall.init.body as string);
    expect(body.vector_store).toBe("local_qdrant");
  });

  it("shows a View Trace link with the response trace_id", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") {
        return [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }];
      }
      if (url === "/api/generators") return [];
      if (url === "/api/embedders") return [];
      if (url === "/api/chunkers") return [];
      if (url === "/api/vector_stores") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      if (url === "/api/datasets/7/query") {
        return {
          answer: "the answer",
          retrieved: [
            { chunk_id: "c_x", text: "snippet", score: 0.87, heading_path: [], page: null },
          ],
          trace_id: 99,
          retriever: "dense",
          generator: "ollama:qwen2.5:7b-instruct",
        };
      }
      return null;
    });

    const onViewTrace = vi.fn();
    render(<Chat onViewTrace={onViewTrace} />);
    await screen.findByDisplayValue("ds-7");
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    const link = await screen.findByRole("button", { name: /view trace/i });
    fireEvent.click(link);
    expect(onViewTrace).toHaveBeenCalledWith(99);
  });

  it("Compare retrievers renders a column per retriever with hits, retrieval time, and a trace link", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init: RequestInit) => {
      calls.push({ url, init });
      if (url === "/api/datasets") {
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (url === "/api/generators") return { ok: true, json: async () => [] };
      if (url === "/api/embedders") return { ok: true, json: async () => [] };
      if (url === "/api/chunkers") return { ok: true, json: async () => [] };
      if (url === "/api/vector_stores") return { ok: true, json: async () => [] };
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return { ok: true, json: async () => [] };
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
    render(<Chat onViewTrace={onViewTrace} />);
    await screen.findByDisplayValue("ds-7");
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /compare retrievers/i }));

    // One column per retriever, each headered by its label.
    await screen.findByRole("heading", { name: /^dense$/i });
    expect(screen.getByRole("heading", { name: /^bm25$/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /hybrid \(rrf\)/i })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /hybrid \+ rerank/i })).toBeInTheDocument();

    // Hit citations + snippet text appear in the right columns.
    expect(screen.getByText("c_d1")).toBeInTheDocument();
    expect(screen.getByText(/dense snippet/i)).toBeInTheDocument();
    expect(screen.getByText("c_b1")).toBeInTheDocument();

    // Per-column retrieval time is the sum of stage_timings (dense: 5+7=12ms).
    expect(screen.getByText(/12 ms/i)).toBeInTheDocument();

    // "View trace" link forwards to onViewTrace with the column's trace_id.
    const traceLinks = screen.getAllByRole("button", { name: /view trace/i });
    expect(traceLinks).toHaveLength(4);
    fireEvent.click(traceLinks[0]);
    expect(onViewTrace).toHaveBeenCalledWith(101);

    // The compare request body carried all four retrievers and the question.
    const compareCall = calls.find((c) => c.url.endsWith("/retrieve_compare"))!;
    const body = JSON.parse(compareCall.init.body as string);
    expect(body.question).toBe("what?");
    expect(body.retrievers).toEqual(["dense", "bm25", "hybrid", "hybrid_rerank"]);
  });

  it("Compare retrievers button is disabled with no dataset and no question", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") return [];
      if (url === "/api/generators") return [];
      if (url === "/api/embedders") return [];
      if (url === "/api/chunkers") return [];
      if (url === "/api/vector_stores") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      return [];
    });
    render(<Chat />);
    await screen.findByText(/no datasets yet/i);
    expect(
      screen.getByRole("button", { name: /compare retrievers/i }),
    ).toBeDisabled();
  });

  it("surfaces API errors", async () => {
    let firstCall = true;
    globalThis.fetch = vi.fn().mockImplementation(async (url: string) => {
      if (url === "/api/datasets" && firstCall) {
        firstCall = false;
        return {
          ok: true,
          json: async () => [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }],
        };
      }
      if (
        url === "/api/generators" ||
        url === "/api/embedders" ||
        url === "/api/chunkers" ||
        url === "/api/vector_stores" ||
        url.match(/\/api\/datasets\/\d+\/ingestions$/)
      ) {
        return { ok: true, json: async () => [] };
      }
      return {
        ok: false,
        statusText: "Server Error",
        json: async () => ({ detail: "no documents ingested yet" }),
      };
    }) as unknown as typeof fetch;

    render(<Chat />);
    await screen.findByDisplayValue("ds-7");
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() =>
      expect(screen.getByText(/no documents ingested yet/i)).toBeInTheDocument(),
    );
  });
});
