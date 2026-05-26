import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Ingest } from "./Ingest";

const dataset = { id: 7, name: "ds-7", corpus_path: "/p", created_at: 1, embedder: "" };

describe("Ingest page", () => {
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

  it("renders chunker/embedder/vector_store selects and the PDF path input", async () => {
    mockFetch((url) => {
      if (url === "/api/embedders") return [];
      if (url === "/api/chunkers") return [];
      if (url === "/api/vector_stores") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      return [];
    });
    render(<Ingest dataset={dataset} />);
    expect(screen.getByLabelText(/^chunker$/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/^embedder$/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/^vector store$/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/pdf path/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /^ingest$/i })).toBeInTheDocument();
  });

  it("posts to /datasets/:id/ingest with the selected chunker/embedder/vector_store and PDF path", async () => {
    const calls: { url: string; init: RequestInit }[] = [];
    globalThis.fetch = vi
      .fn()
      .mockImplementation(async (url: string, init: RequestInit) => {
        calls.push({ url, init });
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
        if (url === "/api/vector_stores") {
          return {
            ok: true,
            json: async () => [
              { id: "local_qdrant", label: "Local Qdrant", available: true, reason: "" },
            ],
          };
        }
        if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) {
          return { ok: true, json: async () => [] };
        }
        if (url === "/api/datasets/7/ingest") {
          return {
            ok: true,
            json: async () => ({
              chunks_ingested: 5,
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

    render(<Ingest dataset={dataset} />);
    await screen.findByRole("option", { name: /Local Qdrant/i });

    fireEvent.change(screen.getByLabelText(/pdf path/i), {
      target: { value: "/tmp/x.pdf" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^ingest$/i }));

    await waitFor(() =>
      expect(calls.find((c) => c.url.endsWith("/ingest"))).toBeTruthy(),
    );
    const ingestCall = calls.find((c) => c.url.endsWith("/ingest"))!;
    const body = JSON.parse(ingestCall.init.body as string);
    expect(body.path).toBe("/tmp/x.pdf");
    expect(body.chunker).toBe('structure:{"target_tokens":512}');
    expect(body.embedder).toBe("bge:BAAI/bge-small-en-v1.5");
    expect(body.vector_store).toBe("local_qdrant");
  });

  it("shows a Cached badge when the current tuple has a done IngestionRun", async () => {
    mockFetch((url) => {
      if (url === "/api/embedders")
        return [
          {
            id: "bge:BAAI/bge-small-en-v1.5",
            label: "bge:BAAI/bge-small-en-v1.5",
            available: true,
            reason: "",
            dimension: 384,
          },
        ];
      if (url === "/api/chunkers")
        return [
          {
            id: 'structure:{"target_tokens":512}',
            label: 'structure:{"target_tokens":512}',
            available: true,
            reason: "",
          },
        ];
      if (url === "/api/vector_stores")
        return [
          { id: "local_qdrant", label: "Local Qdrant", available: true, reason: "" },
        ];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return [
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
        ];
      return [];
    });
    render(<Ingest dataset={dataset} />);
    await screen.findByLabelText(/cached/i);
  });

  it("lists existing done ingestions below the form", async () => {
    mockFetch((url) => {
      if (url === "/api/embedders") return [];
      if (url === "/api/chunkers") return [];
      if (url === "/api/vector_stores") return [];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/))
        return [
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
        ];
      return [];
    });
    render(<Ingest dataset={dataset} />);
    await screen.findByText(/dataset_7__abc/);
    expect(screen.getByText(/7 chunks/i)).toBeInTheDocument();
  });
});
