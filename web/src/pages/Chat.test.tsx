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
      if (url === "/api/datasets/7/query") {
        return {
          answer: "the answer",
          retrieved: [
            { chunk_id: "c_x", text: "snippet", score: 0.87, heading_path: ["S"], page: 1 },
          ],
          trace_id: 42,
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

  it("shows a View Trace link with the response trace_id", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") {
        return [{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1 }];
      }
      if (url === "/api/datasets/7/query") {
        return {
          answer: "the answer",
          retrieved: [
            { chunk_id: "c_x", text: "snippet", score: 0.87, heading_path: [], page: null },
          ],
          trace_id: 99,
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
