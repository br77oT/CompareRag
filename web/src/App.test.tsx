import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";
import { App } from "./App";

function rail() {
  return within(screen.getByRole("complementary", { name: /primary/i }));
}

const dataset = { id: 7, name: "transformers-papers", corpus_path: "/p", created_at: 1, embedder: "" };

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

function mockFetch(handler: (url: string, init: RequestInit) => unknown) {
  globalThis.fetch = vi
    .fn()
    .mockImplementation(async (url: string, init: RequestInit) => {
      const data = handler(url, init);
      return {
        ok: true,
        statusText: "stub",
        status: 200,
        json: async () => data,
      };
    }) as unknown as typeof fetch;
}

describe("App rail + global dataset selection", () => {
  const originalFetch = globalThis.fetch;
  beforeEach(() => {
    window.localStorage.clear();
    document.title = "";
    // Reset jsdom history so a previous test's pushState (e.g.
    // "/sweep?dataset=7") doesn't bleed into the next render and
    // skip past the Datasets landing page.
    window.history.replaceState({}, "", "/");
  });
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("renders the rail with Datasets always enabled and the dataset-scoped items disabled", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") return [];
      return [];
    });
    render(<App />);
    await waitFor(() =>
      expect(rail().getByRole("button", { name: /^datasets$/i })).not.toBeDisabled(),
    );
    expect(rail().getByRole("button", { name: /^ingest$/i })).toBeDisabled();
    expect(rail().getByRole("button", { name: /^goldens$/i })).toBeDisabled();
    expect(rail().getByRole("button", { name: /^leaderboard$/i })).toBeDisabled();
    expect(rail().getByRole("button", { name: /^chat$/i })).toBeDisabled();
    expect(rail().getByRole("button", { name: /^trace$/i })).toBeDisabled();
  });

  it("navigates to Sweep when the rail item is clicked", async () => {
    window.localStorage.setItem("benchrag.dataset.selected", "7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      // Sweep page boot fetches axis option endpoints.
      return [];
    });
    render(<App />);
    const item = await waitFor(() => {
      const btn = rail().getByRole("button", { name: /^sweep$/i });
      expect(btn).not.toBeDisabled();
      return btn;
    });
    fireEvent.click(item);
    await screen.findByRole("heading", { level: 1, name: /^sweep$/i });
  });

  it("navigates to Leaderboard when the rail item is clicked", async () => {
    window.localStorage.setItem("benchrag.dataset.selected", "7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      if (url.match(/\/api\/datasets\/\d+\/results$/)) return [];
      return [];
    });
    render(<App />);
    const item = await waitFor(() => {
      const btn = rail().getByRole("button", { name: /^leaderboard$/i });
      expect(btn).not.toBeDisabled();
      return btn;
    });
    fireEvent.click(item);
    await screen.findByRole("heading", { level: 1, name: /^leaderboard$/i });
  });

  it("selecting a dataset with no ingestions navigates to Ingest, persists, and shows the chip", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [];
      return [];
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /select transformers-papers/i }));

    // Auto-navigates to Ingest because the dataset has no done runs yet.
    await screen.findByRole("heading", { level: 1, name: /^ingest$/i });
    // Rail chip shows the dataset name (expanded view is default in jsdom).
    expect(screen.getByLabelText(/^current dataset$/i)).toHaveTextContent(/transformers-papers/);
    // localStorage carries the id.
    expect(window.localStorage.getItem("benchrag.dataset.selected")).toBe("7");
    // Ingest + Goldens + Chat all enabled now that we have a dataset; Chat
    // still disabled because no done ingestion exists.
    expect(rail().getByRole("button", { name: /^ingest$/i })).not.toBeDisabled();
    expect(rail().getByRole("button", { name: /^goldens$/i })).not.toBeDisabled();
    expect(rail().getByRole("button", { name: /^chat$/i })).toBeDisabled();
  });

  it("selecting a dataset with at least one done ingestion auto-navigates to Chat", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: /select transformers-papers/i }));

    await screen.findByRole("heading", { level: 1, name: /^chat$/i });
    expect(rail().getByRole("button", { name: /^chat$/i })).not.toBeDisabled();
  });

  it("deep-links from /goldens?dataset=7 restore both the view and the selection", async () => {
    // No localStorage — the URL alone is the source of truth.
    window.history.replaceState({}, "", "/goldens?dataset=7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      if (url.match(/\/api\/datasets\/\d+\/results$/)) return [];
      if (url.match(/\/api\/datasets\/\d+\/goldens\//)) return [];
      return [];
    });
    render(<App />);

    // Lands on Goldens (not bounced to /datasets) and shows the chip.
    await screen.findByRole("heading", { level: 1, name: /^goldens$/i });
    expect(screen.getByLabelText(/^current dataset$/i)).toHaveTextContent(
      /transformers-papers/,
    );
  });

  it("URL query param takes precedence over a stale localStorage selection", async () => {
    // localStorage says dataset 99 (long gone); URL says dataset 7.
    window.localStorage.setItem("benchrag.dataset.selected", "99");
    window.history.replaceState({}, "", "/ingest?dataset=7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<App />);

    await screen.findByRole("heading", { level: 1, name: /^ingest$/i });
    expect(screen.getByLabelText(/^current dataset$/i)).toHaveTextContent(
      /transformers-papers/,
    );
  });

  it("navigating dataset-scoped pages updates the URL with ?dataset=N", async () => {
    window.localStorage.setItem("benchrag.dataset.selected", "7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<App />);
    const goldens = await waitFor(() => {
      const btn = rail().getByRole("button", { name: /^goldens$/i });
      expect(btn).not.toBeDisabled();
      return btn;
    });
    fireEvent.click(goldens);

    await screen.findByRole("heading", { level: 1, name: /^goldens$/i });
    expect(window.location.pathname).toBe("/goldens");
    expect(window.location.search).toBe("?dataset=7");
  });

  it("restores the selected dataset from localStorage on boot", async () => {
    window.localStorage.setItem("benchrag.dataset.selected", "7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<App />);
    // No click — chip should appear once the boot fetch resolves.
    await waitFor(() =>
      expect(screen.getByLabelText(/^current dataset$/i)).toHaveTextContent(
        /transformers-papers/,
      ),
    );
    // Ingest / Goldens / Chat are all enabled (Chat because doneRun exists).
    expect(rail().getByRole("button", { name: /^ingest$/i })).not.toBeDisabled();
    expect(rail().getByRole("button", { name: /^chat$/i })).not.toBeDisabled();
  });

  it("clearing the chip drops the selection and disables dataset-scoped rail items", async () => {
    window.localStorage.setItem("benchrag.dataset.selected", "7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<App />);
    await screen.findByLabelText(/^current dataset$/i);
    fireEvent.click(screen.getByRole("button", { name: /clear selected dataset/i }));
    expect(screen.queryByLabelText(/^current dataset$/i)).toBeNull();
    expect(window.localStorage.getItem("benchrag.dataset.selected")).toBeNull();
    expect(rail().getByRole("button", { name: /^ingest$/i })).toBeDisabled();
    expect(rail().getByRole("button", { name: /^chat$/i })).toBeDisabled();
  });

  it("sets the document title to {dataset} · {page} — BenchRag when a dataset is selected", async () => {
    window.localStorage.setItem("benchrag.dataset.selected", "7");
    mockFetch((url) => {
      if (url === "/api/datasets") return [dataset];
      if (url.match(/\/api\/datasets\/\d+\/ingestions$/)) return [doneRun];
      return [];
    });
    render(<App />);
    // On boot the view stays on Datasets, but the dataset chip is
    // already in scope so the title carries the dataset prefix.
    await waitFor(() =>
      expect(document.title).toBe("transformers-papers · Datasets — BenchRag"),
    );
    // Navigating to Chat updates the page segment of the title.
    fireEvent.click(rail().getByRole("button", { name: /^chat$/i }));
    await waitFor(() =>
      expect(document.title).toBe("transformers-papers · Chat — BenchRag"),
    );
  });

  it("sets the document title to BenchRag — {page} with no dataset selected", async () => {
    mockFetch((url) => {
      if (url === "/api/datasets") return [];
      return [];
    });
    render(<App />);
    await waitFor(() => expect(document.title).toBe("BenchRag — Datasets"));
  });
});
