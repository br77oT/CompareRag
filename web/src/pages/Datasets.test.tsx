import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Datasets } from "./Datasets";

describe("Datasets page", () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("lists existing datasets", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => [
        { id: 1, name: "alpha", corpus_path: "/a", created_at: 1 },
        { id: 2, name: "beta", corpus_path: "/b", created_at: 2 },
      ],
    }) as unknown as typeof fetch;

    render(<Datasets />);
    expect(await screen.findByText("alpha")).toBeInTheDocument();
    expect(screen.getByText("beta")).toBeInTheDocument();
  });

  it("creates a dataset and re-renders the list", async () => {
    const calls: { url: string; init?: RequestInit }[] = [];
    globalThis.fetch = vi.fn().mockImplementation(async (url: string, init?: RequestInit) => {
      calls.push({ url, init });
      // 1st GET = empty list, POST = created row, 2nd GET = list with new row.
      if (url === "/api/datasets" && init?.method === "POST") {
        return {
          ok: true,
          json: async () => ({ id: 1, name: "new-ds", corpus_path: "/p", created_at: 1 }),
        };
      }
      const data = calls.filter((c) => c.url === "/api/datasets" && !c.init?.method).length > 1
        ? [{ id: 1, name: "new-ds", corpus_path: "/p", created_at: 1 }]
        : [];
      return { ok: true, json: async () => data };
    }) as unknown as typeof fetch;

    render(<Datasets />);
    fireEvent.change(screen.getByLabelText(/dataset name/i), { target: { value: "new-ds" } });
    fireEvent.change(screen.getByLabelText(/corpus path/i), { target: { value: "/p" } });
    fireEvent.click(screen.getByRole("button", { name: /^create$/i }));

    await waitFor(() => expect(screen.getByText("new-ds")).toBeInTheDocument());
    const post = calls.find((c) => c.init?.method === "POST");
    expect(post?.url).toBe("/api/datasets");
    expect(post?.init?.body).toBe(JSON.stringify({ name: "new-ds", corpus_path: "/p" }));
  });
});
