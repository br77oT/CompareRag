import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { Chat } from "./Chat";

describe("Chat page", () => {
  const originalFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = originalFetch;
  });

  it("renders ingest and ask sections", () => {
    render(<Chat />);
    expect(screen.getByText(/walking skeleton/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/pdf path/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/question/i)).toBeInTheDocument();
  });

  it("calls /api/query and renders the answer", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        answer: "the answer",
        retrieved: [
          { chunk_id: "c_x", text: "snippet", score: 0.87, heading_path: ["S"], page: 1 },
        ],
      }),
    }) as unknown as typeof fetch;

    render(<Chat />);
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(screen.getByText("the answer")).toBeInTheDocument());
    expect(screen.getByText("c_x")).toBeInTheDocument();
    expect(globalThis.fetch).toHaveBeenCalledWith(
      "/api/query",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("surfaces API errors", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: false,
      statusText: "Server Error",
      json: async () => ({ detail: "no documents ingested yet" }),
    }) as unknown as typeof fetch;

    render(<Chat />);
    fireEvent.change(screen.getByLabelText(/question/i), { target: { value: "what?" } });
    fireEvent.click(screen.getByRole("button", { name: /^ask$/i }));

    await waitFor(() => expect(screen.getByText(/no documents ingested yet/i)).toBeInTheDocument());
  });
});
