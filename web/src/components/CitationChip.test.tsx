import { render, screen, fireEvent } from "@testing-library/react";
import { CitationChip } from "./CitationChip";
import type { RetrievedChunk } from "@/lib/api";

function makeChunk(over: Partial<RetrievedChunk> = {}): RetrievedChunk {
  return {
    chunk_id: "c_42",
    text: "fallback snippet",
    score: 0.9,
    heading_path: ["Intro"],
    page: 3,
    doc_id: "doc_abc",
    bbox: [10, 20, 100, 50],
    ...over,
  };
}

describe("CitationChip", () => {
  it("renders the chunk_id and hides the popover by default", () => {
    render(<CitationChip chunk={makeChunk()} />);
    expect(screen.getByText("c_42")).toBeInTheDocument();
    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("shows a PDF crop on hover when doc_id + bbox + page are present", () => {
    render(<CitationChip chunk={makeChunk()} />);
    fireEvent.mouseEnter(screen.getByRole("button", { name: /citation c_42/i }));

    const tooltip = screen.getByRole("tooltip");
    expect(tooltip).toBeInTheDocument();
    const img = tooltip.querySelector("img");
    expect(img).not.toBeNull();
    expect(img!.getAttribute("src")).toBe(
      "/api/pdf/doc_abc/page/3/region?bbox=10,20,100,50",
    );
  });

  it("falls back to a text snippet when bbox is missing", () => {
    render(
      <CitationChip
        chunk={makeChunk({ doc_id: null, bbox: null, text: "snippet body" })}
      />,
    );
    fireEvent.mouseEnter(screen.getByRole("button", { name: /citation c_42/i }));

    const tooltip = screen.getByRole("tooltip");
    expect(tooltip.querySelector("img")).toBeNull();
    expect(tooltip.textContent).toContain("snippet body");
  });

  it("falls back to a text snippet when the page is missing", () => {
    render(
      <CitationChip chunk={makeChunk({ page: null, text: "no page" })} />,
    );
    fireEvent.mouseEnter(screen.getByRole("button", { name: /citation c_42/i }));

    const tooltip = screen.getByRole("tooltip");
    expect(tooltip.querySelector("img")).toBeNull();
    expect(tooltip.textContent).toContain("no page");
  });

  it("hides the popover on mouseleave", () => {
    render(<CitationChip chunk={makeChunk()} />);
    const btn = screen.getByRole("button", { name: /citation c_42/i });
    fireEvent.mouseEnter(btn);
    expect(screen.queryByRole("tooltip")).not.toBeNull();
    fireEvent.mouseLeave(btn);
    expect(screen.queryByRole("tooltip")).toBeNull();
  });

  it("truncates long snippets in the fallback", () => {
    const longText = "x".repeat(500);
    render(
      <CitationChip chunk={makeChunk({ doc_id: null, bbox: null, text: longText })} />,
    );
    fireEvent.mouseEnter(screen.getByRole("button", { name: /citation c_42/i }));
    const tooltip = screen.getByRole("tooltip");
    expect(tooltip.textContent).toContain("…");
    // 200 chars + ellipsis (1) = at most ~210 chars
    expect((tooltip.textContent ?? "").length).toBeLessThan(220);
  });
});
