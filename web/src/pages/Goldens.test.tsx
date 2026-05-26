import { render, screen } from "@testing-library/react";
import { Goldens } from "./Goldens";

describe("Goldens page", () => {
  it("renders the placeholder empty state pointing at #09 and #17", () => {
    render(
      <Goldens dataset={{ id: 7, name: "ds-7", corpus_path: "/p", created_at: 1, embedder: "" }} />,
    );
    expect(screen.getByRole("heading", { level: 1, name: /^goldens$/i })).toBeInTheDocument();
    expect(screen.getByText(/no goldens yet/i)).toBeInTheDocument();
    expect(screen.getByText(/#09/)).toBeInTheDocument();
    expect(screen.getByText(/#17/)).toBeInTheDocument();
  });

  it("shows the active dataset name so the operator knows the scope", () => {
    render(
      <Goldens
        dataset={{ id: 7, name: "transformers-papers", corpus_path: "/p", created_at: 1, embedder: "" }}
      />,
    );
    expect(screen.getByText(/transformers-papers/i)).toBeInTheDocument();
  });
});
