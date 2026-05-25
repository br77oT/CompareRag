import { useState } from "react";
import { api, type RetrievedChunk } from "@/lib/api";
import { cn } from "@/lib/utils";

type Props = {
  chunk: RetrievedChunk;
  className?: string;
};

/**
 * A citation chip that shows the chunk_id and, on hover, opens a popover
 * with a cropped image of the cited PDF page region (slice 16).
 *
 * The popover lazy-loads the crop on first hover so a page full of
 * citations doesn't kick off N image requests on mount. The endpoint
 * the popover hits is content-addressed and served with immutable
 * Cache-Control headers, so a second hover gets the crop from the
 * browser cache without a server round trip.
 *
 * Chunks without ``doc_id`` + ``bbox`` (legacy data ingested before
 * slice 16) fall back to a short text snippet — the AC explicitly
 * calls this out.
 */
export function CitationChip({ chunk, className }: Props) {
  const [open, setOpen] = useState(false);
  const [hasOpened, setHasOpened] = useState(false);

  const canCrop =
    chunk.doc_id !== null &&
    chunk.bbox !== null &&
    chunk.bbox !== undefined &&
    chunk.bbox.length === 4 &&
    chunk.page !== null;

  function show() {
    setOpen(true);
    setHasOpened(true);
  }

  return (
    <span className={cn("relative inline-block", className)}>
      <button
        type="button"
        onMouseEnter={show}
        onMouseLeave={() => setOpen(false)}
        onFocus={show}
        onBlur={() => setOpen(false)}
        className="font-mono text-xs underline decoration-dotted underline-offset-2 hover:text-blue-700"
        aria-label={`citation ${chunk.chunk_id}`}
      >
        {chunk.chunk_id}
      </button>
      {open && (
        <span
          role="tooltip"
          aria-label={`citation preview ${chunk.chunk_id}`}
          className="absolute left-0 top-full z-10 mt-1 w-72 rounded border border-slate-200 bg-white p-2 text-xs shadow-lg"
        >
          {canCrop && hasOpened ? (
            <img
              src={api.pdfRegionUrl(
                chunk.doc_id as string,
                chunk.page as number,
                chunk.bbox as number[],
              )}
              alt={`page ${chunk.page} region for ${chunk.chunk_id}`}
              className="block w-full"
              loading="lazy"
            />
          ) : (
            <span className="block text-slate-600">
              {chunk.text.slice(0, 200)}
              {chunk.text.length > 200 ? "…" : ""}
            </span>
          )}
        </span>
      )}
    </span>
  );
}
