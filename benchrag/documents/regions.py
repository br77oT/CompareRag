"""Crop a bbox region of a PDF page to a PNG, with a disk cache.

Citation hovers (slice 16) call this at request time. The renderer uses
``pypdfium2`` (already in the venv via Docling) so no new dependency is
needed. Bboxes are expressed in PDF canvas units (points) with a
**top-left origin** so the same coordinate frame the React UI hands us
matches Docling's default ``CoordOrigin.TOPLEFT``.

The cache key is ``sha1(doc_id|page|bbox)`` — the same hover never
re-renders. Cache root defaults to ``data/pdf_crops/`` (gitignored).
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

DEFAULT_CACHE_ROOT = Path("data/pdf_crops")


def _bbox_key(bbox: list[float]) -> str:
    if len(bbox) != 4:
        raise ValueError(f"bbox must be 4 floats; got {bbox!r}")
    # Round to 4 decimals so float jitter doesn't fragment the cache.
    rounded = [round(float(v), 4) for v in bbox]
    return ",".join(f"{v:.4f}" for v in rounded)


def cache_path_for(
    doc_id: str,
    page: int,
    bbox: list[float],
    *,
    root: Path | str = DEFAULT_CACHE_ROOT,
) -> Path:
    """Deterministic on-disk PNG path for a region.

    Different (doc_id, page, bbox) tuples produce different paths;
    identical tuples always resolve to the same path so repeated hovers
    can short-circuit to ``Path.exists()``.
    """
    key = f"{doc_id}|{page}|{_bbox_key(bbox)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:24]
    return Path(root) / f"{doc_id}_p{page}_{digest}.png"


def render_pdf_region(pdf_path: str, page: int, bbox: list[float]) -> bytes:
    """Rasterise the bbox region of ``page`` to PNG bytes.

    ``bbox`` is ``[x0, y0, x1, y1]`` in PDF canvas units with **top-left
    origin** — y0 measures from the top of the page. Internally we
    convert to pypdfium2's per-border crop tuple (left, bottom, right,
    top) which is what its ``PdfPage.render`` consumes.
    """
    if len(bbox) != 4:
        raise ValueError(f"bbox must be 4 floats; got {bbox!r}")
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"bbox must be a positive rectangle; got {bbox!r}")

    p = Path(pdf_path)
    if not p.exists():
        raise FileNotFoundError(pdf_path)

    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(p))
    try:
        if page < 1 or page > len(doc):
            raise ValueError(f"page {page} out of range (1..{len(doc)})")
        pdf_page = doc[page - 1]
        try:
            width, height = pdf_page.get_size()
            # Bbox sanity-check before we hand it to pdfium, which would
            # otherwise silently clamp and produce a confusing crop.
            if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
                raise ValueError(
                    f"bbox {bbox!r} falls outside page bounds "
                    f"({width:.1f} x {height:.1f})"
                )
            # pypdfium2 crop = amount to cut off (left, bottom, right, top).
            # Convert from top-left origin to per-border insets.
            crop = (x0, height - y1, width - x1, y0)
            # scale=2 gives a ~144 DPI render — sharp enough for hover popovers
            # without blowing up the cache size.
            bitmap = pdf_page.render(scale=2, crop=crop)
            pil_image = bitmap.to_pil()
            buf = io.BytesIO()
            pil_image.save(buf, format="PNG")
            return buf.getvalue()
        finally:
            pdf_page.close()
    finally:
        doc.close()


def render_with_cache(
    *,
    doc_id: str,
    pdf_path: str,
    page: int,
    bbox: list[float],
    cache_root: Path | str = DEFAULT_CACHE_ROOT,
) -> Path:
    """Render the region (or return the cached file), returning the on-disk path.

    Hovers that miss the cache pay the rasterisation cost once; everyone
    after that gets ``Path.exists()``-fast lookups.
    """
    # Look up the renderer via the module so monkeypatched test doubles
    # can intercept it.
    from benchrag.documents import regions as _self

    target = cache_path_for(doc_id, page, bbox, root=cache_root)
    if target.exists():
        return target
    data = _self.render_pdf_region(pdf_path, page, bbox)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target
