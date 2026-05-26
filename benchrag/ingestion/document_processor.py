"""Parse a PDF into structure-aware Sections.

Uses Docling for layout-aware parsing (per PRD §Ingestion). Falls back to a
plain-text "treat the whole file as one section" path if Docling is not
installed, so tests that don't touch real PDFs can run without the heavy ML
dependency.
"""

from __future__ import annotations

from pathlib import Path

from benchrag.chunking import Section


def parse_pdf(path: str | Path) -> list[Section]:
    """Return a list of Sections from a PDF file.

    Each Docling-detected heading group becomes one Section. Text-only fallback
    is used when Docling isn't available.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        return _plaintext_fallback(path)

    converter = DocumentConverter()
    result = converter.convert(str(path))
    return _sections_from_docling(result.document)


def _sections_from_docling(doc) -> list[Section]:
    """Walk Docling's structured representation, grouping content under its heading path."""
    sections: list[Section] = []
    current_path: list[str] = []
    buf: list[str] = []
    buf_page: int | None = None
    buf_bbox: list[float] | None = None

    def flush() -> None:
        nonlocal buf, buf_page, buf_bbox
        if buf:
            sections.append(
                Section(
                    heading_path=list(current_path),
                    text="\n\n".join(buf),
                    page=buf_page,
                    bbox=buf_bbox,
                )
            )
        buf = []
        buf_page = None
        buf_bbox = None

    for item in _iterate(doc):
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        label = getattr(item, "label", "") or ""
        page = _page_of(item)
        bbox = _bbox_of(item, _page_height(doc, page))

        if label.startswith("section_header") or label == "title":
            flush()
            level = getattr(item, "level", None) or 1
            current_path = current_path[: level - 1] + [text]
        else:
            if buf_page is None:
                buf_page = page
            # Union the per-item bboxes that fall on the same page as the
            # first item of the buffer; cross-page items can't share one
            # bbox, so we drop into a "no bbox" state for those sections.
            buf_bbox = _union_bbox(buf_bbox, bbox if page == buf_page else None)
            buf.append(text)

    flush()
    return sections


def _bbox_of(item, page_height: float | None) -> list[float] | None:
    """Extract a top-left-origin ``[x0, y0, x1, y1]`` from a Docling item.

    Docling's ``prov[0].bbox`` is a ``BoundingBox`` with ``l``, ``t``,
    ``r``, ``b`` and a ``coord_origin``. PDF native is BOTTOMLEFT, so
    we convert via ``to_top_left_origin`` using the caller-supplied
    page height (Docling exposes it on ``doc.pages[page_no].size.height``,
    not on the ``prov`` entry itself).
    """
    prov = getattr(item, "prov", None)
    if not prov:
        return None
    try:
        first = prov[0]
        bbox = getattr(first, "bbox", None)
        if bbox is None:
            return None
        to_top_left = getattr(bbox, "to_top_left_origin", None)
        if callable(to_top_left) and page_height is not None:
            bbox = to_top_left(page_height=page_height)
        x0 = float(getattr(bbox, "l"))
        y0 = float(getattr(bbox, "t"))
        x1 = float(getattr(bbox, "r"))
        y1 = float(getattr(bbox, "b"))
        if x1 <= x0 or y1 <= y0:
            return None
        return [x0, y0, x1, y1]
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _page_height(doc, page_no: int | None) -> float | None:
    """Look up ``doc.pages[page_no].size.height`` defensively."""
    if page_no is None:
        return None
    pages = getattr(doc, "pages", None)
    if not pages:
        return None
    try:
        page = pages[page_no] if not hasattr(pages, "get") else pages.get(page_no)
    except (KeyError, TypeError):
        return None
    if page is None:
        return None
    size = getattr(page, "size", None)
    if size is None:
        return None
    height = getattr(size, "height", None)
    try:
        return float(height) if height is not None else None
    except (TypeError, ValueError):
        return None


def _union_bbox(
    acc: list[float] | None, nxt: list[float] | None
) -> list[float] | None:
    """Element-wise min/max union of two bboxes (either may be ``None``)."""
    if acc is None:
        return list(nxt) if nxt is not None else None
    if nxt is None:
        return acc
    return [
        min(acc[0], nxt[0]),
        min(acc[1], nxt[1]),
        max(acc[2], nxt[2]),
        max(acc[3], nxt[3]),
    ]


def _iterate(doc):
    """Yield items from a Docling document across plausible attribute names."""
    for attr in ("texts", "iterate_items", "items"):
        target = getattr(doc, attr, None)
        if callable(target):
            yield from target()
            return
        if target is not None:
            yield from target
            return


def _page_of(item) -> int | None:
    prov = getattr(item, "prov", None)
    if not prov:
        return None
    try:
        return int(prov[0].page_no)
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _plaintext_fallback(path: Path) -> list[Section]:
    text = path.read_text(errors="ignore")
    return [Section(heading_path=[path.stem], text=text, page=1)]
