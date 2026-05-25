"""Parse a PDF into structure-aware Sections.

Uses Docling for layout-aware parsing (per PRD §Ingestion). Falls back to a
plain-text "treat the whole file as one section" path if Docling is not
installed, so tests that don't touch real PDFs can run without the heavy ML
dependency.
"""

from __future__ import annotations

from pathlib import Path

from benchrag.ingestion.chunker import Section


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

    def flush() -> None:
        nonlocal buf, buf_page
        if buf:
            sections.append(
                Section(heading_path=list(current_path), text="\n\n".join(buf), page=buf_page)
            )
        buf = []
        buf_page = None

    for item in _iterate(doc):
        text = (getattr(item, "text", "") or "").strip()
        if not text:
            continue
        label = getattr(item, "label", "") or ""
        page = _page_of(item)

        if label.startswith("section_header") or label == "title":
            flush()
            level = getattr(item, "level", None) or 1
            current_path = current_path[: level - 1] + [text]
        else:
            if buf_page is None:
                buf_page = page
            buf.append(text)

    flush()
    return sections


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
