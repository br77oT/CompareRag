"""Document registry + on-disk PDF region renderer (slice 16).

The :mod:`benchrag.documents.service` module maps short, stable
``doc_id`` values to the on-disk source PDF path so citation hovers can
fetch a cropped image without leaking absolute paths in URLs. The
:mod:`benchrag.documents.regions` module renders + caches PNG crops of
``(doc_id, page, bbox)`` regions via pypdfium2 (already in the venv
through Docling).
"""

from benchrag.documents.regions import (
    cache_path_for,
    render_pdf_region,
    render_with_cache,
)
from benchrag.documents.service import (
    DocumentNotFoundError,
    doc_id_for_path,
    get_document_path,
    register_document,
)

__all__ = [
    "DocumentNotFoundError",
    "cache_path_for",
    "doc_id_for_path",
    "get_document_path",
    "register_document",
    "render_pdf_region",
    "render_with_cache",
]
