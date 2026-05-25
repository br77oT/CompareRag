"""``GET /pdf/{doc_id}/page/{n}/region?bbox=...`` — cropped PDF page PNG.

Backs the citation hover popovers from slice 16. The handler is a thin
wrapper around :mod:`benchrag.documents.regions` plus a one-row lookup
in the ``documents`` table to resolve ``doc_id`` to the on-disk PDF
path. Per PRD §Testing Decisions, thin routes get smoke tests at most.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from benchrag.documents.regions import render_with_cache
from benchrag.documents.service import get_document_path
from benchrag.store.db import connect

router = APIRouter(prefix="/pdf")


@router.get("/{doc_id}/page/{page}/region")
def get_pdf_region(
    doc_id: str,
    page: int,
    bbox: str = Query(
        ..., description="``x0,y0,x1,y1`` in PDF canvas units (top-left origin)"
    ),
) -> FileResponse:
    """Return a PNG crop of the requested page region.

    Failure modes the React side needs to handle:

    - ``404`` — unknown ``doc_id`` (not in the documents table)
    - ``404`` — registered source PDF is missing from disk
    - ``400`` — malformed ``bbox`` query string or out-of-bounds region
    """
    parts = bbox.split(",")
    if len(parts) != 4:
        raise HTTPException(
            status_code=400,
            detail=f"bbox must be 'x0,y0,x1,y1'; got {bbox!r}",
        )
    try:
        bbox_floats = [float(p) for p in parts]
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"bbox values must be numeric: {exc}"
        ) from exc

    source = get_document_path(connect(), doc_id)
    if source is None:
        raise HTTPException(status_code=404, detail=f"unknown doc_id {doc_id!r}")
    if not Path(source).exists():
        raise HTTPException(
            status_code=404,
            detail=f"source PDF for {doc_id!r} is missing on disk",
        )

    try:
        path = render_with_cache(
            doc_id=doc_id,
            pdf_path=source,
            page=page,
            bbox=bbox_floats,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return FileResponse(
        path,
        media_type="image/png",
        # Cache hint for the browser so a second hover doesn't even hit the
        # server. Crops are content-addressed by (doc_id, page, bbox) so
        # we can mark them as immutable.
        headers={"Cache-Control": "public, max-age=86400, immutable"},
    )
