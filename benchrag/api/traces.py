"""REST endpoint for fetching a single Trace row.

Trace rows are written by the query endpoint
(:mod:`benchrag.api.ingest_query`); this router only exposes a read path.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from benchrag.store.db import connect
from benchrag.traces.models import Trace
from benchrag.traces.service import TraceNotFoundError, get_trace

router = APIRouter(prefix="/traces")


@router.get("/{trace_id}", response_model=Trace)
def get_endpoint(trace_id: int) -> Trace:
    try:
        return get_trace(connect(), trace_id)
    except TraceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
