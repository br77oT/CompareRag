"""Top-level router aggregation.

Each slice attaches its own router here; the walking skeleton has just one.
"""

from __future__ import annotations

from fastapi import APIRouter

from benchrag.api.ingest_query import router as ingest_query_router

api_router = APIRouter()
api_router.include_router(ingest_query_router, tags=["ingest_query"])
