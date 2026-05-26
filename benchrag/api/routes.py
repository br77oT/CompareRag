"""Top-level router aggregation."""

from __future__ import annotations

from fastapi import APIRouter

from benchrag.api.chunkers import router as chunkers_router
from benchrag.api.datasets import router as datasets_router
from benchrag.api.dimensions import router as dimensions_router
from benchrag.api.embedders import router as embedders_router
from benchrag.api.evals import router as evals_router
from benchrag.api.generators import router as generators_router
from benchrag.api.goldens import router as goldens_router
from benchrag.api.ingest_query import router as ingest_query_router
from benchrag.api.pdf_regions import router as pdf_regions_router
from benchrag.api.sweeps import router as sweeps_router
from benchrag.api.traces import router as traces_router
from benchrag.api.vector_stores import router as vector_stores_router

api_router = APIRouter()
api_router.include_router(datasets_router, tags=["datasets"])
api_router.include_router(ingest_query_router, tags=["ingest_query"])
api_router.include_router(traces_router, tags=["traces"])
api_router.include_router(generators_router, tags=["generators"])
api_router.include_router(embedders_router, tags=["embedders"])
api_router.include_router(chunkers_router, tags=["chunkers"])
api_router.include_router(vector_stores_router, tags=["vector_stores"])
api_router.include_router(pdf_regions_router, tags=["pdf_regions"])
api_router.include_router(evals_router, tags=["evals"])
api_router.include_router(goldens_router, tags=["goldens"])
api_router.include_router(dimensions_router, tags=["dimensions"])
api_router.include_router(sweeps_router, tags=["sweeps"])
