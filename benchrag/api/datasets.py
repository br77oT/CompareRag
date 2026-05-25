"""REST endpoints for ``Dataset`` rows.

Per slice 02: ``GET /datasets``, ``POST /datasets``, ``GET /datasets/:id``,
``DELETE /datasets/:id``. Ingestion + query live under
``/datasets/:id/...`` (see :mod:`benchrag.api.ingest_query`).
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from benchrag.datasets.models import Dataset
from benchrag.datasets.service import (
    DatasetNotFoundError,
    DuplicateDatasetNameError,
    create_dataset,
    delete_dataset,
    get_dataset,
    list_datasets,
)
from benchrag.ingestion.runs import list_runs_for_dataset
from benchrag.store.db import connect
from benchrag.vectorstore import VectorStoreRegistry

router = APIRouter(prefix="/datasets")


class CreateDatasetRequest(BaseModel):
    name: str = Field(..., min_length=1)
    corpus_path: str = Field(..., min_length=1)


@router.get("", response_model=list[Dataset])
def list_endpoint() -> list[Dataset]:
    return list_datasets(connect())


@router.post("", response_model=Dataset, status_code=status.HTTP_201_CREATED)
def create_endpoint(req: CreateDatasetRequest) -> Dataset:
    try:
        return create_dataset(connect(), name=req.name, corpus_path=req.corpus_path)
    except DuplicateDatasetNameError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{dataset_id}", response_model=Dataset)
def get_endpoint(dataset_id: int) -> Dataset:
    try:
        return get_dataset(connect(), dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_endpoint(dataset_id: int) -> None:
    conn = connect()
    try:
        get_dataset(conn, dataset_id)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Best-effort cleanup across every IngestionRun's collection in its
    # respective vector store; the SQLite row removal is the source of
    # truth. If a store can't be built (cloud key has rotated away
    # between ingest and delete) we still drop the SQLite row.
    registry = VectorStoreRegistry()
    for run in list_runs_for_dataset(conn, dataset_id):
        try:
            store = registry.build(run.vector_store_id)
            store.delete_collection(run.collection_name)
        except Exception:  # noqa: BLE001 — store may be down or creds missing.
            pass

    delete_dataset(conn, dataset_id)
