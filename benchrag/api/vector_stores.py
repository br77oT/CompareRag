"""REST endpoint listing available VectorStore backends for the dropdown.

Each row is computed by :class:`benchrag.vectorstore.VectorStoreRegistry`:

- ``id`` — ``"local_qdrant" | "qdrant_cloud" | "pinecone"`` passed as the
  ``vector_store`` field on ``POST /datasets/:id/ingest`` (and
  ``/query``)
- ``available`` — true if the relevant env vars are set (cloud) or
  unconditionally (local_qdrant: assumed to be running via docker
  compose)
- ``reason`` — human-readable hint when ``available`` is false
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from benchrag.vectorstore import VectorStoreRegistry

router = APIRouter(prefix="/vector_stores")


class VectorStoreOut(BaseModel):
    id: str
    label: str
    available: bool
    reason: str = ""


@router.get("", response_model=list[VectorStoreOut])
def list_vector_stores() -> list[VectorStoreOut]:
    reg = VectorStoreRegistry()
    return [
        VectorStoreOut(
            id=e.id, label=e.label, available=e.available, reason=e.reason
        )
        for e in reg.available()
    ]
