"""REST endpoint listing available Chunker variants for the dropdown.

Each row is computed by :class:`benchrag.chunking.ChunkerRegistry`. The
``id`` (``"<provider>:<json-config>"``) is what the ingestion form sends
back on ``POST /datasets/:id/ingest``; it also feeds the content-
addressed Qdrant collection hash so different chunker configurations
land in distinct collections.
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from benchrag.chunking import ChunkerRegistry

router = APIRouter(prefix="/chunkers")


class ChunkerOut(BaseModel):
    id: str
    label: str
    available: bool = True
    reason: str = ""


@router.get("", response_model=list[ChunkerOut])
def list_chunkers() -> list[ChunkerOut]:
    return [
        ChunkerOut(id=e.id, label=e.label, available=e.available, reason=e.reason)
        for e in ChunkerRegistry().available()
    ]
