"""REST endpoint listing available Embedder backends for the dropdown.

Each row is computed by :class:`benchrag.embedding.EmbedderRegistry`:

- ``id`` — ``"<provider>:<model>"`` passed as the ``embedder`` field on
  ``POST /datasets/:id/ingest``
- ``available`` — true if the cloud key is set (cloud) or unconditionally
  (bge: local, lazy-loaded)
- ``reason`` — human-readable hint when ``available`` is false
- ``dimension`` — vector dimension for the model (so the UI can preview
  the collection size)
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from benchrag.embedding import EmbedderRegistry

router = APIRouter(prefix="/embedders")


class EmbedderOut(BaseModel):
    id: str
    label: str
    available: bool
    reason: str = ""
    dimension: int = 0


@router.get("", response_model=list[EmbedderOut])
def list_embedders() -> list[EmbedderOut]:
    reg = EmbedderRegistry()
    return [
        EmbedderOut(
            id=e.id,
            label=e.label,
            available=e.available,
            reason=e.reason,
            dimension=e.dimension,
        )
        for e in reg.available()
    ]
