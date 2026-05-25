"""REST endpoint listing available Generator backends for the dropdown.

Each row is computed by :class:`benchrag.generation.ProviderRegistry`:

- ``id`` — ``"<provider>:<model>"`` passed back as the ``generator`` field on
  ``POST /datasets/:id/query``
- ``available`` — true if the cloud key is set (cloud) or the model is in the
  local Ollama tag list (ollama)
- ``reason`` — human-readable hint when ``available`` is false
  (e.g. "set OPENAI_API_KEY to enable")
"""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from benchrag.generation import ProviderRegistry

router = APIRouter(prefix="/generators")


class GeneratorOut(BaseModel):
    id: str
    label: str
    available: bool
    reason: str = ""


@router.get("", response_model=list[GeneratorOut])
def list_generators() -> list[GeneratorOut]:
    reg = ProviderRegistry()
    return [
        GeneratorOut(id=e.id, label=e.label, available=e.available, reason=e.reason)
        for e in reg.available()
    ]
