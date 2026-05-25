"""Chunker Protocol + shared types.

Slice 07 promotes chunking from a single class into a strategy package
sitting behind a :class:`Chunker` Protocol. The id format mirrors the
Embedder and Generator axes: ``"<provider>:<json-config>"`` (e.g.
``structure:{"target_tokens":512}``). The config blob is JSON so the
hash that names the content-addressed Qdrant collection (see ADR 0002)
covers chunker parameters automatically.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from benchrag.models.chunk import Chunk

TokenCounter = Callable[[str], int]


@dataclass(frozen=True)
class Section:
    """A logical region of the source document with a heading path and page.

    Slice 16: ``bbox`` is the section's bounding box on the source PDF
    page (``[x0, y0, x1, y1]`` in PDF canvas units, top-left origin) so
    chunks emitted from the section can inherit it for citation hovers.
    The parser fills it in via :func:`benchrag.documents.regions` style
    coordinates; older parsers (or text-only fallbacks) leave it ``None``.
    """

    heading_path: list[str]
    text: str
    page: int | None = None
    bbox: list[float] | None = None


class Chunker(Protocol):
    """Strategy interface for Section[] -> Chunk[] conversion.

    ``chunker_id`` is the canonical ``"<provider>:<json-config>"`` slug
    used to identify the chunker in API requests and in the content-
    addressed collection hash.
    """

    chunker_id: str

    def chunk(
        self, sections: Sequence[Section], source_path: str | None = None
    ) -> list[Chunk]: ...


@dataclass(frozen=True)
class ChunkerEntry:
    """One row in the ingestion-form chunker dropdown.

    Mirrors :class:`benchrag.embedding.EmbedderEntry` / ``GeneratorEntry``.
    Chunkers don't need API keys so the ``available`` field is always
    ``True`` for now; the shape is kept symmetric so the UI can reuse the
    same dropdown component.
    """

    id: str
    label: str
    available: bool = True
    reason: str = ""


_KNOWN_PROVIDERS = ("structure", "fixed", "semantic")


def canonical_config_id(provider: str, config: dict) -> str:
    """Format a ``provider:config`` id with a stable JSON serialisation.

    Sorted keys + compact separators so the same logical config always
    produces the same string — that string is the input to the content-
    addressed collection hash.
    """
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return f"{provider}:{blob}"


def parse_chunker_id(chunker_id: str) -> tuple[str, dict]:
    """Split ``"<provider>:<json-config>"`` into ``(provider, config)``.

    The config blob is JSON-decoded. Unknown providers and malformed JSON
    both raise ``ValueError`` so the API layer can return a 400.
    """
    if ":" not in chunker_id:
        raise ValueError(
            f"invalid chunker id {chunker_id!r}: expected '<provider>:<json-config>'"
        )
    provider, _, raw = chunker_id.partition(":")
    if provider not in _KNOWN_PROVIDERS:
        raise ValueError(
            f"unknown chunker provider {provider!r}; "
            f"expected one of {_KNOWN_PROVIDERS}"
        )
    try:
        config = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid chunker id {chunker_id!r}: config is not valid JSON"
        ) from exc
    if not isinstance(config, dict):
        raise ValueError(
            f"invalid chunker id {chunker_id!r}: config must be a JSON object"
        )
    return provider, config
