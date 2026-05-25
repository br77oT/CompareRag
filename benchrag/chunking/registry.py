"""Chunker registry — what's available, how to build it.

Mirrors :class:`benchrag.embedding.EmbedderRegistry` so the ingestion
form dropdown can render rows uniformly. Chunkers have no API-key gating
so every default row is available; the registry's main job is to map an
``"<provider>:<json-config>"`` id to a concrete instance.

The default catalogue is a short hard-coded list of representative
configurations (one per provider, plus a second StructureAware variant
at a smaller chunk size). The sweep planner in slice 12 will expose a
broader range; for the standalone ingestion form three to four rows are
enough to demonstrate the axis.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from benchrag.chunking.base import (
    Chunker,
    ChunkerEntry,
    TokenCounter,
    canonical_config_id,
    parse_chunker_id,
)
from benchrag.chunking.fixed import FixedTokenChunker
from benchrag.chunking.semantic import SemanticChunker
from benchrag.chunking.structure import StructureAwareChunker

_DEFAULT_VARIANTS: tuple[tuple[str, dict], ...] = (
    ("structure", {"target_tokens": 512}),
    ("structure", {"target_tokens": 256}),
    ("fixed", {"size": 512, "overlap": 64}),
    ("semantic", {"max_tokens": 512}),
)


class ChunkerRegistry:
    """Compute chunker availability and build concrete instances.

    ``token_counter_factory`` is injectable so the FastAPI layer can plumb
    tiktoken in once and tests can fall back to the default whitespace
    counter without setting anything up.
    """

    def __init__(
        self,
        *,
        variants: Sequence[tuple[str, dict]] = _DEFAULT_VARIANTS,
        token_counter_factory: Callable[[], TokenCounter] | None = None,
    ):
        self._variants = tuple(variants)
        self._token_counter_factory = token_counter_factory

    def available(self) -> list[ChunkerEntry]:
        entries: list[ChunkerEntry] = []
        for provider, config in self._variants:
            cid = canonical_config_id(provider, config)
            entries.append(ChunkerEntry(id=cid, label=cid))
        return entries

    def build(self, chunker_id: str) -> Chunker:
        provider, config = parse_chunker_id(chunker_id)
        counter = self._token_counter_factory() if self._token_counter_factory else None
        if provider == "structure":
            return StructureAwareChunker(
                target_tokens=int(config.get("target_tokens", 512)),
                token_counter=counter,
            )
        if provider == "fixed":
            return FixedTokenChunker(
                size=int(config.get("size", 512)),
                overlap=int(config.get("overlap", 64)),
                token_counter=counter,
            )
        if provider == "semantic":
            return SemanticChunker(
                max_tokens=int(config.get("max_tokens", 512)),
                token_counter=counter,
            )
        # parse_chunker_id should have caught this — defence in depth.
        raise ValueError(f"unknown chunker provider in id: {chunker_id}")
