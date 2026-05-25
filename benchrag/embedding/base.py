"""Embedder Protocol + shared types.

Slice 06 extracts embedding behind a strategy interface so the dense path
can swap between local BGE, OpenAI, and Cohere backends. All concrete
implementations live next to this file.

The embedder id format mirrors the Generator axis (slice 05):
``"<provider>:<model>"``. :func:`parse_embedder_id` splits on the **first**
colon only — BGE model names contain slashes (``BAAI/bge-small-en-v1.5``)
but the cloud models are simple slugs, so we don't need the multi-colon
handling the generator id parser needs. We still split on the first colon
to keep the contract uniform.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class EmbeddingError(RuntimeError):
    """Top-level embedder failure (HTTP, parse, missing key)."""


@dataclass(frozen=True)
class EmbedResult:
    """Vectors + token usage from a single ``embed_with_usage`` call.

    Slice 08 introduces this so the cost calculator can convert cloud
    embedder usage to dollars at the call boundary. Local backends
    (BGE) report ``prompt_tokens = 0`` — the cost calculator treats
    local providers as free regardless.
    """

    vectors: list[list[float]]
    prompt_tokens: int = 0


class Embedder(Protocol):
    """Strategy interface for text -> vector embeddings.

    Each implementation exposes a stable ``embedder_id`` (the dropdown key)
    and a fixed ``dimension`` so callers can preflight the Qdrant collection.

    Two embed methods: ``embed`` returns just the vector list (the
    slice-06 contract); ``embed_with_usage`` returns the same vectors
    plus the prompt-token count from the provider's billing field
    (slice 08).
    """

    embedder_id: str

    @property
    def dimension(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_with_usage(self, texts: list[str]) -> EmbedResult: ...


@dataclass(frozen=True)
class EmbedderEntry:
    """One row in the ingestion-form dropdown.

    Mirrors :class:`benchrag.generation.GeneratorEntry` — ``reason`` carries
    the human-readable remediation when ``available`` is ``False``.
    """

    id: str
    label: str
    available: bool
    reason: str = ""
    dimension: int = 0


_KNOWN_PROVIDERS = ("bge", "openai", "cohere")


def parse_embedder_id(embedder_id: str) -> tuple[str, str]:
    """Split ``"<provider>:<model>"`` on the first colon.

    Cloud model names don't carry colons today, but we split on the first
    occurrence anyway so the contract stays consistent with the Generator
    id format. Unknown providers raise ``ValueError`` so the registry / API
    layer can return a 400.
    """
    if ":" not in embedder_id:
        raise ValueError(
            f"invalid embedder id {embedder_id!r}: expected '<provider>:<model>'"
        )
    provider, _, model = embedder_id.partition(":")
    if provider not in _KNOWN_PROVIDERS:
        raise ValueError(
            f"unknown embedder provider {provider!r}; "
            f"expected one of {_KNOWN_PROVIDERS}"
        )
    if not model:
        raise ValueError(f"invalid embedder id {embedder_id!r}: missing model name")
    return provider, model
