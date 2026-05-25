"""Embedder strategy interface + three backends (slice 06).

Local BGE (sentence-transformers), OpenAI, and Cohere sit behind the
:class:`Embedder` Protocol. The :class:`EmbedderRegistry` decides which
backends are enabled (cloud: env var present; bge: always) and builds
concrete instances.
"""

from benchrag.embedding.base import (
    EmbedResult,
    Embedder,
    EmbedderEntry,
    EmbeddingError,
    parse_embedder_id,
)
from benchrag.embedding.bge import BGEEmbedder
from benchrag.embedding.cohere import CohereEmbedder, CohereEmbeddingError
from benchrag.embedding.openai import OpenAIEmbedder, OpenAIEmbeddingError
from benchrag.embedding.registry import EmbedderRegistry

__all__ = [
    "BGEEmbedder",
    "CohereEmbedder",
    "CohereEmbeddingError",
    "EmbedResult",
    "Embedder",
    "EmbedderEntry",
    "EmbedderRegistry",
    "EmbeddingError",
    "OpenAIEmbedder",
    "OpenAIEmbeddingError",
    "parse_embedder_id",
]
