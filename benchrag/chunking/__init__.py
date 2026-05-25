"""Chunker strategy interface + three backends (slice 07).

StructureAwareChunker (from slice 01), FixedTokenChunker (sliding window
baseline), and SemanticChunker (paragraph-budget merger) sit behind a
single :class:`Chunker` Protocol. The :class:`ChunkerRegistry` lists
what's available and builds concrete instances by id; ids are the input
to the content-addressed Qdrant collection hash (see ADR 0002).
"""

from benchrag.chunking.base import (
    Chunker,
    ChunkerEntry,
    Section,
    TokenCounter,
    canonical_config_id,
    parse_chunker_id,
)
from benchrag.chunking.fixed import FixedTokenChunker
from benchrag.chunking.registry import ChunkerRegistry
from benchrag.chunking.semantic import SemanticChunker
from benchrag.chunking.structure import StructureAwareChunker

__all__ = [
    "Chunker",
    "ChunkerEntry",
    "ChunkerRegistry",
    "FixedTokenChunker",
    "Section",
    "SemanticChunker",
    "StructureAwareChunker",
    "TokenCounter",
    "canonical_config_id",
    "parse_chunker_id",
]
