"""Sparse vector type + a lightweight hashed BM25-ish encoder.

This is the encoder used until slice 04 graduates to a corpus-IDF aware
implementation. It tokenises text into lowercased word-ish runs, hashes each
token into a fixed-size bucket, and emits per-token weights:

- ``encode_doc``: ``1 + log(tf)`` per bucket (saturating term frequency).
- ``encode_query``: ``1.0`` per bucket (one-hot over present terms).

It is a TF-only approximation of BM25 — adequate to exercise Qdrant's sparse
search code path, the Retriever strategy interface, and RRF fusion, but not
a faithful BM25 ranker. Replacing this with a corpus-IDF encoder (fastembed
``Qdrant/bm25`` or hand-rolled) is a follow-up; the retrieval layer above
doesn't need to change.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from pydantic import BaseModel, Field

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


class SparseVector(BaseModel):
    """A sparse vector as Qdrant expects it — index/value parallel arrays."""

    indices: list[int] = Field(default_factory=list)
    values: list[float] = Field(default_factory=list)


def _tokenise(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def _bucket(token: str, num_buckets: int) -> int:
    return int(hashlib.sha1(token.encode("utf-8")).hexdigest()[:12], 16) % num_buckets


class HashedBM25Encoder:
    """Tokeniser + hashing scheme shared by ingest and query.

    ``num_buckets`` is the sparse dimensionality. Collisions are tolerated;
    Qdrant treats sparse vectors as bag-of-buckets and computes dot products.
    """

    def __init__(self, num_buckets: int = 65536):
        self.num_buckets = num_buckets

    def encode_doc(self, text: str) -> SparseVector:
        tokens = _tokenise(text)
        if not tokens:
            return SparseVector(indices=[], values=[])
        counts = Counter(_bucket(t, self.num_buckets) for t in tokens)
        indices = list(counts.keys())
        values = [1.0 + math.log(counts[i]) for i in indices]
        return SparseVector(indices=indices, values=values)

    def encode_query(self, text: str) -> SparseVector:
        tokens = _tokenise(text)
        if not tokens:
            return SparseVector(indices=[], values=[])
        buckets = {_bucket(t, self.num_buckets) for t in tokens}
        indices = sorted(buckets)
        values = [1.0] * len(indices)
        return SparseVector(indices=indices, values=values)
