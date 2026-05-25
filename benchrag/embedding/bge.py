"""Local BGE embedder via ``sentence-transformers``.

Wraps :class:`sentence_transformers.SentenceTransformer` behind the
:class:`~benchrag.embedding.base.Embedder` Protocol. The model is
lazy-loaded and cached at module scope so multiple ``BGEEmbedder``
instances pointing at the same model share weights — important because
slice 06's registry hands out fresh instances per-build.

Tests monkeypatch :func:`_load_bge_model` to avoid downloading real
weights; production code should never touch that indirection.
"""

from __future__ import annotations

from functools import lru_cache

from benchrag.embedding.base import EmbedResult

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


@lru_cache(maxsize=4)
def _load_bge_model(model_name: str):
    """Lazy-load a sentence-transformers model. Monkeypatched by tests."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class BGEEmbedder:
    """Local BGE embedder. Satisfies the :class:`Embedder` Protocol."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.embedder_id = f"bge:{model_name}"
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._dim = _load_bge_model(self.model_name).get_sentence_embedding_dimension()
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_with_usage(texts).vectors

    def embed_with_usage(self, texts: list[str]) -> EmbedResult:
        if not texts:
            return EmbedResult(vectors=[], prompt_tokens=0)
        model = _load_bge_model(self.model_name)
        vectors = model.encode(texts, normalize_embeddings=True).tolist()
        # Local backends are free; we report 0 tokens so the cost
        # calculator naturally returns $0.
        return EmbedResult(vectors=vectors, prompt_tokens=0)
