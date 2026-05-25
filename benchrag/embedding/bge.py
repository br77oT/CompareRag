"""Local BGE embedder. Wraps sentence-transformers for the walking skeleton.

Slice 06 promotes this to an Embedder interface with cloud siblings; for now
we expose ``embed`` and ``dimension`` directly.
"""

from __future__ import annotations

from functools import lru_cache

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DIM = 384  # bge-small fixed dimension


@lru_cache(maxsize=2)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class BGEEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._dim: int | None = None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            self._dim = _load(self.model_name).get_sentence_embedding_dimension()
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = _load(self.model_name)
        return model.encode(texts, normalize_embeddings=True).tolist()
