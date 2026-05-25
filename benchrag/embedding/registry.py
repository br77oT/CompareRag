"""Embedder registry — what's available, how to build it.

Mirrors :class:`benchrag.generation.ProviderRegistry` so the same UI
pattern (dropdown with disabled rows + remediation reason) works on the
ingestion form. Cloud rows are gated on env vars; local BGE rows are
always available because the model is lazy-loaded on the first embed
call.

The catalogue is a short hard-coded list for now. Slice 07's content-
addressed-collection planner will narrow these via the ingestion config
UI.
"""

from __future__ import annotations

import os

from benchrag.embedding.base import (
    Embedder,
    EmbedderEntry,
    EmbeddingError,
    parse_embedder_id,
)
from benchrag.embedding.bge import BGEEmbedder
from benchrag.embedding.cohere import CohereEmbedder, _COHERE_DIMENSIONS
from benchrag.embedding.openai import OpenAIEmbedder, _OPENAI_DIMENSIONS

# Local BGE catalogue — two sizes per the ticket spec.
_DEFAULT_BGE_MODELS: tuple[str, ...] = (
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-large-en-v1.5",
)
_BGE_DIMENSIONS = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-large-en-v1.5": 1024,
}

# Cloud catalogues kept short — one representative model per provider per
# the ticket spec. Operators can hand-build other models via the API.
_DEFAULT_OPENAI_MODELS: tuple[str, ...] = (
    "text-embedding-3-small",
    "text-embedding-3-large",
)
_DEFAULT_COHERE_MODELS: tuple[str, ...] = ("embed-english-v3.0",)


class EmbedderRegistry:
    """Compute embedder availability and build concrete instances.

    Both inputs are injectable so unit tests can drive the registry without
    touching real env state.
    """

    def __init__(
        self,
        *,
        env: dict[str, str] | None = None,
        bge_models: tuple[str, ...] = _DEFAULT_BGE_MODELS,
        openai_models: tuple[str, ...] = _DEFAULT_OPENAI_MODELS,
        cohere_models: tuple[str, ...] = _DEFAULT_COHERE_MODELS,
    ):
        self._env = env if env is not None else dict(os.environ)
        self._bge_models = bge_models
        self._openai_models = openai_models
        self._cohere_models = cohere_models

    def available(self) -> list[EmbedderEntry]:
        entries: list[EmbedderEntry] = []
        for model in self._bge_models:
            entries.append(
                EmbedderEntry(
                    id=f"bge:{model}",
                    label=f"bge:{model}",
                    available=True,
                    dimension=_BGE_DIMENSIONS.get(model, 0),
                )
            )
        openai_key = self._env.get("OPENAI_API_KEY") or ""
        for model in self._openai_models:
            gid = f"openai:{model}"
            if openai_key:
                entries.append(
                    EmbedderEntry(
                        id=gid,
                        label=gid,
                        available=True,
                        dimension=_OPENAI_DIMENSIONS.get(model, 0),
                    )
                )
            else:
                entries.append(
                    EmbedderEntry(
                        id=gid,
                        label=gid,
                        available=False,
                        reason="set OPENAI_API_KEY to enable",
                        dimension=_OPENAI_DIMENSIONS.get(model, 0),
                    )
                )
        cohere_key = self._env.get("COHERE_API_KEY") or ""
        for model in self._cohere_models:
            gid = f"cohere:{model}"
            if cohere_key:
                entries.append(
                    EmbedderEntry(
                        id=gid,
                        label=gid,
                        available=True,
                        dimension=_COHERE_DIMENSIONS.get(model, 0),
                    )
                )
            else:
                entries.append(
                    EmbedderEntry(
                        id=gid,
                        label=gid,
                        available=False,
                        reason="set COHERE_API_KEY to enable",
                        dimension=_COHERE_DIMENSIONS.get(model, 0),
                    )
                )
        return entries

    def build(self, embedder_id: str) -> Embedder:
        provider, model = parse_embedder_id(embedder_id)
        if provider == "bge":
            return BGEEmbedder(model_name=model)
        if provider == "openai":
            key = self._env.get("OPENAI_API_KEY") or ""
            if not key:
                raise EmbeddingError(
                    f"cannot build {embedder_id}: OPENAI_API_KEY is not set"
                )
            return OpenAIEmbedder(model=model, api_key=key)
        if provider == "cohere":
            key = self._env.get("COHERE_API_KEY") or ""
            if not key:
                raise EmbeddingError(
                    f"cannot build {embedder_id}: COHERE_API_KEY is not set"
                )
            return CohereEmbedder(model=model, api_key=key)
        raise EmbeddingError(f"unknown provider in embedder id: {embedder_id}")
