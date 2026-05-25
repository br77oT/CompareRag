"""Cohere embedder via ``/v1/embed``.

Cohere v3 embed requires an ``input_type`` argument. For slice 06 we use
``"search_document"`` on every call — symmetric retrieval where queries
and chunks share the same input_type. Quality is suboptimal relative to
the ``search_document`` / ``search_query`` split documented by Cohere, but
the architecture (one ``embed(texts)`` method) stays simple. A future
slice can add ``embed_query`` if Cohere ranks badly in evals.
"""

from __future__ import annotations

import httpx

from benchrag.embedding.base import EmbedResult, EmbeddingError

COHERE_DEFAULT_BASE_URL = "https://api.cohere.com"

# Published dimensions per Cohere's docs.
_COHERE_DIMENSIONS = {
    "embed-english-v3.0": 1024,
    "embed-multilingual-v3.0": 1024,
    "embed-english-light-v3.0": 384,
    "embed-multilingual-light-v3.0": 384,
}


class CohereEmbeddingError(EmbeddingError):
    """Cohere HTTP / parse failure."""


class CohereEmbedder:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = COHERE_DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
        timeout_s: float = 120.0,
        input_type: str = "search_document",
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.embedder_id = f"cohere:{model}"
        self.input_type = input_type
        self._client = client
        self._timeout_s = timeout_s

    @property
    def dimension(self) -> int:
        try:
            return _COHERE_DIMENSIONS[self.model]
        except KeyError as exc:
            raise CohereEmbeddingError(
                f"unknown Cohere embedding model {self.model!r}; "
                f"expected one of {sorted(_COHERE_DIMENSIONS)}"
            ) from exc

    def _http(self) -> httpx.Client | type[httpx]:
        return self._client if self._client is not None else httpx

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_with_usage(texts).vectors

    def embed_with_usage(self, texts: list[str]) -> EmbedResult:
        if not texts:
            return EmbedResult(vectors=[], prompt_tokens=0)
        url = f"{self.base_url}/v1/embed"
        payload = {
            "model": self.model,
            "texts": texts,
            "input_type": self.input_type,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = self._http().post(
                url, json=payload, headers=headers, timeout=self._timeout_s
            )
        except httpx.HTTPError as exc:
            raise CohereEmbeddingError(
                f"failed to reach Cohere at {url}: {exc}"
            ) from exc
        if resp.status_code >= 400:
            raise CohereEmbeddingError(f"cohere {resp.status_code}: {resp.text}")
        try:
            data = resp.json()
            vectors = list(data["embeddings"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CohereEmbeddingError(
                f"malformed Cohere embeddings response: {exc}"
            ) from exc
        # Cohere returns billed token counts under ``meta.billed_units``.
        meta = data.get("meta") or {}
        billed = meta.get("billed_units") or {}
        prompt_tokens = int(billed.get("input_tokens") or 0)
        return EmbedResult(vectors=vectors, prompt_tokens=prompt_tokens)
