"""OpenAI embedder via ``/v1/embeddings``.

OpenAI's text-embedding-3 family returns ``{"data": [{"embedding": [...]}, ...]}``
with a fixed dimension per model (1536 for ``small``, 3072 for ``large``).
We hard-code the dimensions rather than infer from a probe call — they are
documented and don't change per-request.
"""

from __future__ import annotations

import httpx

from benchrag.embedding.base import EmbedResult, EmbeddingError

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com"

# Published dimensions per OpenAI's docs (Embeddings v3 family).
_OPENAI_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    # Ada-002 is the legacy model; keep it routable in case operators rely on
    # an existing collection ingested with it.
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbeddingError(EmbeddingError):
    """OpenAI HTTP / parse failure."""


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = OPENAI_DEFAULT_BASE_URL,
        client: httpx.Client | None = None,
        timeout_s: float = 120.0,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.embedder_id = f"openai:{model}"
        self._client = client
        self._timeout_s = timeout_s

    @property
    def dimension(self) -> int:
        try:
            return _OPENAI_DIMENSIONS[self.model]
        except KeyError as exc:
            raise OpenAIEmbeddingError(
                f"unknown OpenAI embedding model {self.model!r}; "
                f"expected one of {sorted(_OPENAI_DIMENSIONS)}"
            ) from exc

    def _http(self) -> httpx.Client | type[httpx]:
        return self._client if self._client is not None else httpx

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.embed_with_usage(texts).vectors

    def embed_with_usage(self, texts: list[str]) -> EmbedResult:
        if not texts:
            return EmbedResult(vectors=[], prompt_tokens=0)
        url = f"{self.base_url}/v1/embeddings"
        payload = {"model": self.model, "input": texts}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = self._http().post(
                url, json=payload, headers=headers, timeout=self._timeout_s
            )
        except httpx.HTTPError as exc:
            raise OpenAIEmbeddingError(
                f"failed to reach OpenAI at {url}: {exc}"
            ) from exc
        if resp.status_code >= 400:
            raise OpenAIEmbeddingError(f"openai {resp.status_code}: {resp.text}")
        try:
            data = resp.json()
            vectors = [row["embedding"] for row in data["data"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise OpenAIEmbeddingError(
                f"malformed OpenAI embeddings response: {exc}"
            ) from exc
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        return EmbedResult(vectors=vectors, prompt_tokens=prompt_tokens)
