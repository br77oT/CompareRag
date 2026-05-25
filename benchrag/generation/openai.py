"""OpenAI generator via the official ``/v1/chat/completions`` endpoint."""

from __future__ import annotations

import httpx

from benchrag.generation.base import (
    GeneratedResponse,
    GenerationError,
    parse_openai_chat_response,
)

OPENAI_DEFAULT_BASE_URL = "https://api.openai.com"


class OpenAIGenerationError(GenerationError):
    """OpenAI HTTP / parse failure."""


class OpenAIGenerator:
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
        self.generator_id = f"openai:{model}"
        self._client = client
        self._timeout_s = timeout_s

    def _http(self) -> httpx.Client | type[httpx]:
        return self._client if self._client is not None else httpx

    def chat(self, messages: list[dict], **_kwargs) -> GeneratedResponse:
        url = f"{self.base_url}/v1/chat/completions"
        payload = {"model": self.model, "messages": messages, "temperature": 0.2}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            resp = self._http().post(
                url, json=payload, headers=headers, timeout=self._timeout_s
            )
        except httpx.HTTPError as exc:
            raise OpenAIGenerationError(
                f"failed to reach OpenAI at {url}: {exc}"
            ) from exc
        if resp.status_code >= 400:
            raise OpenAIGenerationError(f"openai {resp.status_code}: {resp.text}")
        return parse_openai_chat_response(
            resp.json(), model=self.model, generator_id=self.generator_id
        )
