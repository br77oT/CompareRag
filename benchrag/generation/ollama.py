"""Ollama generator via its OpenAI-compatible ``/v1/chat/completions`` endpoint.

Two surfaces:

- ``OllamaGenerator`` — slice 05's :class:`~benchrag.generation.base.Generator`
  implementation. Verifies the model is pulled before each call so missing
  models surface as a structured error with an ``ollama pull`` hint rather
  than a 404.
- ``chat(...)`` — slice-01 free function kept for the existing fake-pipeline
  smoke tests. Internally delegates to :class:`OllamaGenerator`.
"""

from __future__ import annotations

import httpx

from benchrag.generation.base import (
    GeneratedResponse,
    GenerationError,
    parse_openai_chat_response,
)
from benchrag.settings import settings


class OllamaGenerationError(GenerationError):
    """Raised when Ollama returns a non-2xx response."""


class OllamaModelMissingError(OllamaGenerationError):
    """Raised when the requested model isn't present in the local Ollama instance."""


def list_ollama_models(
    *, base_url: str | None = None, client: httpx.Client | None = None
) -> list[str]:
    """Return the names of models present in the local Ollama tag list.

    Used by the registry to flip the dropdown's available-state and by
    :class:`OllamaGenerator` to verify the requested model before calling
    chat. Network failures are swallowed (returns ``[]``) so the dropdown
    still renders when Ollama isn't running — the entry just shows as
    unavailable.
    """
    url = (base_url or settings.ollama_url).rstrip("/") + "/api/tags"
    try:
        c = client or httpx
        resp = c.get(url, timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError):
        return []
    return [m.get("name") for m in (data.get("models") or []) if m.get("name")]


class OllamaGenerator:
    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        client: httpx.Client | None = None,
        timeout_s: float = 120.0,
    ):
        self.model = model
        self.base_url = (base_url or settings.ollama_url).rstrip("/")
        self.generator_id = f"ollama:{model}"
        self._client = client
        self._timeout_s = timeout_s

    def _http(self) -> httpx.Client | type[httpx]:
        return self._client if self._client is not None else httpx

    def _verify_model_pulled(self) -> None:
        names = list_ollama_models(base_url=self.base_url, client=self._client)
        if self.model not in names:
            raise OllamaModelMissingError(
                f"model '{self.model}' is not pulled in Ollama. "
                f"Pull it with: `ollama pull {self.model}`"
            )

    def chat(self, messages: list[dict], **_kwargs) -> GeneratedResponse:
        self._verify_model_pulled()
        url = f"{self.base_url}/v1/chat/completions"
        payload = {"model": self.model, "messages": messages, "temperature": 0.2}
        try:
            resp = self._http().post(url, json=payload, timeout=self._timeout_s)
        except httpx.HTTPError as exc:
            raise OllamaGenerationError(
                f"failed to reach Ollama at {url}: {exc}"
            ) from exc

        if resp.status_code == 404:
            # /v1 returns 404 if the model wasn't found by chat as well —
            # mirror the structured-missing-model error.
            raise OllamaModelMissingError(
                f"model '{self.model}' not found on Ollama. "
                f"Pull it with: `ollama pull {self.model}`"
            )
        if resp.status_code >= 400:
            raise OllamaGenerationError(f"ollama {resp.status_code}: {resp.text}")

        return parse_openai_chat_response(
            resp.json(), model=self.model, generator_id=self.generator_id
        )


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    timeout_s: float = 120.0,
) -> dict:
    """Slice-01 free-function entry point. Returns the legacy ``dict`` shape.

    Slice 05 introduces :class:`OllamaGenerator` for the Generator-axis path;
    this helper stays around so the existing fake-pipeline smoke tests keep
    monkeypatching the same symbol.
    """
    gen = OllamaGenerator(model=model or settings.ollama_model, timeout_s=timeout_s)
    out = gen.chat(messages)
    return {
        "answer": out.answer,
        "usage": {
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
        },
        "model": out.model,
    }
