"""Ollama generator via its OpenAI-compatible /v1/chat/completions endpoint.

Slice 05 extracts a Generator interface and adds OpenAI + Anthropic siblings
behind the same client shape; for now this is the only backend.
"""

from __future__ import annotations

import httpx

from benchrag.settings import settings


class OllamaGenerationError(RuntimeError):
    """Raised when Ollama returns a non-2xx response or the model isn't pulled."""


def chat(
    messages: list[dict],
    *,
    model: str | None = None,
    timeout_s: float = 120.0,
) -> dict:
    """Run a chat completion. Returns ``{"answer": str, "usage": {...}}``."""
    model = model or settings.ollama_model
    url = settings.ollama_url.rstrip("/") + "/v1/chat/completions"
    payload = {"model": model, "messages": messages, "temperature": 0.2}

    try:
        resp = httpx.post(url, json=payload, timeout=timeout_s)
    except httpx.HTTPError as exc:
        raise OllamaGenerationError(f"failed to reach Ollama at {url}: {exc}") from exc

    if resp.status_code == 404:
        raise OllamaGenerationError(
            f"model '{model}' not found on Ollama. Pull it with: `ollama pull {model}`"
        )
    if resp.status_code >= 400:
        raise OllamaGenerationError(f"ollama {resp.status_code}: {resp.text}")

    data = resp.json()
    return {
        "answer": data["choices"][0]["message"]["content"],
        "usage": data.get("usage", {}),
        "model": data.get("model", model),
    }
