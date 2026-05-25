"""Generator interface + shared response type.

All three generators (Ollama / OpenAI / Anthropic) share the
OpenAI-compatible ``/v1/chat/completions`` shape and return a uniform
:class:`GeneratedResponse` so the rest of the pipeline (Trace, eval harness)
doesn't care which backend produced the text.

The generator id format is ``"<provider>:<model>"``. Models themselves can
contain colons (e.g. ``"qwen2.5:7b-instruct"``), so :func:`parse_generator_id`
splits on the **first** colon only.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field


class GenerationError(RuntimeError):
    """Top-level generator failure (HTTP, parse, validation)."""


class GeneratedResponse(BaseModel):
    """Uniform return type for every :class:`Generator` implementation."""

    answer: str
    model: str
    generator_id: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: dict = Field(default_factory=dict)


class Generator(Protocol):
    """Strategy interface. Concrete implementations live next to this file."""

    generator_id: str

    def chat(self, messages: list[dict], **kwargs) -> GeneratedResponse: ...


_KNOWN_PROVIDERS = ("ollama", "openai", "anthropic")


def parse_generator_id(generator_id: str) -> tuple[str, str]:
    """Split ``"<provider>:<model>"`` on the first colon.

    Model names may themselves contain colons (e.g. ``qwen2.5:7b-instruct``),
    so we only split once. Unknown providers raise ``ValueError`` so the
    registry / API layer can return a 400 rather than silently routing
    elsewhere.
    """
    if ":" not in generator_id:
        raise ValueError(
            f"invalid generator id {generator_id!r}: expected '<provider>:<model>'"
        )
    provider, _, model = generator_id.partition(":")
    if provider not in _KNOWN_PROVIDERS:
        raise ValueError(
            f"unknown generator provider {provider!r}; "
            f"expected one of {_KNOWN_PROVIDERS}"
        )
    if not model:
        raise ValueError(f"invalid generator id {generator_id!r}: missing model name")
    return provider, model


def parse_openai_chat_response(
    data: dict, *, model: str, generator_id: str
) -> GeneratedResponse:
    """Pull answer + token usage out of an OpenAI-compat response payload."""
    try:
        answer = data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise GenerationError(f"malformed chat completion response: {exc}") from exc
    usage = data.get("usage") or {}
    return GeneratedResponse(
        answer=answer,
        model=data.get("model", model),
        generator_id=generator_id,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
    )
