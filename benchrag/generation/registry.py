"""Provider registry — what's available, how to build it.

The registry computes availability for each named generator id from:

- env vars (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``)
- Ollama's local tag list (for ``ollama:<model>`` entries)

And builds concrete :class:`~benchrag.generation.base.Generator` instances on
demand. The React dropdown is driven directly off ``available()``.

The catalogue (what models we expose in the UI) is a short hard-coded list
for now. Slice 12's sweep planner will let the operator pick model subsets;
until then "the dropdown" is the catalogue.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

from benchrag.generation.anthropic import AnthropicGenerator
from benchrag.generation.base import (
    Generator,
    GenerationError,
    parse_generator_id,
)
from benchrag.generation.ollama import OllamaGenerator, list_ollama_models
from benchrag.generation.openai import OpenAIGenerator
from benchrag.settings import settings


@dataclass(frozen=True)
class GeneratorEntry:
    """One row in the dropdown. ``reason`` explains why ``available`` is False."""

    id: str
    label: str
    available: bool
    reason: str = ""


# A small starter catalogue. The PRD acceptance criterion only requires "all
# three backends return valid responses against a smoke test", so we list one
# representative model per cloud backend plus the local Ollama model.
_DEFAULT_OPENAI_MODELS = ("gpt-4o-mini",)
_DEFAULT_ANTHROPIC_MODELS = ("claude-haiku-4-5",)


class ProviderRegistry:
    """Compute generator availability and build concrete instances.

    Both inputs are injectable so unit tests can drive the registry without
    touching real env / network state.
    """

    def __init__(
        self,
        *,
        env: dict[str, str] | None = None,
        ollama_tags: Callable[[], list[str]] | None = None,
        ollama_models: tuple[str, ...] | None = None,
        openai_models: tuple[str, ...] = _DEFAULT_OPENAI_MODELS,
        anthropic_models: tuple[str, ...] = _DEFAULT_ANTHROPIC_MODELS,
    ):
        self._env = env if env is not None else dict(os.environ)
        self._ollama_tags = ollama_tags or list_ollama_models
        self._ollama_models = ollama_models or (settings.ollama_model,)
        self._openai_models = openai_models
        self._anthropic_models = anthropic_models

    def available(self) -> list[GeneratorEntry]:
        entries: list[GeneratorEntry] = []
        pulled = set(self._ollama_tags())
        for model in self._ollama_models:
            gid = f"ollama:{model}"
            if model in pulled:
                entries.append(GeneratorEntry(id=gid, label=gid, available=True))
            else:
                entries.append(
                    GeneratorEntry(
                        id=gid,
                        label=gid,
                        available=False,
                        reason=f"run `ollama pull {model}` to enable",
                    )
                )
        openai_key = self._env.get("OPENAI_API_KEY") or ""
        for model in self._openai_models:
            gid = f"openai:{model}"
            if openai_key:
                entries.append(GeneratorEntry(id=gid, label=gid, available=True))
            else:
                entries.append(
                    GeneratorEntry(
                        id=gid,
                        label=gid,
                        available=False,
                        reason="set OPENAI_API_KEY to enable",
                    )
                )
        anthropic_key = self._env.get("ANTHROPIC_API_KEY") or ""
        for model in self._anthropic_models:
            gid = f"anthropic:{model}"
            if anthropic_key:
                entries.append(GeneratorEntry(id=gid, label=gid, available=True))
            else:
                entries.append(
                    GeneratorEntry(
                        id=gid,
                        label=gid,
                        available=False,
                        reason="set ANTHROPIC_API_KEY to enable",
                    )
                )
        return entries

    def build(self, generator_id: str) -> Generator:
        provider, model = parse_generator_id(generator_id)
        if provider == "ollama":
            # Defer the model-pulled check to chat-time; the registry only
            # needs to refuse when the cloud key is absent.
            return OllamaGenerator(model=model)
        if provider == "openai":
            key = self._env.get("OPENAI_API_KEY") or ""
            if not key:
                raise GenerationError(
                    f"cannot build {generator_id}: OPENAI_API_KEY is not set"
                )
            return OpenAIGenerator(model=model, api_key=key)
        if provider == "anthropic":
            key = self._env.get("ANTHROPIC_API_KEY") or ""
            if not key:
                raise GenerationError(
                    f"cannot build {generator_id}: ANTHROPIC_API_KEY is not set"
                )
            return AnthropicGenerator(model=model, api_key=key)
        raise GenerationError(f"unknown provider in generator id: {generator_id}")
