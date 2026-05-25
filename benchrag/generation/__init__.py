"""Generator strategy interface and three backends.

Slice 05: extract :class:`Generator` behind a Protocol; route Ollama / OpenAI /
Anthropic through the OpenAI-compatible ``/v1/chat/completions`` shape. The
:class:`ProviderRegistry` decides which backends are enabled (cloud: env var
present; ollama: model pulled locally) and builds concrete instances.
"""

from benchrag.generation.anthropic import AnthropicGenerator
from benchrag.generation.base import (
    GeneratedResponse,
    Generator,
    GenerationError,
    parse_generator_id,
    parse_openai_chat_response,
)
from benchrag.generation.ollama import (
    OllamaGenerationError,
    OllamaGenerator,
    OllamaModelMissingError,
    chat,
    list_ollama_models,
)
from benchrag.generation.openai import OpenAIGenerator
from benchrag.generation.registry import GeneratorEntry, ProviderRegistry

__all__ = [
    "AnthropicGenerator",
    "GeneratedResponse",
    "Generator",
    "GenerationError",
    "GeneratorEntry",
    "OllamaGenerationError",
    "OllamaGenerator",
    "OllamaModelMissingError",
    "OpenAIGenerator",
    "ProviderRegistry",
    "chat",
    "list_ollama_models",
    "parse_generator_id",
    "parse_openai_chat_response",
]
