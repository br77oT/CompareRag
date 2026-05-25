"""Unit tests for the Generator axis (slice 05).

Three backends — Ollama, OpenAI, Anthropic — share the OpenAI-compatible HTTP
shape. The deterministic logic worth testing:

- ID parsing (``provider:model`` → ``(provider, model)``)
- Response parsing from the OpenAI-compatible ``/v1/chat/completions`` payload
- Ollama "model not pulled" → structured ``OllamaModelMissingError`` with the
  ``ollama pull <model>`` hint
- ``ProviderRegistry`` availability flags driven by env vars + (for Ollama)
  the local tag list

Per PRD §Testing Decisions: we mock the HTTP boundary with httpx's
``MockTransport`` rather than spinning real services.
"""

from __future__ import annotations

import httpx
import pytest

from benchrag.generation.base import (
    GeneratedResponse,
    GenerationError,
    parse_generator_id,
)
from benchrag.generation.anthropic import AnthropicGenerator
from benchrag.generation.ollama import (
    OllamaGenerator,
    OllamaGenerationError,
    OllamaModelMissingError,
)
from benchrag.generation.openai import OpenAIGenerator
from benchrag.generation.registry import ProviderRegistry


def _openai_response(*, content: str, model: str, prompt_tokens=10, completion_tokens=4):
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


# ---------------------------------------------------------------- id parsing


def test_parse_generator_id_splits_provider_and_model_on_first_colon():
    assert parse_generator_id("ollama:qwen2.5:7b-instruct") == ("ollama", "qwen2.5:7b-instruct")
    assert parse_generator_id("openai:gpt-4o-mini") == ("openai", "gpt-4o-mini")
    assert parse_generator_id("anthropic:claude-haiku-4-5") == ("anthropic", "claude-haiku-4-5")


def test_parse_generator_id_rejects_strings_without_colon():
    with pytest.raises(ValueError):
        parse_generator_id("just-a-model")


def test_parse_generator_id_rejects_unknown_provider():
    with pytest.raises(ValueError):
        parse_generator_id("gemini:nano")


# ---------------------------------------------------------------- Ollama


def _ollama_with_transport(handler, *, model="qwen2.5:7b-instruct"):
    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    return OllamaGenerator(model=model, base_url="http://ollama-stub", client=client)


def test_ollama_generator_returns_generated_response_with_token_counts():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b-instruct"}]})
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(
            200, json=_openai_response(content="hello", model="qwen2.5:7b-instruct")
        )

    gen = _ollama_with_transport(handler)
    out = gen.chat([{"role": "user", "content": "hi"}])
    assert isinstance(out, GeneratedResponse)
    assert out.answer == "hello"
    assert out.prompt_tokens == 10
    assert out.completion_tokens == 4
    assert out.model == "qwen2.5:7b-instruct"
    assert out.generator_id == "ollama:qwen2.5:7b-instruct"


def test_ollama_generator_raises_structured_missing_model_error_with_pull_hint():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "llama3:8b"}]})
        raise AssertionError("should not have reached chat endpoint")

    gen = _ollama_with_transport(handler, model="qwen2.5:14b")
    with pytest.raises(OllamaModelMissingError) as ei:
        gen.chat([{"role": "user", "content": "hi"}])
    assert "qwen2.5:14b" in str(ei.value)
    assert "ollama pull qwen2.5:14b" in str(ei.value)


def test_ollama_generator_surfaces_http_failures_as_generation_error():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:7b-instruct"}]})
        return httpx.Response(500, text="boom")

    gen = _ollama_with_transport(handler)
    with pytest.raises(OllamaGenerationError):
        gen.chat([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------- OpenAI


def test_openai_generator_calls_openai_chat_endpoint_and_parses_response():
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        return httpx.Response(
            200, json=_openai_response(content="hi from gpt", model="gpt-4o-mini")
        )

    gen = OpenAIGenerator(
        model="gpt-4o-mini",
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    out = gen.chat([{"role": "user", "content": "hi"}])
    assert out.answer == "hi from gpt"
    assert out.generator_id == "openai:gpt-4o-mini"
    assert captured["url"].endswith("/v1/chat/completions")
    assert captured["auth"] == "Bearer sk-test"


# ---------------------------------------------------------------- Anthropic


def test_anthropic_generator_calls_anthropic_openai_compat_endpoint():
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        return httpx.Response(
            200,
            json=_openai_response(
                content="hi from claude", model="claude-haiku-4-5"
            ),
        )

    gen = AnthropicGenerator(
        model="claude-haiku-4-5",
        api_key="ant-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    out = gen.chat([{"role": "user", "content": "hi"}])
    assert out.answer == "hi from claude"
    assert out.generator_id == "anthropic:claude-haiku-4-5"
    # Anthropic's OpenAI-compat endpoint lives at /v1/.
    assert "anthropic" in captured["url"] or captured["url"].endswith("/v1/chat/completions")
    assert captured["auth"] == "Bearer ant-test"


# ---------------------------------------------------------------- Registry


def test_registry_marks_cloud_backends_unavailable_when_keys_missing():
    reg = ProviderRegistry(
        env={"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""},
        ollama_tags=lambda: ["qwen2.5:7b-instruct"],
    )
    avail = reg.available()
    by_id = {a.id: a for a in avail}

    assert by_id["ollama:qwen2.5:7b-instruct"].available is True
    assert by_id["openai:gpt-4o-mini"].available is False
    assert "OPENAI_API_KEY" in by_id["openai:gpt-4o-mini"].reason
    assert by_id["anthropic:claude-haiku-4-5"].available is False
    assert "ANTHROPIC_API_KEY" in by_id["anthropic:claude-haiku-4-5"].reason


def test_registry_marks_missing_ollama_model_unavailable_with_pull_hint():
    reg = ProviderRegistry(
        env={"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""},
        ollama_tags=lambda: [],  # no local models
    )
    by_id = {a.id: a for a in reg.available()}
    ollama_entry = by_id["ollama:qwen2.5:7b-instruct"]
    assert ollama_entry.available is False
    assert "ollama pull qwen2.5:7b-instruct" in ollama_entry.reason


def test_registry_marks_cloud_backends_available_when_key_present():
    reg = ProviderRegistry(
        env={"OPENAI_API_KEY": "sk-xxx", "ANTHROPIC_API_KEY": "ant-xxx"},
        ollama_tags=lambda: ["qwen2.5:7b-instruct"],
    )
    by_id = {a.id: a for a in reg.available()}
    assert by_id["openai:gpt-4o-mini"].available is True
    assert by_id["anthropic:claude-haiku-4-5"].available is True


def test_registry_build_returns_concrete_generator_for_known_id():
    reg = ProviderRegistry(
        env={"OPENAI_API_KEY": "sk-xxx", "ANTHROPIC_API_KEY": "ant-xxx"},
        ollama_tags=lambda: ["qwen2.5:7b-instruct"],
    )
    g_ollama = reg.build("ollama:qwen2.5:7b-instruct")
    assert isinstance(g_ollama, OllamaGenerator)
    g_openai = reg.build("openai:gpt-4o-mini")
    assert isinstance(g_openai, OpenAIGenerator)
    g_anthropic = reg.build("anthropic:claude-haiku-4-5")
    assert isinstance(g_anthropic, AnthropicGenerator)


def test_registry_build_raises_for_unavailable_backend():
    reg = ProviderRegistry(
        env={"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""},
        ollama_tags=lambda: [],
    )
    with pytest.raises(GenerationError):
        reg.build("openai:gpt-4o-mini")
