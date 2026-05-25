"""Unit tests for the Embedder axis (slice 06).

Three backends — BGE (local sentence-transformers), OpenAI, Cohere — sit
behind a uniform :class:`Embedder` Protocol. Deterministic logic worth
testing:

- ID parsing (``provider:model`` → ``(provider, model)``)
- HTTP request shape + response parsing for each cloud backend
- :class:`EmbedderRegistry` availability flags driven by env vars + a
  hard-coded BGE catalogue
- ``build()`` returns a concrete embedder for known ids and refuses cloud
  ids when the key is missing

Per PRD §Testing Decisions: HTTP boundaries are mocked with
``httpx.MockTransport``; we never spin a real OpenAI or Cohere process.
The BGE backend's actual model load is monkeypatched via the
``_load_bge_model`` indirection so tests don't need sentence-transformers
weights on disk.
"""

from __future__ import annotations

import httpx
import pytest

from benchrag.embedding import bge as bge_module
from benchrag.embedding.base import (
    EmbedResult,
    EmbeddingError,
    parse_embedder_id,
)
from benchrag.embedding.bge import BGEEmbedder
from benchrag.embedding.cohere import CohereEmbedder
from benchrag.embedding.openai import OpenAIEmbedder
from benchrag.embedding.registry import EmbedderRegistry


# ---------------------------------------------------------------- id parsing


def test_parse_embedder_id_splits_provider_and_model_on_first_colon():
    assert parse_embedder_id("bge:BAAI/bge-small-en-v1.5") == (
        "bge",
        "BAAI/bge-small-en-v1.5",
    )
    assert parse_embedder_id("openai:text-embedding-3-small") == (
        "openai",
        "text-embedding-3-small",
    )
    assert parse_embedder_id("cohere:embed-english-v3.0") == (
        "cohere",
        "embed-english-v3.0",
    )


def test_parse_embedder_id_rejects_strings_without_colon():
    with pytest.raises(ValueError):
        parse_embedder_id("just-a-model")


def test_parse_embedder_id_rejects_unknown_provider():
    with pytest.raises(ValueError):
        parse_embedder_id("vertex:textembedding-gecko")


# ---------------------------------------------------------------- BGE


class _FakeStModel:
    """Minimal stand-in for ``SentenceTransformer`` used by the BGE backend.

    Exposes ``get_sentence_embedding_dimension`` + ``encode`` so we can drive
    the embed-path without loading real weights.
    """

    def __init__(self, dim: int):
        self.dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts, normalize_embeddings: bool = True):
        # Numpy-like .tolist() is what the real model returns; mimic.
        class _Arr(list):
            def tolist(self):
                return list(self)

        return _Arr([[float(len(t))] + [0.0] * (self.dim - 1) for t in texts])


def test_bge_embedder_exposes_id_and_dimension_from_model(monkeypatch):
    fake = _FakeStModel(dim=384)
    monkeypatch.setattr(bge_module, "_load_bge_model", lambda name: fake)

    emb = BGEEmbedder(model_name="BAAI/bge-small-en-v1.5")
    assert emb.embedder_id == "bge:BAAI/bge-small-en-v1.5"
    assert emb.dimension == 384


def test_bge_embedder_embeds_texts_via_sentence_transformer(monkeypatch):
    fake = _FakeStModel(dim=3)
    monkeypatch.setattr(bge_module, "_load_bge_model", lambda name: fake)

    emb = BGEEmbedder(model_name="BAAI/bge-small-en-v1.5")
    vectors = emb.embed(["hello", "world!"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 3
    # _FakeStModel uses len(text) as the first dimension.
    assert vectors[0][0] == 5.0
    assert vectors[1][0] == 6.0


# ---------------------------------------------------------------- OpenAI


def _openai_embedding_payload(*, dim: int, n: int, model: str):
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": [float(i)] * dim}
            for i in range(n)
        ],
        "model": model,
        "usage": {"prompt_tokens": 3 * n, "total_tokens": 3 * n},
    }


def test_openai_embedder_calls_embeddings_endpoint_and_parses_response():
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        import json as _json

        captured["body"] = _json.loads(req.content)
        return httpx.Response(
            200,
            json=_openai_embedding_payload(dim=1536, n=2, model="text-embedding-3-small"),
        )

    emb = OpenAIEmbedder(
        model="text-embedding-3-small",
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    vectors = emb.embed(["hello", "world"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 1536
    assert vectors[0][0] == 0.0  # index 0
    assert vectors[1][0] == 1.0  # index 1
    assert captured["url"].endswith("/v1/embeddings")
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["model"] == "text-embedding-3-small"
    assert captured["body"]["input"] == ["hello", "world"]
    assert emb.embedder_id == "openai:text-embedding-3-small"
    # The hard-coded dimension matches OpenAI's published shape.
    assert emb.dimension == 1536


def test_openai_embedder_uses_published_dimension_for_large_model():
    # The large model produces 3072-dim vectors per OpenAI's docs.
    emb = OpenAIEmbedder(model="text-embedding-3-large", api_key="sk-test")
    assert emb.dimension == 3072


def test_openai_embedder_surfaces_http_failures_as_embedding_error():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    emb = OpenAIEmbedder(
        model="text-embedding-3-small",
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(EmbeddingError):
        emb.embed(["x"])


# ---------------------------------------------------------------- Cohere


def _cohere_embedding_payload(*, dim: int, n: int):
    return {
        "id": "cohere-1",
        "embeddings": [[float(i)] * dim for i in range(n)],
        "meta": {"api_version": {"version": "1"}},
        "response_type": "embeddings_floats",
    }


def test_cohere_embedder_calls_embed_endpoint_and_parses_response():
    captured: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["url"] = str(req.url)
        captured["auth"] = req.headers.get("authorization")
        import json as _json

        captured["body"] = _json.loads(req.content)
        return httpx.Response(200, json=_cohere_embedding_payload(dim=1024, n=2))

    emb = CohereEmbedder(
        model="embed-english-v3.0",
        api_key="co-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    vectors = emb.embed(["a", "b"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 1024
    assert captured["url"].endswith("/v1/embed")
    assert captured["auth"] == "Bearer co-test"
    assert captured["body"]["model"] == "embed-english-v3.0"
    assert captured["body"]["texts"] == ["a", "b"]
    # Cohere v3 requires input_type; "search_document" is the default for
    # symmetric retrieval (queries embed the same way as docs at slice 06).
    assert captured["body"]["input_type"] == "search_document"
    assert emb.embedder_id == "cohere:embed-english-v3.0"
    assert emb.dimension == 1024


def test_cohere_embedder_surfaces_http_failures_as_embedding_error():
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    emb = CohereEmbedder(
        model="embed-english-v3.0",
        api_key="co-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(EmbeddingError):
        emb.embed(["x"])


# ---------------------------------------------------------------- Registry


def test_registry_marks_cloud_backends_unavailable_when_keys_missing():
    reg = EmbedderRegistry(env={"OPENAI_API_KEY": "", "COHERE_API_KEY": ""})
    by_id = {e.id: e for e in reg.available()}

    # BGE entries are always available (local model, lazy-loaded).
    bge_entries = [eid for eid in by_id if eid.startswith("bge:")]
    assert bge_entries, "expected at least one bge:<model> entry"
    assert by_id[bge_entries[0]].available is True

    assert by_id["openai:text-embedding-3-small"].available is False
    assert "OPENAI_API_KEY" in by_id["openai:text-embedding-3-small"].reason
    assert by_id["cohere:embed-english-v3.0"].available is False
    assert "COHERE_API_KEY" in by_id["cohere:embed-english-v3.0"].reason


def test_registry_marks_cloud_backends_available_when_keys_present():
    reg = EmbedderRegistry(
        env={"OPENAI_API_KEY": "sk-x", "COHERE_API_KEY": "co-x"}
    )
    by_id = {e.id: e for e in reg.available()}
    assert by_id["openai:text-embedding-3-small"].available is True
    assert by_id["cohere:embed-english-v3.0"].available is True


def test_registry_build_returns_concrete_embedder_for_known_id():
    reg = EmbedderRegistry(
        env={"OPENAI_API_KEY": "sk-x", "COHERE_API_KEY": "co-x"}
    )
    assert isinstance(reg.build("bge:BAAI/bge-small-en-v1.5"), BGEEmbedder)
    assert isinstance(reg.build("openai:text-embedding-3-small"), OpenAIEmbedder)
    assert isinstance(reg.build("cohere:embed-english-v3.0"), CohereEmbedder)


def test_registry_build_refuses_cloud_when_key_missing():
    reg = EmbedderRegistry(env={"OPENAI_API_KEY": "", "COHERE_API_KEY": ""})
    with pytest.raises(EmbeddingError):
        reg.build("openai:text-embedding-3-small")
    with pytest.raises(EmbeddingError):
        reg.build("cohere:embed-english-v3.0")


def test_registry_build_rejects_unknown_provider():
    reg = EmbedderRegistry(env={})
    with pytest.raises(ValueError):
        reg.build("vertex:textembedding-gecko")


# ---------------------------------------------------------------- token counts


def test_bge_embed_with_usage_reports_zero_tokens(monkeypatch):
    """Local backends are free; we report 0 tokens so the cost
    calculator naturally returns $0 even if the price table is wrong."""
    fake = _FakeStModel(dim=3)
    monkeypatch.setattr(bge_module, "_load_bge_model", lambda name: fake)
    emb = BGEEmbedder(model_name="BAAI/bge-small-en-v1.5")
    result = emb.embed_with_usage(["hello", "world"])
    assert isinstance(result, EmbedResult)
    assert len(result.vectors) == 2
    assert result.prompt_tokens == 0


def test_openai_embed_with_usage_pulls_token_count_from_usage_field():
    """OpenAI's response includes ``usage.prompt_tokens`` — slice 08
    requires we capture this for the cost calculator."""

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_openai_embedding_payload(dim=1536, n=2, model="text-embedding-3-small"),
        )

    emb = OpenAIEmbedder(
        model="text-embedding-3-small",
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = emb.embed_with_usage(["hello", "world"])
    assert isinstance(result, EmbedResult)
    assert len(result.vectors) == 2
    # _openai_embedding_payload sets prompt_tokens = 3 * n.
    assert result.prompt_tokens == 6


def test_cohere_embed_with_usage_pulls_token_count_from_meta_billed_units():
    """Cohere's response includes ``meta.billed_units.input_tokens``."""

    def handler(req: httpx.Request) -> httpx.Response:
        payload = _cohere_embedding_payload(dim=1024, n=2)
        payload["meta"]["billed_units"] = {"input_tokens": 9}
        return httpx.Response(200, json=payload)

    emb = CohereEmbedder(
        model="embed-english-v3.0",
        api_key="co-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = emb.embed_with_usage(["a", "b"])
    assert isinstance(result, EmbedResult)
    assert len(result.vectors) == 2
    assert result.prompt_tokens == 9


def test_embed_returns_just_vectors_for_back_compat(monkeypatch):
    """``embed(texts)`` is the slice-06 contract and must keep returning
    only the vector list so existing ingestion + dense-retrieval call
    sites don't need to change."""
    fake = _FakeStModel(dim=3)
    monkeypatch.setattr(bge_module, "_load_bge_model", lambda name: fake)
    emb = BGEEmbedder(model_name="BAAI/bge-small-en-v1.5")
    vectors = emb.embed(["hi"])
    assert isinstance(vectors, list)
    assert isinstance(vectors[0], list)
    assert isinstance(vectors[0][0], float)
