"""Smoke tests for the slice-09 eval API.

Mirrors the fixture-shape used in ``test_api_smoke.py``: in-memory
SQLite, fake embedder + vector store, fake generator. The eval handler
threads goldens loaded from a temp dir through the same pipeline pieces
as the live query handler, so smoke-testing here also covers that path.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from benchrag.api import datasets as datasets_api
from benchrag.api import evals as evals_api
from benchrag.api import ingest_query
from benchrag.api import traces as traces_api
from benchrag.evals.golden import GoldenQARepository
from benchrag.generation.base import GeneratedResponse
from benchrag.main import create_app
from benchrag.store import db as db_module


class _FakeEmbedder:
    dimension = 4
    embedder_id = "bge:BAAI/bge-small-en-v1.5"

    def embed(self, texts):
        return [[float(len(t)), 0.0, 0.0, 0.0] for t in texts]

    def embed_with_usage(self, texts):
        from benchrag.embedding.base import EmbedResult

        return EmbedResult(vectors=self.embed(texts), prompt_tokens=0)


class _FakeStore:
    vector_store_id = "local_qdrant"

    def __init__(self, hits):
        self._hits = hits

    def native_collection_name(self, n):
        return n

    def ensure_collection(self, n, d):
        pass

    def upsert(self, *a, **k):
        pass

    def search_dense(self, name, query_vector, k):
        return self._hits[:k]

    def search_sparse(self, name, sparse_vector, k):
        return self._hits[:k]

    def delete_collection(self, n):
        pass


class _FakeJudge:
    """Always returns score=1.0 — the eval test isn't about judge correctness."""

    generator_id = "ollama:fake-judge"

    def chat(self, messages, **_):
        return GeneratedResponse(
            answer='{"score": 1.0}',
            model="fake",
            generator_id=self.generator_id,
        )


@pytest.fixture
def db(monkeypatch) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    monkeypatch.setattr(db_module, "connect", lambda: conn)
    monkeypatch.setattr(datasets_api, "connect", lambda: conn)
    monkeypatch.setattr(ingest_query, "connect", lambda: conn)
    monkeypatch.setattr(traces_api, "connect", lambda: conn)
    monkeypatch.setattr(evals_api, "connect", lambda: conn)
    yield conn
    conn.close()


def _install_eval_fakes(monkeypatch, *, hits, goldens_root: Path, judge=None):
    ingest_query._embedder_for_id.cache_clear()
    ingest_query._vector_store_for_id.cache_clear()
    monkeypatch.setattr(ingest_query, "_embedder_for_id", lambda _id: _FakeEmbedder())
    monkeypatch.setattr(ingest_query, "_vector_store_for_id", lambda _id: _FakeStore(hits))
    # Slice-01 chat helper used by the default-ollama path in _generate.
    monkeypatch.setattr(
        ingest_query,
        "chat",
        lambda messages, **_: {
            "answer": "The result is hello world. [c_1]",
            "usage": {"prompt_tokens": 5, "completion_tokens": 7},
            "model": "stub",
        },
    )
    monkeypatch.setattr(
        evals_api,
        "_golden_repo",
        lambda: GoldenQARepository(root=goldens_root),
    )
    monkeypatch.setattr(evals_api, "_build_judge", lambda _id: judge or _FakeJudge())


def _make_dataset(conn, name="ds-eval") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p", 0),
    )
    return cur.lastrowid


def test_run_eval_returns_metrics_and_persists_row(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-eval")

    # Stub the chunk the retriever will return for any question.
    hits = [
        {
            "chunk_id": "c_1",
            "text": "hello world",
            "score": 0.9,
            "heading_path": ["Intro"],
            "page": 1,
        }
    ]
    # Seed a tiny golden file under tmp_path so the eval has something to score.
    goldens_path = tmp_path / "ds-eval" / "golden" / "qa.json"
    goldens_path.parent.mkdir(parents=True)
    goldens_path.write_text(
        json.dumps(
            [
                {
                    "id": "qa-1",
                    "question": "what?",
                    "answer_texts": ["hello world"],
                    "answer_chunk_ids": ["c_1"],
                    "difficulty": "easy",
                    "tags": ["synthetic"],
                    "source": "synthetic",
                }
            ]
        )
    )
    _install_eval_fakes(monkeypatch, hits=hits, goldens_root=tmp_path)

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/evals/run",
        json={"retriever": "dense"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset_id"] == ds_id
    assert body["sample_count"] == 1
    # Recall@k = 1 because the only expected chunk is in the retrieval.
    assert body["recall_at_k"] == 1.0
    # All judges return 1.0 with the fake judge.
    assert body["faithfulness"] == 1.0
    assert body["answer_relevancy"] == 1.0
    assert body["citation_accuracy"] == 1.0
    assert body["judge_model"] == "ollama:fake-judge"
    # Default generator is ollama, judge is also ollama -> bias flag.
    assert body["judge_bias_flag"] is True

    # The row is also persisted via GET /results.
    r = client.get(f"/datasets/{ds_id}/results")
    assert r.status_code == 200, r.text
    rows = r.json()
    assert len(rows) == 1
    assert rows[0]["id"] == body["id"]

    # Slice 10: the run persisted a sample trace id so the leaderboard
    # can navigate "click row → trace from this approach". The trace
    # itself was written by the eval loop, so GET /traces/:id must
    # return it.
    assert body["sample_trace_id"] is not None
    tr = client.get(f"/traces/{body['sample_trace_id']}")
    assert tr.status_code == 200, tr.text
    assert tr.json()["dataset_id"] == ds_id


def test_run_eval_404_when_no_goldens(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-empty")
    hits = []
    _install_eval_fakes(monkeypatch, hits=hits, goldens_root=tmp_path)

    client = TestClient(create_app())
    r = client.post(f"/datasets/{ds_id}/evals/run", json={"retriever": "dense"})
    assert r.status_code == 404
    assert "golden" in r.json()["detail"].lower()


def test_run_eval_unknown_dataset_404(db, monkeypatch, tmp_path):
    _install_eval_fakes(monkeypatch, hits=[], goldens_root=tmp_path)
    client = TestClient(create_app())
    r = client.post("/datasets/9999/evals/run", json={"retriever": "dense"})
    assert r.status_code == 404


def test_judge_bias_flag_false_when_judge_family_differs(db, monkeypatch, tmp_path):
    ds_id = _make_dataset(db, name="ds-cloud-judge")
    hits = [
        {
            "chunk_id": "c_1",
            "text": "x",
            "score": 0.9,
            "heading_path": [],
            "page": 1,
        }
    ]
    goldens_path = tmp_path / "ds-cloud-judge" / "golden" / "qa.json"
    goldens_path.parent.mkdir(parents=True)
    goldens_path.write_text(
        json.dumps(
            [
                {
                    "id": "qa-1",
                    "question": "what?",
                    "answer_texts": ["x"],
                    "answer_chunk_ids": ["c_1"],
                }
            ]
        )
    )

    class _AnthropicJudge:
        generator_id = "anthropic:claude-3-5-haiku-20241022"

        def chat(self, messages, **_):
            return GeneratedResponse(
                answer='{"score": 1.0}',
                model="fake",
                generator_id=self.generator_id,
            )

    _install_eval_fakes(
        monkeypatch, hits=hits, goldens_root=tmp_path, judge=_AnthropicJudge()
    )

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/evals/run",
        json={"retriever": "dense", "judge": "anthropic:claude-3-5-haiku-20241022"},
    )
    assert r.status_code == 200, r.text
    # Default generator is ollama, judge is anthropic -> no bias flag.
    assert r.json()["judge_bias_flag"] is False


def test_run_eval_stream_publishes_lifecycle_and_sse_replays_it(
    db, monkeypatch, tmp_path
):
    """``/evals/run-stream`` + ``/evals/run-stream/{job_id}/events`` mirrors
    the slice-23 synth pattern: POST returns a ``job_id``, the eval runs
    off-thread, and the SSE handler replays the buffered log.

    We stub ``_spawn_eval_thread`` with an inline call so the test
    doesn't need to poll: the bus is fully populated by the time the
    POST returns, and the GET stream drains-and-exits because the
    terminal event is already there.
    """
    ds_id = _make_dataset(db, name="ds-eval-stream")
    hits = [
        {
            "chunk_id": "c_1",
            "text": "hello world",
            "score": 0.9,
            "heading_path": ["Intro"],
            "page": 1,
        }
    ]
    goldens_path = tmp_path / "ds-eval-stream" / "golden" / "qa.json"
    goldens_path.parent.mkdir(parents=True)
    goldens_path.write_text(
        json.dumps(
            [
                {
                    "id": "qa-1",
                    "question": "what?",
                    "answer_texts": ["hello world"],
                    "answer_chunk_ids": ["c_1"],
                    "difficulty": "easy",
                    "tags": ["synthetic"],
                    "source": "synthetic",
                }
            ]
        )
    )
    _install_eval_fakes(monkeypatch, hits=hits, goldens_root=tmp_path)

    def inline(dataset_id, req, job_id):
        bus = evals_api.event_bus()

        def publish(evt):
            bus.publish(job_id=job_id, event=evt)

        resp = evals_api._run_eval_impl(dataset_id, req, on_progress=publish)
        publish(
            {
                "type": "eval_done",
                "result": resp.model_dump(mode="json"),
            }
        )

    monkeypatch.setattr(evals_api, "_spawn_eval_thread", inline)

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/evals/run-stream", json={"retriever": "dense"}
    )
    assert r.status_code == 202, r.text
    body = r.json()
    job_id = body["job_id"]
    assert body["total"] == 1

    # The bus has the full lifecycle: at least one eval_item, one
    # eval_judging, and a terminal eval_done carrying the persisted row.
    log = evals_api.event_bus().replay(job_id)
    types = [e["type"] for e in log]
    assert "eval_item" in types
    assert "eval_judging" in types
    assert types[-1] == "eval_done"
    done_evt = log[-1]
    assert done_evt["result"]["dataset_id"] == ds_id
    assert done_evt["result"]["recall_at_k"] == 1.0

    # SSE handler replays the buffered log + exits because the terminal
    # event is present. Response body is ``data: <json>`` lines.
    r = client.get(f"/datasets/{ds_id}/evals/run-stream/{job_id}/events")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    sse_types = [
        json.loads(line.removeprefix("data: "))["type"]
        for line in r.text.splitlines()
        if line.startswith("data: ")
    ]
    assert sse_types == types


def test_run_eval_stream_404_when_no_goldens(db, monkeypatch, tmp_path):
    """Fast-path validation: POST returns 404 synchronously when the
    dataset has no golden file, so the operator gets a normal error
    instead of an SSE stream that only fails on connect.
    """
    ds_id = _make_dataset(db, name="ds-no-goldens")
    _install_eval_fakes(monkeypatch, hits=[], goldens_root=tmp_path)

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/evals/run-stream", json={"retriever": "dense"}
    )
    assert r.status_code == 404
    assert "golden" in r.json()["detail"].lower()
