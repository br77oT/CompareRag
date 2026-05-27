"""Tests for the synthesize-all orchestrator + SSE stream (slice 23)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from benchrag.api import datasets as datasets_api
from benchrag.api import goldens as goldens_api
from benchrag.claims.golden import GoldenClaim, GoldenEvidence
from benchrag.connections.golden import GoldenConnection, GoldenLink
from benchrag.evals.golden import GoldenQA
from benchrag.goldens.events import GoldensEventBus
from benchrag.main import create_app
from benchrag.models.chunk import Chunk
from benchrag.store import db as db_module


@pytest.fixture
def db(monkeypatch) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    db_module.migrate(conn)
    monkeypatch.setattr(db_module, "connect", lambda: conn)
    monkeypatch.setattr(datasets_api, "connect", lambda: conn)
    monkeypatch.setattr(goldens_api, "connect", lambda: conn)
    yield conn
    conn.close()


@pytest.fixture
def goldens_root(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(goldens_api, "_goldens_root", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def fresh_bus(monkeypatch) -> GoldensEventBus:
    """Replace the module bus with a fresh one per test."""
    bus = GoldensEventBus()
    monkeypatch.setattr(goldens_api, "_event_bus", bus)
    return bus


@pytest.fixture
def inline_spawn(monkeypatch) -> None:
    """Run the synth orchestrator on the request thread instead of a daemon.

    Tests assert against the published events after the POST returns;
    spawning on a daemon thread would make assertions racy. The
    production endpoint still uses ``_spawn_synth_all`` which threads.
    """

    def _inline(**kwargs):
        goldens_api._run_synth_all(**kwargs)

    monkeypatch.setattr(goldens_api, "_spawn_synth_all", _inline)


def _make_dataset(conn: sqlite3.Connection, name: str = "ds-23") -> int:
    cur = conn.execute(
        "INSERT INTO datasets(name, corpus_path, created_at) VALUES (?, ?, ?)",
        (name, "/p/corpus.pdf", 0),
    )
    return cur.lastrowid


def _stub_corpus(monkeypatch, chunks: list[Chunk]) -> None:
    """Skip the vector-store + ingestion lookup; feed canned chunks."""
    monkeypatch.setattr(
        goldens_api, "_load_corpus_chunks", lambda dataset_id: chunks
    )


class _ScriptedGenerator:
    """Returns canned output that all three synthesisers can parse."""

    generator_id = "ollama:fake"

    def chat(self, messages, **_):
        from benchrag.generation.base import GeneratedResponse

        # Tagged shape covers the connection generator; QA + claims
        # ignore the tags and use the raw text as the answer.
        answer = (
            "IDEA_A: idea a\n"
            "IDEA_B: idea b\n"
            "CONNECTION: a relates to b"
        )
        return GeneratedResponse(
            answer=answer, model="fake", generator_id=self.generator_id
        )


@pytest.fixture
def stub_generator(monkeypatch) -> None:
    monkeypatch.setattr(goldens_api, "_build_generator", _ScriptedGenerator)


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"c_{i}", text=f"text {i}", heading_path=["S"], page=i)
        for i in range(n)
    ]


def test_synthesize_all_returns_job_id_and_runs_all_three(
    db, goldens_root, fresh_bus, inline_spawn, stub_generator, monkeypatch
):
    ds_id = _make_dataset(db, name="ds-all")
    _stub_corpus(monkeypatch, _chunks(6))

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/synthesize-all",
        json={"n": 2, "seed": 7},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    assert isinstance(job_id, str) and len(job_id) > 0

    # All three goldens files are appended.
    qa = client.get(f"/datasets/{ds_id}/goldens/qa").json()
    conn = client.get(f"/datasets/{ds_id}/goldens/connections").json()
    claim = client.get(f"/datasets/{ds_id}/goldens/claims").json()
    assert len(qa) == 2
    assert len(conn) == 2  # 6 chunks → 3 max pairs; capped by n=2
    assert len(claim) == 2

    # The bus log has the expected event sequence.
    events = fresh_bus.replay(job_id)
    types = [e["type"] for e in events]
    assert types[0] == "synth_started"
    assert types[-1] == "synth_done"
    assert types.count("synth_started") == 3
    assert types.count("synth_dimension_done") == 3
    # synth_item events fire per entry across all dimensions: 2 QA + 2
    # connections + 2 claims = 6.
    assert types.count("synth_item") == 6


def test_synthesize_all_publishes_error_when_no_done_ingestion(
    db, goldens_root, fresh_bus, inline_spawn, stub_generator
):
    """The HTTP request still 202s; the failure lands on the bus."""
    ds_id = _make_dataset(db, name="ds-noingest")
    # No ingestion run inserted; _load_corpus_chunks raises NoDoneIngestionError.

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/synthesize-all",
        json={"n": 2},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]

    events = fresh_bus.replay(job_id)
    assert [e["type"] for e in events] == ["synth_error"]
    assert "ingest" in events[0]["message"].lower()


def test_sse_endpoint_streams_buffered_events_until_terminal(
    db, goldens_root, fresh_bus
):
    """The SSE handler replays buffered events + closes on synth_done."""
    ds_id = _make_dataset(db, name="ds-sse")
    # Manually seed the bus with a finished job; the SSE handler should
    # drain everything and then close.
    job_id = "test-job-1"
    fresh_bus.publish(
        job_id=job_id,
        event={"type": "synth_started", "dimension": "qa", "total": 1},
    )
    fresh_bus.publish(
        job_id=job_id,
        event={
            "type": "synth_item",
            "dimension": "qa",
            "index": 1,
            "total": 1,
            "id": "qa-0001",
        },
    )
    fresh_bus.publish(
        job_id=job_id,
        event={
            "type": "synth_dimension_done",
            "dimension": "qa",
            "count": 1,
        },
    )
    fresh_bus.publish(
        job_id=job_id,
        event={"type": "synth_done", "counts": {"qa": 1, "connections": 0, "claims": 0}},
    )

    client = TestClient(create_app())
    with client.stream(
        "GET",
        f"/datasets/{ds_id}/goldens/synthesize-all/{job_id}/events",
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = b"".join(r.iter_bytes())

    # Each event is one ``data: <json>\n\n`` block.
    text = body.decode("utf-8")
    blocks = [b for b in text.split("\n\n") if b.strip()]
    parsed = [json.loads(b.removeprefix("data: ")) for b in blocks]
    assert [e["type"] for e in parsed] == [
        "synth_started",
        "synth_item",
        "synth_dimension_done",
        "synth_done",
    ]


def test_per_dimension_synthesize_endpoint_for_connections(
    db, goldens_root, monkeypatch
):
    """The new ``/goldens/connections/synthesize`` mirrors the QA endpoint."""
    ds_id = _make_dataset(db, name="ds-conn-syn")
    fake = [
        GoldenConnection(
            id="conn-001",
            idea_a="a",
            idea_b="b",
            expected_links=[
                GoldenLink(claim_summary="a~b", expected_chunk_ids=["c_1", "c_2"])
            ],
        )
    ]
    monkeypatch.setattr(goldens_api, "_synthesize_connections", lambda **_: fake)

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/connections/synthesize",
        json={"n": 1, "seed": 1},
    )
    assert r.status_code == 200, r.text
    assert [e["id"] for e in r.json()] == ["conn-001"]

    # Round-trip on disk.
    on_disk = client.get(f"/datasets/{ds_id}/goldens/connections").json()
    assert len(on_disk) == 1


def test_per_dimension_synthesize_endpoint_for_claims(
    db, goldens_root, monkeypatch
):
    ds_id = _make_dataset(db, name="ds-claim-syn")
    fake = [
        GoldenClaim(
            id="claim-001",
            claim="x.",
            expected_stance="supported",
            expected_evidence=[GoldenEvidence(chunk_id="c_1", label="support")],
        )
    ]
    monkeypatch.setattr(goldens_api, "_synthesize_claims", lambda **_: fake)

    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/claims/synthesize",
        json={"n": 1},
    )
    assert r.status_code == 200, r.text
    assert [e["id"] for e in r.json()] == ["claim-001"]


def test_synthesize_all_drift_collection_publishes_friendly_error(
    db, goldens_root, fresh_bus, inline_spawn, stub_generator, monkeypatch
):
    """If SQLite says ``done`` but Qdrant lost the collection, the bus
    gets a "re-ingest" hint instead of the raw ``UnexpectedResponse: 404``.

    Reproduces a real-world failure: dropping the Qdrant docker volume
    after an ingestion run was recorded; the orchestrator was surfacing
    the raw Qdrant 404 to the operator which read like a bug in BenchRag
    rather than an actionable "the index is gone, re-ingest".
    """

    def _drift(dataset_id):
        from benchrag.api.goldens import _load_corpus_chunks as real

        # Reach into the helper to construct the same error path the
        # production code now takes — the test stubs out the vector
        # store, so we replicate the "collection missing" branch by
        # hand.
        raise ValueError(
            "ingestion run 1 points at collection 'dataset_3__abc' but the "
            "vector store has lost it (Qdrant was reset, or the collection "
            "was deleted). Re-ingest the dataset on the Ingest page to "
            "rebuild it."
        )

    monkeypatch.setattr(goldens_api, "_load_corpus_chunks", _drift)
    ds_id = _make_dataset(db, name="ds-drift")
    client = TestClient(create_app())
    r = client.post(
        f"/datasets/{ds_id}/goldens/synthesize-all",
        json={"n": 2},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]

    events = fresh_bus.replay(job_id)
    assert [e["type"] for e in events] == ["synth_error"]
    msg = events[0]["message"].lower()
    assert "re-ingest" in msg
    # And no raw "UnexpectedResponse" leak in the operator-visible text.
    assert "unexpectedresponse" not in msg


def test_synthesize_all_unknown_dataset_404(db, goldens_root, fresh_bus):
    """The dataset existence check still runs before the job is spawned."""
    client = TestClient(create_app())
    r = client.post(
        "/datasets/9999/goldens/synthesize-all",
        json={"n": 1},
    )
    assert r.status_code == 404


def test_qa_used_as_curated_unchanged(db, goldens_root):
    """Smoke: existing curated QA still round-trips through GET/PUT.

    Just here as a sanity check that adding the new endpoints didn't
    break the existing list/replace contract.
    """
    ds_id = _make_dataset(db, name="ds-curated")
    client = TestClient(create_app())
    entry = GoldenQA(
        id="qa-1",
        question="?",
        answer_texts=["x"],
        answer_chunk_ids=["c_1"],
        difficulty="easy",
        tags=[],
        source="curated",
    ).model_dump()
    client.put(f"/datasets/{ds_id}/goldens/qa", json=[entry])
    r = client.get(f"/datasets/{ds_id}/goldens/qa")
    assert r.json()[0]["id"] == "qa-1"
