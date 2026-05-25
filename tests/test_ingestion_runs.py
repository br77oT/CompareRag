"""Tests for the IngestionRun model + content-addressed collection naming.

Slice 07 (ADR 0002): one ``IngestionRun`` row per
``(dataset, parser, chunker_id, embedder_id)`` tuple. The same tuple
ingested twice reuses the existing collection — that's how a sweep with
24 cells only ingests 4 corpora.
"""

from __future__ import annotations

import sqlite3

import pytest

from benchrag.datasets.service import create_dataset
from benchrag.ingestion.runs import (
    IngestionRun,
    IngestionRunNotFoundError,
    collection_name_for_config,
    complete_ingestion_run,
    content_hash_for,
    find_done_run,
    list_runs_for_dataset,
    start_ingestion_run,
)
from benchrag.store.db import migrate


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    migrate(c)
    yield c
    c.close()


class TestContentHashAndCollectionName:
    """The hash is the only thing that decides whether ingestion is reused."""

    def test_same_tuple_hashes_to_same_value(self):
        a = content_hash_for(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        b = content_hash_for(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        assert a == b

    def test_different_chunker_config_produces_different_hash(self):
        a = content_hash_for(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        b = content_hash_for(
            parser="docling",
            chunker_id='structure:{"target_tokens":256}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        assert a != b

    def test_different_parser_produces_different_hash(self):
        a = content_hash_for(parser="docling", chunker_id="x:", embedder_id="y:")
        b = content_hash_for(parser="pypdf", chunker_id="x:", embedder_id="y:")
        assert a != b

    def test_different_embedder_produces_different_hash(self):
        a = content_hash_for(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        b = content_hash_for(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="openai:text-embedding-3-small",
        )
        assert a != b

    def test_collection_name_includes_dataset_id_and_hash_prefix(self):
        name = collection_name_for_config(
            dataset_id=7,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        assert name.startswith("dataset_7__")
        # Hash suffix is hex characters, short enough to fit in a Qdrant name.
        suffix = name.split("__", 1)[1]
        assert all(ch in "0123456789abcdef" for ch in suffix)
        assert 8 <= len(suffix) <= 32

    def test_collection_name_is_stable(self):
        kw = dict(
            dataset_id=7,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        assert collection_name_for_config(**kw) == collection_name_for_config(**kw)


class TestIngestionRunService:
    """CRUD + dedup against the SQLite-backed ``ingestion_runs`` table."""

    def test_start_creates_running_row(self, conn: sqlite3.Connection):
        ds = create_dataset(conn, name="ds", corpus_path="/p")
        run = start_ingestion_run(
            conn,
            dataset_id=ds.id,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        assert isinstance(run, IngestionRun)
        assert run.id > 0
        assert run.dataset_id == ds.id
        assert run.parser == "docling"
        assert run.chunker_id == 'structure:{"target_tokens":512}'
        assert run.embedder_id == "bge:BAAI/bge-small-en-v1.5"
        assert run.status == "running"
        assert run.collection_name.startswith(f"dataset_{ds.id}__")
        assert run.content_hash
        assert run.timings == {}
        assert run.chunks_ingested == 0

    def test_complete_marks_done_and_records_timings(self, conn: sqlite3.Connection):
        ds = create_dataset(conn, name="ds", corpus_path="/p")
        run = start_ingestion_run(
            conn,
            dataset_id=ds.id,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        done = complete_ingestion_run(
            conn,
            run.id,
            timings={"parse": 12, "chunk": 7, "embed": 134},
            chunks_ingested=42,
        )
        assert done.status == "done"
        assert done.timings == {"parse": 12, "chunk": 7, "embed": 134}
        assert done.chunks_ingested == 42

    def test_complete_raises_when_run_missing(self, conn: sqlite3.Connection):
        with pytest.raises(IngestionRunNotFoundError):
            complete_ingestion_run(conn, 999, timings={}, chunks_ingested=0)

    def test_find_done_run_returns_matching_completed_row(
        self, conn: sqlite3.Connection
    ):
        ds = create_dataset(conn, name="ds", corpus_path="/p")
        kw = dict(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        run = start_ingestion_run(conn, dataset_id=ds.id, **kw)
        complete_ingestion_run(conn, run.id, timings={"parse": 1}, chunks_ingested=5)

        found = find_done_run(conn, dataset_id=ds.id, **kw)
        assert found is not None
        assert found.id == run.id
        assert found.status == "done"

    def test_find_done_run_ignores_running_rows(self, conn: sqlite3.Connection):
        ds = create_dataset(conn, name="ds", corpus_path="/p")
        kw = dict(
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        start_ingestion_run(conn, dataset_id=ds.id, **kw)
        # Still running -> no cached run found.
        assert find_done_run(conn, dataset_id=ds.id, **kw) is None

    def test_find_done_run_returns_none_for_different_config(
        self, conn: sqlite3.Connection
    ):
        ds = create_dataset(conn, name="ds", corpus_path="/p")
        run = start_ingestion_run(
            conn,
            dataset_id=ds.id,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        complete_ingestion_run(conn, run.id, timings={}, chunks_ingested=1)

        # Different chunker config -> different content_hash -> no cache hit.
        assert (
            find_done_run(
                conn,
                dataset_id=ds.id,
                parser="docling",
                chunker_id='structure:{"target_tokens":256}',
                embedder_id="bge:BAAI/bge-small-en-v1.5",
            )
            is None
        )

    def test_list_runs_returns_all_for_dataset(self, conn: sqlite3.Connection):
        ds = create_dataset(conn, name="ds", corpus_path="/p")
        other = create_dataset(conn, name="other", corpus_path="/q")
        a = start_ingestion_run(
            conn,
            dataset_id=ds.id,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        b = start_ingestion_run(
            conn,
            dataset_id=ds.id,
            parser="docling",
            chunker_id='fixed:{"size":256,"overlap":32}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        start_ingestion_run(
            conn,
            dataset_id=other.id,
            parser="docling",
            chunker_id='structure:{"target_tokens":512}',
            embedder_id="bge:BAAI/bge-small-en-v1.5",
        )
        rows = list_runs_for_dataset(conn, ds.id)
        assert {r.id for r in rows} == {a.id, b.id}
