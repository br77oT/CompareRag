"""Tests for the documents service.

Slice 16 introduces a ``documents`` table mapping a short ``doc_id`` to the
on-disk source PDF path. The id is what citation chips include in their
hover request so we don't leak absolute paths in URLs.
"""

from __future__ import annotations

import sqlite3

import pytest

from benchrag.documents.service import (
    doc_id_for_path,
    get_document_path,
    register_document,
)
from benchrag.store import db as db_module


@pytest.fixture
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:", check_same_thread=False)
    c.row_factory = sqlite3.Row
    db_module.migrate(c)
    yield c
    c.close()


def test_doc_id_for_path_is_stable_and_short():
    a = doc_id_for_path("/some/where/x.pdf")
    b = doc_id_for_path("/some/where/x.pdf")
    assert a == b
    assert len(a) == 16
    # Different paths -> different ids.
    assert doc_id_for_path("/some/where/x.pdf") != doc_id_for_path("/some/where/y.pdf")


def test_doc_id_for_path_normalises_resolvable_paths(tmp_path):
    """Same physical file via different lexical paths -> same doc_id."""
    pdf = tmp_path / "doc.pdf"
    pdf.write_text("stub")
    rel = f"{tmp_path}/./doc.pdf"
    assert doc_id_for_path(str(pdf)) == doc_id_for_path(rel)


def test_register_document_writes_row_and_returns_doc_id(conn, tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_text("stub")
    doc_id = register_document(conn, str(pdf))
    assert doc_id == doc_id_for_path(str(pdf))
    assert get_document_path(conn, doc_id) == str(pdf.resolve())


def test_register_document_is_idempotent(conn, tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_text("stub")
    a = register_document(conn, str(pdf))
    b = register_document(conn, str(pdf))
    assert a == b
    rows = conn.execute("SELECT COUNT(*) c FROM documents").fetchone()
    assert rows["c"] == 1


def test_get_document_path_returns_none_for_unknown(conn):
    assert get_document_path(conn, "deadbeefdeadbeef") is None
