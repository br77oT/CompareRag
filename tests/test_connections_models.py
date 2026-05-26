"""Tests for the connection-report Pydantic schema (slice 14).

Slice 14 introduces ``ConnectionReport`` as the structured-output
contract between the :class:`ConnectionService` (which drives an LLM)
and downstream consumers (eval metric, Chat UI). The model lives in
:mod:`benchrag.connections.models` so the service can use it for
validation and the API layer can serialise it for the React client.
"""

from __future__ import annotations

import pytest

from benchrag.connections.models import ConnectionReport, Evidence, Link


def test_connection_report_round_trip_through_json():
    report = ConnectionReport(
        idea_a="attention",
        idea_b="memory",
        links=[
            Link(
                claim="Flash attention reorders ops to reduce peak memory.",
                confidence=0.82,
                evidence=[
                    Evidence(chunk_id="c_1", quote="reorder ops"),
                    Evidence(chunk_id="c_2", quote="peak memory drops"),
                ],
            )
        ],
    )
    payload = report.model_dump_json()
    parsed = ConnectionReport.model_validate_json(payload)
    assert parsed == report


def test_connection_report_no_connection_found_defaults_to_false():
    report = ConnectionReport(idea_a="x", idea_b="y", links=[])
    assert report.no_connection_found is False


def test_link_confidence_must_be_in_unit_interval():
    with pytest.raises(ValueError):
        Link(claim="x", confidence=1.5, evidence=[])
    with pytest.raises(ValueError):
        Link(claim="x", confidence=-0.1, evidence=[])


def test_evidence_chunk_id_required():
    with pytest.raises(ValueError):
        Evidence(quote="x")  # type: ignore[call-arg]
