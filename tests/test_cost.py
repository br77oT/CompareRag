"""Unit tests for the cost module (slice 08).

The cost module is a pure-function converter from token counts -> dollars
via a checked-in static price table. Local backends (``ollama``, ``bge``)
are intentionally absent from the table and resolve to $0.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchrag.cost import (
    UnknownModelPolicy,
    compute_cost_usd,
    default_price_table,
    load_price_table,
)


def _write_table(tmp_path: Path, rows: list[dict], dated_as_of: str = "2026-05-01") -> Path:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"dated_as_of": dated_as_of, "rows": rows}))
    return path


def test_load_price_table_reads_dated_as_of_and_rows(tmp_path):
    path = _write_table(
        tmp_path,
        [
            {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "input_per_1m": 0.15,
                "output_per_1m": 0.60,
                "dated_as_of": "2026-05-01",
            }
        ],
    )
    table = load_price_table(path)
    assert table.dated_as_of == "2026-05-01"
    row = table.lookup("openai", "gpt-4o-mini")
    assert row is not None
    assert row.input_per_1m == 0.15
    assert row.output_per_1m == 0.60


def test_lookup_returns_none_for_unknown(tmp_path):
    table = load_price_table(_write_table(tmp_path, []))
    assert table.lookup("openai", "nope") is None
    assert table.lookup("vertex", "anything") is None


def test_compute_cost_usd_uses_table_rate(tmp_path):
    table = load_price_table(
        _write_table(
            tmp_path,
            [
                {
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "input_per_1m": 0.15,
                    "output_per_1m": 0.60,
                    "dated_as_of": "2026-05-01",
                }
            ],
        )
    )
    # 1,000,000 input * $0.15 + 500,000 output * $0.60 = $0.15 + $0.30 = $0.45
    cost = compute_cost_usd(
        table,
        provider="openai",
        model="gpt-4o-mini",
        input_tokens=1_000_000,
        output_tokens=500_000,
    )
    assert cost == pytest.approx(0.45)


def test_compute_cost_usd_handles_zero_tokens(tmp_path):
    table = load_price_table(
        _write_table(
            tmp_path,
            [
                {
                    "provider": "openai",
                    "model": "text-embedding-3-small",
                    "input_per_1m": 0.02,
                    "output_per_1m": 0.0,
                    "dated_as_of": "2026-05-01",
                }
            ],
        )
    )
    # Embedders only have input tokens; output is 0.
    cost = compute_cost_usd(
        table,
        provider="openai",
        model="text-embedding-3-small",
        input_tokens=10_000,
        output_tokens=0,
    )
    # 10_000 * 0.02 / 1_000_000 = 0.0002
    assert cost == pytest.approx(0.0002)


def test_compute_cost_usd_zero_for_local_models(tmp_path):
    """Local backends are not in the price table; cost is $0 by default."""
    table = load_price_table(_write_table(tmp_path, []))
    assert (
        compute_cost_usd(
            table,
            provider="ollama",
            model="qwen2.5:7b-instruct",
            input_tokens=10_000,
            output_tokens=5_000,
        )
        == 0.0
    )
    assert (
        compute_cost_usd(
            table,
            provider="bge",
            model="BAAI/bge-small-en-v1.5",
            input_tokens=10_000,
            output_tokens=0,
        )
        == 0.0
    )


def test_compute_cost_usd_zero_for_local_even_when_listed(tmp_path):
    """If an operator accidentally lists a local provider, it still costs $0.

    Local generators are run on hardware the operator owns; the table is
    only consulted for cloud providers.
    """
    table = load_price_table(
        _write_table(
            tmp_path,
            [
                {
                    "provider": "ollama",
                    "model": "qwen2.5:7b-instruct",
                    "input_per_1m": 99.0,
                    "output_per_1m": 99.0,
                    "dated_as_of": "2026-05-01",
                }
            ],
        )
    )
    assert (
        compute_cost_usd(
            table,
            provider="ollama",
            model="qwen2.5:7b-instruct",
            input_tokens=1_000_000,
            output_tokens=1_000_000,
        )
        == 0.0
    )


def test_compute_cost_usd_raises_on_unknown_cloud_model_when_strict(tmp_path):
    """Strict mode surfaces missing-table-row as a hard error so the operator
    notices when a new cloud model has been wired in but never priced.
    Default policy (used by the production query path) is lenient -> $0."""
    table = load_price_table(_write_table(tmp_path, []))
    # Default (lenient) policy: missing row -> $0.
    assert (
        compute_cost_usd(
            table,
            provider="openai",
            model="gpt-99-future",
            input_tokens=100,
            output_tokens=100,
        )
        == 0.0
    )
    with pytest.raises(KeyError):
        compute_cost_usd(
            table,
            provider="openai",
            model="gpt-99-future",
            input_tokens=100,
            output_tokens=100,
            policy=UnknownModelPolicy.RAISE,
        )


def test_default_price_table_covers_enabled_cloud_models():
    """The checked-in ``data/prices.json`` table must cover every cloud
    model surfaced by the registries (slices 05 + 06)."""
    table = default_price_table()
    # Generators
    assert table.lookup("openai", "gpt-4o-mini") is not None
    assert table.lookup("anthropic", "claude-haiku-4-5") is not None
    # Embedders
    assert table.lookup("openai", "text-embedding-3-small") is not None
    assert table.lookup("openai", "text-embedding-3-large") is not None
    assert table.lookup("cohere", "embed-english-v3.0") is not None
    # The table's dated_as_of is the disclaimer the UI renders.
    assert table.dated_as_of  # non-empty
