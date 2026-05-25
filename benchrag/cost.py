"""Static-price-table cost calculator (slice 08).

The :class:`PriceTable` is a frozen lookup of per-1M-token rates per
``(provider, model)`` tuple, loaded once from a checked-in JSON file
(``data/prices.json``). :func:`compute_cost_usd` is the only public
conversion function — given a tuple + token counts, it returns dollars.

Two design decisions live in this module:

1. **Local backends always cost $0.** ``ollama`` and ``bge`` run on
   hardware the operator already owns; even if a row for them appears
   in the price table (e.g. a bookkeeping mistake) we still resolve to
   $0. The set of local providers is hard-coded here.
2. **Unknown cloud models default to $0** in lenient mode. The Trace
   surfaces $0 with a "prices as of" disclaimer; the operator can
   notice the gap and update the table. Strict mode is available for
   tests / CI checks that want to fail loudly on a missing row.
"""

from __future__ import annotations

import enum
import functools
import json
from dataclasses import dataclass
from pathlib import Path

# Providers that run on local hardware. Always $0 regardless of the
# price table.
_LOCAL_PROVIDERS = frozenset({"ollama", "bge"})

# Default location of the checked-in price table. Relative to repo root.
_DEFAULT_TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "prices.json"


class UnknownModelPolicy(enum.Enum):
    """How :func:`compute_cost_usd` should behave when a cloud row is missing."""

    ZERO = "zero"
    RAISE = "raise"


@dataclass(frozen=True)
class PriceRow:
    provider: str
    model: str
    input_per_1m: float
    output_per_1m: float
    dated_as_of: str


@dataclass(frozen=True)
class PriceTable:
    """Immutable price lookup. Build via :func:`load_price_table`."""

    dated_as_of: str
    rows: tuple[PriceRow, ...]

    def lookup(self, provider: str, model: str) -> PriceRow | None:
        for r in self.rows:
            if r.provider == provider and r.model == model:
                return r
        return None


def load_price_table(path: str | Path) -> PriceTable:
    """Parse a price-table JSON file into a :class:`PriceTable`.

    The file shape is documented inline in ``data/prices.json``:

        {"dated_as_of": "YYYY-MM-DD",
         "rows": [{"provider", "model", "input_per_1m",
                   "output_per_1m", "dated_as_of"}, ...]}
    """
    raw = json.loads(Path(path).read_text())
    rows = tuple(
        PriceRow(
            provider=r["provider"],
            model=r["model"],
            input_per_1m=float(r["input_per_1m"]),
            output_per_1m=float(r["output_per_1m"]),
            dated_as_of=r.get("dated_as_of", raw.get("dated_as_of", "")),
        )
        for r in raw.get("rows", [])
    )
    return PriceTable(dated_as_of=str(raw.get("dated_as_of", "")), rows=rows)


@functools.lru_cache(maxsize=1)
def default_price_table() -> PriceTable:
    """The repo's checked-in ``data/prices.json``. Cached at module scope."""
    return load_price_table(_DEFAULT_TABLE_PATH)


def compute_cost_usd(
    table: PriceTable,
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    policy: UnknownModelPolicy = UnknownModelPolicy.ZERO,
) -> float:
    """Dollars charged for one API call.

    Local providers (``ollama`` / ``bge``) always return $0. Missing
    cloud rows resolve to $0 under :attr:`UnknownModelPolicy.ZERO` (the
    default) or raise :class:`KeyError` under :attr:`UnknownModelPolicy.RAISE`.
    """
    if provider in _LOCAL_PROVIDERS:
        return 0.0
    row = table.lookup(provider, model)
    if row is None:
        if policy is UnknownModelPolicy.RAISE:
            raise KeyError(f"no price row for {provider}:{model}")
        return 0.0
    cost = (
        (input_tokens / 1_000_000.0) * row.input_per_1m
        + (output_tokens / 1_000_000.0) * row.output_per_1m
    )
    return cost
