# Content-addressed ingestion collections

A sweep cross-products values across five axes (ingest, chunk, embed, retrieve,
generate), but ingestion only depends on three of them. In a sweep with 2
chunkers × 2 embedders × 3 retrievers × 2 LLMs = 24 cells, there are only 4
unique `(parser, chunker, embedder)` combinations — the other 20 cells reuse
those indexed corpora. BenchRag hashes `(dataset, parser, chunker, embedder)`
to a Qdrant collection name (`{dataset_id}__{ingest_config_hash}`); the sweep
planner enumerates the unique collections needed, ingests each one exactly
once, and runs all dependent query cells against the appropriate collection.
This turns ingestion cost from O(cells) to O(unique ingest configs) and makes
the savings visible in the pre-run estimate ("24 cells → 4 ingestions").

## Considered Options

- **Per-cell collection, no sharing.** Conceptually clean, much simpler code.
  Rejected — 6× ingestion cost on the example sweep above is untenable for a
  cost-conscious local-first tool and grows worse as sweep size grows.
- **Single collection per dataset; ingest config fixed once per dataset.**
  Drops `chunker` and `embedder` from the sweep axes (they become per-dataset
  settings). Rejected — those are two of the most interesting axes to compare.

## Consequences

- Garbage collection of orphaned collections is a real concern over time. Out
  of scope for v1; a "prune unused collections" admin action is a likely
  future addition.
- The collection naming scheme leaks implementation detail into Qdrant. We
  accept this — the hash is stable, names are not human-facing, and the SQLite
  `IngestionRun` table maps hash → config for any inspection need.
