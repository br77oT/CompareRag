"""SQLite connection + migration helpers.

A single SQLite file under ``data/`` holds Dataset / Sweep / Trace / Result
rows (see PRD §"Sweep model (SQLite-backed)"). This slice (02) only creates
the ``datasets`` table; later slices append more migrations to ``MIGRATIONS``.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from benchrag.settings import settings

# Each migration is run inside a transaction; tracked by ``schema_migrations``.
MIGRATIONS: list[tuple[str, str]] = [
    (
        "0001_datasets",
        """
        CREATE TABLE IF NOT EXISTS datasets (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            name         TEXT NOT NULL UNIQUE,
            corpus_path  TEXT NOT NULL,
            created_at   REAL NOT NULL
        );
        """,
    ),
    (
        "0002_traces",
        """
        CREATE TABLE IF NOT EXISTS traces (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id         INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            stages             TEXT NOT NULL,
            retrieval_results  TEXT NOT NULL,
            prompt             TEXT NOT NULL,
            prompt_tokens      INTEGER NOT NULL,
            completion_tokens  INTEGER NOT NULL,
            answer             TEXT NOT NULL,
            created_at         REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_traces_dataset_id ON traces(dataset_id);
        """,
    ),
    (
        "0003_traces_add_retriever",
        # Records the Retriever variant used for the query (slice 04).
        # Default "dense" matches the slice-01 behaviour for any rows that
        # predate this column.
        """
        ALTER TABLE traces ADD COLUMN retriever TEXT NOT NULL DEFAULT 'dense';
        """,
    ),
    (
        "0004_traces_add_generator",
        # Records the Generator variant used for the query (slice 05).
        # Empty-string default keeps the migration safe; new rows always
        # write a real value.
        """
        ALTER TABLE traces ADD COLUMN generator TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        "0005_datasets_add_embedder",
        # Records the Embedder variant used at ingest time (slice 06). Empty
        # string means "no ingest has happened yet" — the first successful
        # ingest pins the dataset to a specific embedder so query-time
        # embedding matches. Slice 07 generalises this to content-addressed
        # IngestionRuns (one dataset can host multiple embedders).
        """
        ALTER TABLE datasets ADD COLUMN embedder TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        "0006_ingestion_runs",
        # Slice 07 (ADR 0002): one row per (dataset, parser, chunker_id,
        # embedder_id). content_hash is the dedup key; collection_name is
        # the Qdrant collection that holds the embedded chunks. Same hash
        # twice -> reuse the collection instead of re-ingesting.
        """
        CREATE TABLE IF NOT EXISTS ingestion_runs (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id       INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            parser           TEXT NOT NULL,
            chunker_id       TEXT NOT NULL,
            embedder_id      TEXT NOT NULL,
            content_hash     TEXT NOT NULL,
            collection_name  TEXT NOT NULL,
            status           TEXT NOT NULL,
            timings          TEXT NOT NULL DEFAULT '{}',
            chunks_ingested  INTEGER NOT NULL DEFAULT 0,
            created_at       REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_runs_dataset_hash
            ON ingestion_runs(dataset_id, content_hash);
        """,
    ),
    (
        "0007_traces_add_cost",
        # Slice 08: per-Trace USD cost computed from token counts +
        # checked-in price table. ``prices_as_of`` is the date stamp on
        # the table at the time the Trace was written so the UI can
        # render an honest "prices as of <date>" disclaimer even after
        # the table is updated later. Local pipelines write cost=0 and
        # an empty prices_as_of.
        """
        ALTER TABLE traces ADD COLUMN cost_usd REAL NOT NULL DEFAULT 0;
        ALTER TABLE traces ADD COLUMN prices_as_of TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        "0008_ingestion_runs_add_vector_store",
        # Slice 15: the vector store joins the (parser, chunker, embedder)
        # tuple that uniquely keys an IngestionRun. Existing rows backfill
        # to 'local_qdrant' — the only store available before this slice
        # — so their content_hash stays meaningful (the hash function
        # treats an absent vector_store_id field as 'local_qdrant').
        """
        ALTER TABLE ingestion_runs
            ADD COLUMN vector_store_id TEXT NOT NULL DEFAULT 'local_qdrant';
        """,
    ),
    (
        "0009_documents",
        # Slice 16: short, stable ``doc_id`` -> source PDF path mapping so
        # citation hovers can hit ``/pdf/{doc_id}/page/{n}/region`` instead
        # of leaking the absolute path in the URL. ``source_path`` is the
        # resolved path written by ``register_document``.
        """
        CREATE TABLE IF NOT EXISTS documents (
            doc_id       TEXT PRIMARY KEY,
            source_path  TEXT NOT NULL,
            created_at   REAL NOT NULL
        );
        """,
    ),
    (
        "0010_eval_results",
        # Slice 09: one row per (dataset, approach, dimension) eval run.
        # The leaderboard (slice 10) reads this table; ``dimension`` is
        # "qa" today and gets "connection" / "claim" added in slice 14.
        # ``stage_p50_ms`` / ``stage_p95_ms`` are JSON blobs keyed by
        # stage name so the leaderboard can split out per-stage latency
        # without a separate row-per-stage table.
        """
        CREATE TABLE IF NOT EXISTS eval_results (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id          INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            dimension           TEXT NOT NULL,
            parser              TEXT NOT NULL,
            chunker             TEXT NOT NULL,
            embedder            TEXT NOT NULL,
            retriever           TEXT NOT NULL,
            generator           TEXT NOT NULL,
            vector_store        TEXT NOT NULL,
            sample_count        INTEGER NOT NULL,
            recall_at_k         REAL NOT NULL,
            mrr                 REAL NOT NULL,
            ndcg_at_k           REAL NOT NULL,
            faithfulness        REAL NOT NULL,
            answer_relevancy    REAL NOT NULL,
            citation_accuracy   REAL NOT NULL,
            stage_p50_ms        TEXT NOT NULL DEFAULT '{}',
            stage_p95_ms        TEXT NOT NULL DEFAULT '{}',
            total_cost_usd      REAL NOT NULL DEFAULT 0,
            judge_model         TEXT NOT NULL DEFAULT '',
            judge_bias_flag     INTEGER NOT NULL DEFAULT 0,
            created_at          REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_eval_results_dataset_id
            ON eval_results(dataset_id);
        """,
    ),
    (
        "0011_eval_results_add_sample_trace_id",
        # Slice 10: one representative Trace per eval row so the
        # leaderboard's "click row" navigates the operator into a real
        # query trace from that approach. Nullable so rows written by
        # slice 09 (which didn't pass an id) keep working — the
        # leaderboard hides the link for those.
        """
        ALTER TABLE eval_results ADD COLUMN sample_trace_id INTEGER REFERENCES traces(id) ON DELETE SET NULL;
        """,
    ),
    (
        "0012_sweeps",
        # Slice 12: the planner produces a Sweep + its QueryCells in
        # ``queued`` state; slice 13 will mutate the cells through the
        # state machine. ``axes`` is the JSON cross-product spec the
        # operator confirmed; ``estimate_runtime_ms`` /
        # ``estimate_cost_usd`` are persisted so the Sweep Run page
        # can render the original estimate alongside the live numbers.
        """
        CREATE TABLE IF NOT EXISTS sweeps (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id            INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
            axes                  TEXT NOT NULL,
            status                TEXT NOT NULL,
            estimate_runtime_ms   REAL NOT NULL DEFAULT 0,
            estimate_cost_usd     REAL NOT NULL DEFAULT 0,
            created_at            REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_sweeps_dataset_id ON sweeps(dataset_id);
        """,
    ),
    (
        "0013_query_cells",
        # One row per (parser, chunker, embedder, vector_store, retriever,
        # generator) cell within a sweep. ``status`` transitions through
        # ``queued → running → done | failed | cancelled`` (slice 13).
        # ``content_hash`` mirrors the IngestionRun key so the executor
        # can dedupe ingestion work across cells without re-hashing.
        """
        CREATE TABLE IF NOT EXISTS query_cells (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            sweep_id        INTEGER NOT NULL REFERENCES sweeps(id) ON DELETE CASCADE,
            parser          TEXT NOT NULL,
            chunker         TEXT NOT NULL,
            embedder        TEXT NOT NULL,
            vector_store    TEXT NOT NULL,
            retriever       TEXT NOT NULL,
            generator       TEXT NOT NULL,
            content_hash    TEXT NOT NULL,
            status          TEXT NOT NULL,
            created_at      REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_query_cells_sweep_id ON query_cells(sweep_id);
        """,
    ),
    (
        "0014_sweep_executor_columns",
        # Slice 13: per-cell + per-sweep execution state. ``started_at`` /
        # ``completed_at`` are set when the executor transitions a row
        # through ``running`` and the terminal states. ``error_class`` /
        # ``error_message`` carry the failure reason for cells that
        # raised; ``result_summary`` is a JSON blob with the SSE-shaped
        # summary (qa_score / connection_score / claim_score /
        # total_latency_ms / cost_usd) so the Sweep Run page can render
        # done cells without joining ``eval_results``.
        """
        ALTER TABLE query_cells ADD COLUMN started_at      REAL;
        ALTER TABLE query_cells ADD COLUMN completed_at    REAL;
        ALTER TABLE query_cells ADD COLUMN error_class     TEXT;
        ALTER TABLE query_cells ADD COLUMN error_message   TEXT;
        ALTER TABLE query_cells ADD COLUMN result_summary  TEXT;
        ALTER TABLE sweeps      ADD COLUMN started_at      REAL;
        ALTER TABLE sweeps      ADD COLUMN completed_at    REAL;
        """,
    ),
    (
        "0015_eval_results_dimensions",
        # Slice 14: ``connection_score`` and ``claim_score`` ride on the
        # same ``eval_results`` row as the QA metrics so the leaderboard
        # can render the slice-11 composite SCORE against all three
        # dimensions without joining a second table. Nullable so QA-only
        # rows that predate this column keep working — the React score
        # lib already collapses ``null`` to 0 with no relative-ranking
        # change (every row gets the same hit).
        """
        ALTER TABLE eval_results ADD COLUMN connection_score REAL;
        ALTER TABLE eval_results ADD COLUMN claim_score      REAL;
        """,
    ),
    (
        "0016_sweeps_add_judge",
        # Slice 22: optional judge override per sweep. ``NULL`` keeps
        # the existing behaviour (cell runner falls back to
        # ``DEFAULT_JUDGE_ID``). Lets operators pick a judge that's
        # actually available locally, or deliberately match the judge
        # family to the generator family to exercise the slice-09
        # ⚠ judge-bias flag.
        """
        ALTER TABLE sweeps ADD COLUMN judge TEXT;
        """,
    ),
    (
        "0017_eval_results_add_total_runtime_ms",
        # Total wall-clock time (ms) for the entire eval run — covers
        # the per-sample loop *and* judge scoring. Per-stage p50/p95
        # already exist but they're sample-aggregates; the leaderboard
        # was missing a "how long until I get an answer" column. NULL
        # for rows persisted before this column existed.
        """
        ALTER TABLE eval_results ADD COLUMN total_runtime_ms REAL;
        """,
    ),
]


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a sqlite3 connection with sensible defaults applied + migrations run."""
    path = Path(db_path) if db_path is not None else Path(settings.db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    """Apply pending migrations to ``conn``. Safe to call repeatedly."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            name TEXT PRIMARY KEY,
            applied_at REAL NOT NULL
        )
        """
    )
    applied = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
    for name, ddl in MIGRATIONS:
        if name in applied:
            continue
        with conn:
            conn.executescript(ddl)
            conn.execute(
                "INSERT INTO schema_migrations(name, applied_at) VALUES (?, strftime('%s','now'))",
                (name,),
            )
