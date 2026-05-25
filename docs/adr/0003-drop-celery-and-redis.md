# Drop Celery + Redis; use in-process asyncio worker + SQLite

The original PRD ran ingestion through a staged Celery chain with Redis as
broker and result backend. BenchRag replaces this with an in-process asyncio
worker that shares FastAPI's event loop, with SQLite holding all job state
(sweeps, ingestion runs, query cells, results). BenchRag is a single-user
single-machine GPU-bound tool — none of what Celery actually provides
(horizontal scaling, distributed retry, multi-tenant fairness) is useful here,
while the cost (two extra services in docker-compose, two more failure modes,
async task semantics during debugging) directly conflicts with the stated
"simple, straightforward" goal.

## Considered Options

- **Keep Celery + Redis.** Battle-tested, robust to crashes, familiar.
  Rejected — its benefits don't apply (single user, GPU bottleneck means no
  meaningful parallelism for local cells), and the complexity tax is
  significant.
- **Separate Python worker process, file-based queue via SQLite.** Worker
  crashes don't take down the API. Rejected as overkill for v1 — a single
  asyncio worker shared with FastAPI is simpler and the restart-recovery
  story (reap `running` cells on startup) handles the API/worker crash case
  adequately.

## Consequences

- Only one BenchRag process can run at a time. Fine for a single-user local
  tool.
- A long FastAPI restart interrupts the active sweep cell; the cell is reaped
  and re-queued on restart rather than resumed mid-stage. Acceptable since
  individual cells are minutes, not hours.
- Cloud-API cells can run concurrently with local-GPU cells via the same
  asyncio loop — no special infrastructure needed.
