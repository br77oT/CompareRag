"""Eval harness package (slice 09).

Scores a single approach against a dataset on the QA dimension:

- :mod:`benchrag.evals.metrics` — pure, deterministic retrieval metrics
  (recall@k / MRR / nDCG@k). No LLM, no DB, no monkeypatching.
- :mod:`benchrag.evals.judges` — LLM-as-judge generation metrics
  (faithfulness / answer_relevancy / citation_accuracy) routed through the
  shared :class:`~benchrag.generation.Generator` interface so the judge
  model is swappable.
- :mod:`benchrag.evals.golden` — Pydantic schema + on-disk repository for
  ``data/datasets/<name>/golden/qa.json``.
- :mod:`benchrag.evals.harness` — end-to-end "score one approach" entry
  point used by the CLI and the FastAPI route.
- :mod:`benchrag.evals.results` — ``Result`` row persistence in SQLite.
"""

from benchrag.evals.metrics import mrr, ndcg_at_k, recall_at_k

__all__ = ["mrr", "ndcg_at_k", "recall_at_k"]
