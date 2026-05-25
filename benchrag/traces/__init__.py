"""Per-query Trace: stage timings, retrieval results, prompt, answer.

Every ``POST /datasets/:id/query`` writes one Trace row; the React Trace page
drills into it. See ``issues/03-trace-per-stage-timings.md``.
"""
