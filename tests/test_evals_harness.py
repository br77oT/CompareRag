"""Tests for the eval harness aggregation (slice 09).

The harness takes a list of ``EvalSample`` (one per golden QA + the
observed answer/retrieval from the approach under test) and computes:

- Retrieval metrics (recall@k, MRR, nDCG) averaged across samples.
- Generation metrics (faithfulness, answer_relevancy, citation_accuracy)
  averaged across samples by calling a judge generator.
- Per-stage latency p50 / p95.
- Total USD cost.

Driving the harness directly with synthetic samples keeps these tests
deterministic and pure — no HTTP / Qdrant / Ollama.
"""

from __future__ import annotations

from benchrag.evals.harness import EvalSample, score_samples
from benchrag.generation.base import GeneratedResponse


class _AllOnes:
    """Judge that always returns score=1.0."""

    generator_id = "ollama:qwen2.5:14b-instruct"

    def chat(self, messages, **_):
        return GeneratedResponse(
            answer='{"score": 1.0, "rationale": "fine"}',
            model="x",
            generator_id=self.generator_id,
        )


class _AllZeros:
    generator_id = "anthropic:claude-3-5-haiku-20241022"

    def chat(self, messages, **_):
        return GeneratedResponse(
            answer='{"score": 0.0}',
            model="x",
            generator_id=self.generator_id,
        )


def _sample(
    *,
    question="q",
    answer="a sentence.",
    retrieved=None,
    expected=None,
    stage_timings_ms=None,
    cost_usd=0.0,
):
    return EvalSample(
        question=question,
        expected_chunk_ids=expected or ["c_1"],
        answer=answer,
        retrieved_chunks=retrieved
        or [{"chunk_id": "c_1", "text": "a sentence."}],
        stage_timings_ms=stage_timings_ms or {"generate": 100.0},
        cost_usd=cost_usd,
    )


def test_score_samples_averages_retrieval_metrics():
    s1 = _sample(retrieved=[{"chunk_id": "c_1", "text": "x"}], expected=["c_1"])
    s2 = _sample(retrieved=[{"chunk_id": "c_z", "text": "y"}], expected=["c_2"])
    out = score_samples([s1, s2], judge=_AllOnes(), k=5)
    # One full hit + one miss -> avg = 0.5.
    assert out.recall_at_k == 0.5
    assert out.mrr == 0.5
    assert out.ndcg_at_k == 0.5


def test_score_samples_judge_metrics_from_judge_response():
    s = _sample(answer="X is X. [c_1]")
    out = score_samples([s], judge=_AllOnes(), k=5)
    assert out.faithfulness == 1.0
    assert out.answer_relevancy == 1.0
    assert out.citation_accuracy == 1.0
    assert out.judge_model == "ollama:qwen2.5:14b-instruct"


def test_score_samples_judge_zero_when_judge_zero():
    s = _sample(answer="X is X. [c_1]")
    out = score_samples([s], judge=_AllZeros(), k=5)
    assert out.faithfulness == 0.0
    assert out.answer_relevancy == 0.0
    assert out.citation_accuracy == 0.0


def test_score_samples_per_stage_p50_and_p95():
    # Two samples; the embed stage takes 10, 20 ms; generate takes 100, 200.
    samples = [
        _sample(stage_timings_ms={"embed": 10.0, "generate": 100.0}),
        _sample(stage_timings_ms={"embed": 20.0, "generate": 200.0}),
    ]
    out = score_samples(samples, judge=_AllOnes(), k=5)
    # With only two samples, p50 ≈ first value when using lower interpolation.
    assert out.stage_p50_ms["embed"] == 10.0
    assert out.stage_p50_ms["generate"] == 100.0
    assert out.stage_p95_ms["embed"] == 20.0
    assert out.stage_p95_ms["generate"] == 200.0


def test_score_samples_total_cost_sum():
    samples = [
        _sample(cost_usd=0.01),
        _sample(cost_usd=0.02),
    ]
    out = score_samples(samples, judge=_AllOnes(), k=5)
    assert abs(out.total_cost_usd - 0.03) < 1e-9


def test_score_samples_empty_returns_zeros():
    out = score_samples([], judge=_AllOnes(), k=5)
    assert out.recall_at_k == 0.0
    assert out.mrr == 0.0
    assert out.faithfulness == 0.0
    assert out.sample_count == 0
