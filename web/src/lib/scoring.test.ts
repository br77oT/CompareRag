import { describe, it, expect } from "vitest";
import {
  DEFAULT_WEIGHTS,
  METRIC_KEYS,
  computeScore,
  buildScoreContext,
  type ScoreRow,
} from "./scoring";

function makeRow(overrides: Partial<ScoreRow> = {}): ScoreRow {
  return {
    recall_at_k: 0,
    mrr: 0,
    ndcg_at_k: 0,
    faithfulness: 0,
    answer_relevancy: 0,
    citation_accuracy: 0,
    connection_score: null,
    claim_score: null,
    stage_p50_ms: {},
    total_cost_usd: 0,
    sample_count: 1,
    ...overrides,
  };
}

describe("DEFAULT_WEIGHTS", () => {
  it("matches the ticket's specified weights", () => {
    expect(DEFAULT_WEIGHTS).toEqual({
      recall_at_k: 0.15,
      mrr: 0.1,
      ndcg_at_k: 0.1,
      faithfulness: 0.15,
      answer_relevancy: 0.1,
      citation_accuracy: 0.1,
      connection_score: 0.1,
      claim_score: 0.1,
      latency_penalty: -0.05,
      cost_penalty: -0.05,
    });
  });

  it("METRIC_KEYS covers every weight", () => {
    expect(new Set(METRIC_KEYS)).toEqual(new Set(Object.keys(DEFAULT_WEIGHTS)));
  });
});

describe("computeScore", () => {
  it("returns 0 when all weights are zero", () => {
    const row = makeRow({ recall_at_k: 1, mrr: 1, faithfulness: 1 });
    const weights = Object.fromEntries(METRIC_KEYS.map((k) => [k, 0])) as Record<
      (typeof METRIC_KEYS)[number],
      number
    >;
    const ctx = buildScoreContext([row]);
    expect(computeScore(row, weights, ctx)).toBe(0);
  });

  it("weights a single quality metric straight through (value is in 0..1)", () => {
    const row = makeRow({ recall_at_k: 0.8 });
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.recall_at_k = 0.5;
    const ctx = buildScoreContext([row]);
    expect(computeScore(row, weights, ctx)).toBeCloseTo(0.4, 10);
  });

  it("normalizes the latency penalty across the row set", () => {
    const slow = makeRow({ stage_p50_ms: { a: 100, b: 100 } }); // 200 ms total
    const fast = makeRow({ stage_p50_ms: { a: 50 } }); // 50 ms total
    const ctx = buildScoreContext([slow, fast]);
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.latency_penalty = -1.0; // amplified for clear assertions
    // slow row's latency_penalty value normalizes to 1.0; -1 × 1 = -1
    expect(computeScore(slow, weights, ctx)).toBeCloseTo(-1.0, 10);
    // fast row's latency_penalty normalizes to 50/200 = 0.25; -1 × 0.25 = -0.25
    expect(computeScore(fast, weights, ctx)).toBeCloseTo(-0.25, 10);
  });

  it("normalizes the cost penalty across the row set (cost per query)", () => {
    const pricey = makeRow({ total_cost_usd: 0.4, sample_count: 4 }); // $/q = 0.1
    const cheap = makeRow({ total_cost_usd: 0.02, sample_count: 4 }); // $/q = 0.005
    const ctx = buildScoreContext([pricey, cheap]);
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.cost_penalty = -1.0;
    expect(computeScore(pricey, weights, ctx)).toBeCloseTo(-1.0, 10);
    expect(computeScore(cheap, weights, ctx)).toBeCloseTo(-0.05, 10);
  });

  it("treats missing connection_score and claim_score as 0", () => {
    const row = makeRow({ connection_score: null, claim_score: null });
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.connection_score = 1.0;
    weights.claim_score = 1.0;
    const ctx = buildScoreContext([row]);
    expect(computeScore(row, weights, ctx)).toBe(0);
  });

  it("uses connection_score and claim_score when present", () => {
    const row = makeRow({ connection_score: 0.6, claim_score: 0.4 });
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.connection_score = 0.5;
    weights.claim_score = 0.5;
    const ctx = buildScoreContext([row]);
    expect(computeScore(row, weights, ctx)).toBeCloseTo(0.6 * 0.5 + 0.4 * 0.5, 10);
  });

  it("sums all weighted metric contributions for default weights", () => {
    const row = makeRow({
      recall_at_k: 1,
      mrr: 1,
      ndcg_at_k: 1,
      faithfulness: 1,
      answer_relevancy: 1,
      citation_accuracy: 1,
      connection_score: 1,
      claim_score: 1,
      stage_p50_ms: { embed: 10 },
      total_cost_usd: 1,
      sample_count: 1,
    });
    const ctx = buildScoreContext([row]);
    // All quality metrics = 1, latency/cost normalize to 1 because they
    // are the max-of-one. Sum of weights:
    //   0.15+0.1+0.1+0.15+0.1+0.1+0.1+0.1 - 0.05 - 0.05 = 0.8
    expect(computeScore(row, DEFAULT_WEIGHTS, ctx)).toBeCloseTo(0.8, 10);
  });

  it("yields 0 latency_penalty contribution when no row has any stage timing", () => {
    const row = makeRow({ stage_p50_ms: {} });
    const ctx = buildScoreContext([row]);
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.latency_penalty = -1.0;
    expect(computeScore(row, weights, ctx)).toBe(0);
  });

  it("yields 0 cost_penalty contribution when no row has any cost", () => {
    const row = makeRow({ total_cost_usd: 0 });
    const ctx = buildScoreContext([row]);
    const weights = { ...DEFAULT_WEIGHTS };
    for (const k of METRIC_KEYS) weights[k] = 0;
    weights.cost_penalty = -1.0;
    expect(computeScore(row, weights, ctx)).toBe(0);
  });
});
