// Composite SCORE for the leaderboard (slice 11).
//
// SCORE = sum(weight_i × normalize(metric_i)) over a fixed metric set.
//
// Quality metrics (recall@k, MRR, nDCG@k, faithfulness, answer_relevancy,
// citation_accuracy, connection_score, claim_score) are already in [0..1]
// so normalize(x) = x — and missing slice-14 dimensions (connection/claim)
// collapse to 0, which is harmless because every row gets the same hit.
//
// Latency and cost are unbounded → we normalize them against the *visible*
// row set's max so the penalty contribution sits in [0..1]. ``buildScoreContext``
// runs the row set once to capture those maxima; ``computeScore`` is then pure
// per row.

export const METRIC_KEYS = [
  "recall_at_k",
  "mrr",
  "ndcg_at_k",
  "faithfulness",
  "answer_relevancy",
  "citation_accuracy",
  "connection_score",
  "claim_score",
  "latency_penalty",
  "cost_penalty",
] as const;

export type MetricKey = (typeof METRIC_KEYS)[number];

export type Weights = Record<MetricKey, number>;

export const DEFAULT_WEIGHTS: Weights = {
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
};

// Slice 14 will add connection_score / claim_score to EvalResult; until then
// those fields ride as ``null`` on every row and contribute 0 to SCORE.
export type ScoreRow = {
  recall_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  answer_relevancy: number;
  citation_accuracy: number;
  connection_score: number | null;
  claim_score: number | null;
  stage_p50_ms: Record<string, number>;
  total_cost_usd: number;
  sample_count: number;
};

export type ScoreContext = {
  maxLatencyMs: number;
  maxCostPerQuery: number;
};

function rowLatencyMs(r: ScoreRow): number {
  return Object.values(r.stage_p50_ms).reduce((a, b) => a + b, 0);
}

function rowCostPerQuery(r: ScoreRow): number {
  return r.sample_count > 0 ? r.total_cost_usd / r.sample_count : 0;
}

export function buildScoreContext(rows: readonly ScoreRow[]): ScoreContext {
  let maxLatencyMs = 0;
  let maxCostPerQuery = 0;
  for (const r of rows) {
    const lat = rowLatencyMs(r);
    if (lat > maxLatencyMs) maxLatencyMs = lat;
    const cost = rowCostPerQuery(r);
    if (cost > maxCostPerQuery) maxCostPerQuery = cost;
  }
  return { maxLatencyMs, maxCostPerQuery };
}

function metricValue(r: ScoreRow, key: MetricKey, ctx: ScoreContext): number {
  switch (key) {
    case "recall_at_k":
      return r.recall_at_k;
    case "mrr":
      return r.mrr;
    case "ndcg_at_k":
      return r.ndcg_at_k;
    case "faithfulness":
      return r.faithfulness;
    case "answer_relevancy":
      return r.answer_relevancy;
    case "citation_accuracy":
      return r.citation_accuracy;
    case "connection_score":
      return r.connection_score ?? 0;
    case "claim_score":
      return r.claim_score ?? 0;
    case "latency_penalty":
      return ctx.maxLatencyMs > 0 ? rowLatencyMs(r) / ctx.maxLatencyMs : 0;
    case "cost_penalty":
      return ctx.maxCostPerQuery > 0
        ? rowCostPerQuery(r) / ctx.maxCostPerQuery
        : 0;
  }
}

export function computeScore(
  r: ScoreRow,
  weights: Weights,
  ctx: ScoreContext,
): number {
  let s = 0;
  for (const key of METRIC_KEYS) {
    s += weights[key] * metricValue(r, key, ctx);
  }
  return s;
}
