# Cloud services are benchmark axis variants, not a deployment mode

The original OfflineRag PRD treated cloud as a "lift-and-shift" deployment
mode: the entire Docker Compose stack would be provisioned to an Azure GPU VM
via Terraform IaC under `deployment/`. BenchRag inverts this. Cloud services
appear as **first-class variants on the existing axes**: the `Generator` axis
includes `ollama:qwen2.5:14b` alongside `openai:gpt-4o-mini` and
`anthropic:claude-haiku`; the `Embedder` axis includes local BGE alongside
`openai:text-embedding-3` and `cohere:embed-v3`; the `VectorStore` axis
includes local Qdrant alongside Qdrant Cloud and Pinecone. The Azure VM IaC and
deployment dashboard are dropped entirely.

This framing matches BenchRag's purpose. The most interesting cloud question
for a benchmarking tool is not "can I run my whole stack remotely?" but "is
paying for OpenAI's embedder worth the quality gain over local BGE on this
dataset?" — and that question can only be answered head-to-head on the same
leaderboard.

## Considered Options

- **Lift-and-shift deployment mode (original PRD).** Rejected — solves a
  problem BenchRag doesn't have (no-GPU operators), at the cost of duplicating
  the entire stack for what amounts to a hosting concern. Loses the
  local-vs-cloud comparison entirely.
- **Only remote vector DB; embedder and LLM stay local.** Strict reading of
  the original ask. Rejected — arbitrary split; if cloud is a comparison axis
  at all, it should apply to all three.
- **Defer cloud entirely to v2.** Rejected — the interfaces
  (`VectorStore`, `Embedder`, `Generator`) are designed to support cloud
  backends from day one anyway, and shipping cloud variants in v1 is what
  makes the "save money by staying local" framing meaningful (you can prove
  the savings against a real alternative).

## Consequences

- API keys for cloud providers must be configured (env vars). Missing keys →
  the affected axis variants are disabled in the sweep planner UI rather than
  failing at runtime.
- Cost tracking becomes load-bearing (was optional in original PRD) — the
  leaderboard's cost column is the operator's primary lens on the cloud
  trade-off, so per-call token capture and the static price table are now part
  of the core, not portfolio polish.
- Self-preference bias is exacerbated when the judge LLM is local and the
  generator is cloud (or vice versa). The leaderboard flags judge/generator
  family mismatches.
