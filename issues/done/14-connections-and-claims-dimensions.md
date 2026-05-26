# 14 — Connections + Claims as benchmarked dimensions

**Status:** done
**Type:** AFK

## What to build

Add Connections and Claims as both interactive surfaces (Chat mode toggles)
and benchmarked dimensions on the leaderboard.

### Pydantic output schemas (HITL-resolved)

`benchrag/connections/models.py`:

```python
class Evidence(BaseModel):
    chunk_id: str
    quote: str

class Link(BaseModel):
    claim: str            # 1-sentence description of the link
    evidence: list[Evidence]
    confidence: float     # 0..1

class ConnectionReport(BaseModel):
    idea_a: str
    idea_b: str
    links: list[Link]
    no_connection_found: bool = False
```

`benchrag/claims/models.py`:

```python
class EvidenceLabel(str, Enum):
    SUPPORT = 'support'
    REFUTE = 'refute'
    NEUTRAL = 'neutral'

class ClaimEvidence(BaseModel):
    chunk_id: str
    quote: str
    label: EvidenceLabel

class Stance(str, Enum):
    SUPPORTED = 'supported'
    REFUTED = 'refuted'
    MIXED = 'mixed'
    NO_EVIDENCE = 'no_evidence'

class ClaimVerdict(BaseModel):
    claim: str
    stance: Stance
    confidence: float     # 0..1
    evidence: list[ClaimEvidence]
    rationale: str        # 1-3 sentence summary
```

Both produced by the `Generator` interface via Instructor.

### Golden data schemas (HITL-resolved)

Mirror the Pydantic shapes.

`data/datasets/<name>/golden/connections.json`:

```json
[
  {
    "id": "conn-001",
    "idea_a": "attention mechanisms",
    "idea_b": "memory efficiency",
    "expected_links": [
      {
        "claim_summary": "Flash Attention reduces peak memory by reordering ops",
        "expected_chunk_ids": ["c_42", "c_43"]
      }
    ],
    "notes": "hand-curated from chapter 7"
  }
]
```

`data/datasets/<name>/golden/claims.json`:

```json
[
  {
    "id": "claim-001",
    "claim": "Transformers always outperform LSTMs on long-context tasks.",
    "expected_stance": "refuted",
    "expected_evidence": [
      {"chunk_id": "c_55", "label": "refute"},
      {"chunk_id": "c_66", "label": "neutral"}
    ],
    "notes": "counter-example in chapter 12"
  }
]
```

### Services

- `ConnectionService.analyze(corpus, idea_a, idea_b) -> ConnectionReport`:
  retrieves evidence for A, for B, and for the combined query; LLM emits a
  `ConnectionReport` via Instructor.
- `ClaimService.analyze(corpus, claim) -> ClaimVerdict`: retrieves broadly,
  then LLM emits a `ClaimVerdict` via Instructor.

### Metrics (HITL-resolved)

**Connection metric** — Hungarian-style matching by chunk overlap:
- For each predicted link, find the golden link with maximum Jaccard chunk
  overlap.
- Match counts iff Jaccard overlap >= 0.5.
- `precision = matched / total_predicted`
- `recall = matched / total_golden`
- For each matched pair, the judge LLM scores claim-quality on 0..1 (does
  the predicted `claim` faithfully summarize the same relationship as the
  golden `claim_summary`).
- Composite `connection_score = F1 × mean(claim_quality_for_matched_links)`.

**Claim metric**:
- `stance_accuracy` — exact match against `expected_stance` (0 or 1 per
  claim, averaged across the golden set).
- `evidence_recall` — `|predicted_chunk_ids ∩ expected_chunk_ids| /
  |expected_chunk_ids|` per claim, averaged.
- `evidence_label_accuracy` — among the chunks present in both predicted and
  expected, fraction with matching `label`.
- Composite `claim_score = stance_accuracy × evidence_recall ×
  evidence_label_accuracy`.

Pure-function metric implementations; unit-tested against fixture inputs.

### Judge LLM (HITL-resolved)

Same configuration as QA's judge — configurable per eval run, default
`ollama:qwen2.5:14b-instruct`. The bias flag (judge_family ==
generator_family) applies identically to Connection and Claim metrics.

### UI

- Chat page gains a mode toggle: Ask / Connect / Claim.
- Connect mode: two inputs (idea A, idea B). Output renders `ConnectionReport`
  (links with claim, confidence, evidence quotes with chunk citations).
- Claim mode: single claim input. Output renders `ClaimVerdict` (stance pill,
  confidence, rationale, evidence table with per-row labels).
- Leaderboard adds `connection_score` and `claim_score` columns alongside QA
  metrics.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [x] `ConnectionService` and `ClaimService` produce Pydantic-validated
      outputs against the local generator (manual JSON-pull + Pydantic
      validation — see ``benchrag/generation/structured.py``; the
      Instructor library was not added since the existing
      ``judges.py`` already establishes this pattern and adding a dep
      isn't justified)
- [x] Golden formats are documented and a small example exists for a fixture
      dataset (see ``data/datasets/_example/golden/``)
- [x] Connection metric (Hungarian-style matching + F1 + claim-quality)
      computes against fixture inputs (unit-tested in
      ``tests/test_connections_metrics.py`` — 13 cases)
- [x] Claim metric (stance × evidence-recall × label-accuracy) computes
      against fixture inputs (unit-tested in
      ``tests/test_claims_metrics.py`` — 8 cases)
- [x] Chat page mode toggle works for all three modes; outputs render
      correctly (see ``Chat.tsx`` + 3 new tests in ``Chat.test.tsx``)
- [x] Leaderboard shows `connection_score` and `claim_score` columns
      alongside QA metrics (rendered as "n/a" for QA-only rows)
- [x] Structured-output parsing tests cover malformed LLM responses
      (``parse_structured`` returns ``None``; services emit
      ``no_connection_found=True`` / ``stance=no_evidence`` — covered
      by 5 tests in ``test_generation_structured.py`` + 4 service tests)

## Blocked by

- 09-qa-eval-harness.md
