# 05 — Generator axis: Ollama + OpenAI + Anthropic

**Status:** needs-triage
**Type:** AFK

## What to build

Refactor generation behind a `Generator` interface and add cloud backends
(OpenAI, Anthropic) alongside the existing Ollama backend. All three are
called through the same OpenAI-compatible HTTP client.

- `Generator` interface: `chat(messages, ...) -> GeneratedResponse`, including
  token counts.
- Implementations:
  - `OllamaGenerator` — OpenAI-compatible HTTP against the local Ollama
    service; accepts any model name pulled into Ollama
  - `OpenAIGenerator` — OpenAI API
  - `AnthropicGenerator` — Anthropic via their OpenAI-compatible endpoint (or
    thin adapter)
- API keys read from env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`); missing
  key disables that backend in the React dropdown.
- `POST /datasets/:id/query` accepts a `generator` parameter
  (e.g., `ollama:qwen2.5:14b`, `openai:gpt-4o-mini`,
  `anthropic:claude-haiku-4-5`).
- For Ollama backends, BenchRag verifies the model is pulled at request time;
  if missing, return a structured error with the `ollama pull` command to fix.
- Chat page: dropdown for generator; disabled generators (missing keys or
  missing local model) are visually marked.
- Trace records which generator was used.

## Approach

Build with TDD (red-green-refactor). Write failing tests first for the
deterministic logic in this slice; implement the minimum to pass; refactor.
Thin wrapper layers (FastAPI routes, React components that just render data)
are covered by smoke tests at most, not unit tests. Per PRD §Testing
Decisions.

## Acceptance criteria

- [ ] All three Generator implementations return valid GeneratedResponse
      objects against a smoke test
- [ ] Missing API keys disable the corresponding cloud backend in the React
      dropdown
- [ ] Missing Ollama model surfaces a structured error with remediation
      instructions
- [ ] Trace shows which generator was used

## Blocked by

- 01-walking-skeleton.md
