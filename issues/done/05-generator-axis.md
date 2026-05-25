# 05 — Generator axis: Ollama + OpenAI + Anthropic

**Status:** done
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

- [x] All three Generator implementations return valid GeneratedResponse
      objects against a smoke test
- [x] Missing API keys disable the corresponding cloud backend in the React
      dropdown
- [x] Missing Ollama model surfaces a structured error with remediation
      instructions
- [x] Trace shows which generator was used

## Implementation notes

- ``benchrag/generation/`` is now a small package: ``base`` (Generator
  protocol + GeneratedResponse + ``parse_generator_id`` /
  ``parse_openai_chat_response``), ``ollama`` (OllamaGenerator + legacy
  ``chat()`` helper + ``list_ollama_models``), ``openai``, ``anthropic``,
  ``registry``.
- Generator id format is ``<provider>:<model>``. ``parse_generator_id``
  splits on the first colon only because Ollama model names contain
  colons (``qwen2.5:7b-instruct``).
- ``ProviderRegistry`` is the single source of truth for availability:
  cloud rows are gated on env vars, ollama rows on the local tag list.
  Both inputs are injectable so tests don't touch real env / network.
- All three backends call the OpenAI-compatible
  ``/v1/chat/completions`` endpoint. Anthropic's compat surface lives at
  ``https://api.anthropic.com/v1/chat/completions`` so no shape adapter
  was needed.
- Ollama verifies the model is pulled at request time (via
  ``/api/tags``); missing model raises ``OllamaModelMissingError`` with
  the ``ollama pull <model>`` hint. The error string is the user-facing
  remediation.
- Trace gains a ``generator`` column (migration ``0004_traces_add_generator``,
  default ``""`` for old rows). ``QueryRequest`` accepts a
  ``generator: str | None`` field; ``None`` falls back to
  ``ollama:<settings.ollama_model>``.
- The default-generator path still flows through the slice-01 free
  function ``chat(...)`` so the existing fake-pipeline smoke tests keep
  monkeypatching the same symbol. Non-default ids go through
  ``ProviderRegistry``.
- React: ``GET /generators`` populates a second dropdown next to the
  retriever; unavailable rows are ``disabled`` and show their reason
  inline. The Trace page surfaces the generator id next to the retriever
  in the timeline header.

## Blocked by

- 01-walking-skeleton.md
