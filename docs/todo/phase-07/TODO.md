# Phase 07 — Adapters (Core & Parsing)

Design sources: docs/design/07.1-adapters-core.md, docs/design/07.2-adapters-parsing.md

- Phase Acceptance Criteria
  - Adapter interface and formats implemented; JSON/Chat adapters functional.
  - Parsing, repair strategies, and specialized handlers validated.
  - Golden prompt tests and parser robustness tests pass; docs updated.

- Testing Scope
  - Unit: prompt assembly, parsing, repair, signature validation.
  - Integration: end-to-end prompt→response→parse with providers.
  - Robustness: fuzz inputs, malformed responses, performance profiling.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Adapter foundations & formats (task-001-adapter-core.md)
- [ ] 002 — JSONAdapter (prompting + parsing) (task-002-json-adapter.md)
- [ ] 003 — ChatAdapter (prompting + parsing) (task-003-chat-adapter.md)
- [ ] 004 — Specialized handlers (tables/code/markdown) (task-004-special-handlers.md)
- [ ] 005 — Signature validation & error surfaces (task-005-signature-validation.md)
- [ ] 006 — Testing (golden prompts/parsers) (task-006-testing.md)
