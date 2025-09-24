# Phase 05 — Signatures

Design source: docs/design/05-signatures.md

- Phase Acceptance Criteria
  - Signature definition methods implemented with type-safe parsing/validation.
  - Field system, factory, integration, and multimodal support verified.
  - Unit/integration/perf tests pass; docs and examples updated.

- Testing Scope
  - Unit: parser variations, type coercion, field metadata, errors.
  - Integration: adapters, providers, agents; multimodal round-trips.
  - Performance: parse/validate latency, memory.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Signature definition methods (task-001-definition-methods.md)
- [ ] 002 — Type system & coercion (task-002-type-system.md)
- [ ] 003 — Field management (task-003-field-management.md)
- [ ] 004 — Validation & constraints (task-004-validation-constraints.md)
- [ ] 005 — Example management (task-005-examples.md)
- [ ] 006 — Parser architecture (task-006-parser-architecture.md)
- [ ] 007 — Factory system (task-007-factory-system.md)
- [ ] 008 — Integration layer (pydantic-ai) (task-008-integration-layer.md)
- [ ] 009 — Multimodal support (task-009-multimodal.md)
- [ ] 010 — Testing & docs (task-010-testing-docs.md)
