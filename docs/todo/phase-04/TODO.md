# Phase 04 — Providers

Design source: docs/design/04-providers.md

- Phase Acceptance Criteria
  - BaseProvider + factory + registry implemented; OpenAI/Anthropic/Google working.
  - Streaming, hyperparameters, output modes, and observability verified.
  - Cross-provider parity tests green; docs and examples published.

- Testing Scope
  - Unit: registry metadata, factory selection, hyperparameter mapping.
  - Integration: real provider calls, multimodal content, streaming.
  - Performance: init time, streaming latency, concurrency.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — BaseProvider and ProviderFactory (task-001-base-factory.md)
- [ ] 002 — Model registry & metadata (task-002-model-registry.md)
- [ ] 003 — Message/content support (multimodal) (task-003-message-content.md)
- [ ] 004 — Hyperparameter management (task-004-hyperparameters.md)
- [ ] 005 — Output modes (NATIVE/TOOL/PROMPTED) (task-005-output-modes.md)
- [ ] 006 — Streaming & performance (task-006-streaming-performance.md)
- [ ] 007 — Error mapping & resilience (task-007-error-mapping.md)
- [ ] 008 — Observability hooks (task-008-observability.md)
- [ ] 009 — Optional deps & bundles (task-009-optional-deps.md)
- [ ] 010 — Parity & tests (task-010-parity-tests.md)
