# Phase 04 — Pydantic-AI Integration

**Simplified Architecture**: LogiLLM uses pydantic-ai directly without custom provider system.

- Phase Acceptance Criteria
  - Signature-to-Agent adapter implemented; pydantic-ai integration working for OpenAI/Anthropic/Google. (Pending)
  - Hyperparameters and output modes work through pydantic-ai's native capabilities. (Pending)
  - Cross-provider compatibility tests green; thin adapter layer maintains LogiLLM interface. (Pending)

- Testing Scope
  - Unit: signature parsing, agent creation, parameter translation.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Signature-to-Agent adapter (task-001-signature-adapter.md)
- [ ] 002 — Environment configuration helpers (task-002-environment-config.md)
- [ ] 003 — Message/content support (multimodal) (task-003-message-content.md)
- [ ] 004 — Hyperparameter translation (task-004-hyperparameters.md)
- [ ] 005 — Output mode mapping (task-005-output-modes.md)
- [ ] 006 — Performance integration (task-006-performance.md)
- [ ] 007 — Error handling & pydantic-ai exception mapping (task-007-error-mapping.md)
- [ ] 009 — Optional dependencies management (task-009-optional-deps.md)
- [ ] 010 — Cross-provider compatibility tests (task-010-parity-tests.md)
