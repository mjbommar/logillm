# Phase 06 — Agents & Modules

Design source: docs/design/06-agents-modules.md

- Phase Acceptance Criteria
  - Base module + required module types implemented; execution modes working.
  - Tool/MCP integration, validation, and optimization hooks verified.
  - Observability metrics emitted; tests pass; docs updated.

- Testing Scope
  - Unit: module behaviors, hooks, state, error handling.
  - Integration: tools/MCP, provider calls, composition.
  - Performance: overhead, concurrency, resource usage.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Base module pattern (task-001-base-module.md)
- [ ] 002 — Module types (Predict/CoT/ReAct/Retry/Refine/Program) (task-002-module-types.md)
- [ ] 003 — Execution modes (batch/parallel/streaming) (task-003-execution-modes.md)
- [ ] 004 — Tool integration (pydantic-ai/MCP) (task-004-tool-integration.md)
- [ ] 005 — Optimization hooks & parameters (task-005-optimization-hooks.md)
- [ ] 006 — State management & checkpoints (task-006-state-checkpoints.md)
- [ ] 007 — Error handling & resilience (task-007-error-resilience.md)
- [ ] 008 — Observability & metrics (task-008-observability-metrics.md)
- [ ] 009 — Testing & docs (task-009-testing-docs.md)
