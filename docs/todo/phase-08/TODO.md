# Phase 08 — Tools & Function Calling

Design source: docs/design/08-tools.md

- Phase Acceptance Criteria
  - Tool registry, decorators, explicit registration, and toolsets implemented.
  - MCP integration demo works; breakers/retry wired; integration flows validated.
  - Tests (unit/integration/perf) pass; docs updated.

- Testing Scope
  - Unit: registry ops, schema generation, decorators, error handling.
  - Integration: ReAct/Act flows through providers/adapters/signatures.
  - Performance: registration, concurrent execution, trajectory size.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Tool registry core (task-001-registry.md)
- [ ] 002 — Decorator registration (task-002-decorator.md)
- [ ] 003 — Explicit registration (task-003-explicit.md)
- [ ] 004 — Toolsets & discovery (task-004-toolsets.md)
- [ ] 005 — MCP integration (task-005-mcp.md)
- [ ] 006 — Circuit breakers & retry (task-006-circuit-retry.md)
- [ ] 007 — Integration matrix & flows (task-007-integration-matrix.md)
- [ ] 008 — Implementation plan steps (task-008-implementation-plan.md)
- [ ] 009 — Testing & docs (task-009-testing-docs.md)
