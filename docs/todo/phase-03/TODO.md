# Phase 03 — Exceptions & Error Handling

Design source: docs/design/03-exception-errors.md

- Phase Acceptance Criteria
  - Exception hierarchy implemented with context/suggestions and recoverable flags.
  - Retry, breaker, and mapping policies validated; masking enforced.
  - Unit/integration/error-injection tests pass; documentation updated.

- Testing Scope
  - Unit: hierarchy, status conversion, retry timing, breaker states.
  - Integration: provider error mapping, log enrichment, correlation IDs.
  - Fault injection: synthetic provider errors; ensure correct classification.

- [ ] 001 — Exception hierarchy (task-001-exception-hierarchy.md)
- [ ] 002 — HTTP status conversion (task-002-status-conversion.md)
- [ ] 003 — Retry & backoff policies (task-003-retry-backoff.md)
- [ ] 004 — Circuit breakers (task-004-circuit-breakers.md)
- [ ] 005 — LLM I/O logging & masking (task-005-llm-io-logging.md)
- [ ] 006 — Error classification & suggestions (task-006-classification-suggestions.md)
- [ ] 007 — Context propagation (task-007-context-propagation.md)
- [ ] 008 — Testing strategy (task-008-testing.md)
<!-- Removed: no v4/DSPy migration requirement. -->
