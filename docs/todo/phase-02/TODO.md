# Phase 02 — Logging & Observability

Design source: docs/design/02-logging.md

- Phase Acceptance Criteria
  - All tasks completed and documented.
  - Unit tests for event types, handlers, masking, and context pass.
  - Load/perf tests demonstrate overhead within SLAs (§9); OTLP optional.
  - Logging guide and examples updated.

- Testing Scope
  - Unit: event schemas, JSONL/formatter, contextvars propagation, masking.
  - Integration: config→logging wiring, providers/tools/agents emitting events.
  - Performance: throughput, queue backpressure, memory.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 001 — Logging configuration API (task-001-configure-logging.md)
- [ ] 002 — Event types & structured logging (task-002-event-types.md)
- [ ] 003 — Context management (sync/async) (task-003-context-management.md)
- [ ] 004 — Handlers: JSONL/Text/OpenTelemetry (task-004-handlers.md)
- [ ] 005 — PII masking & security (task-005-pii-masking.md)
- [ ] 006 — Integration patterns (config/providers/agents) (task-006-integration-patterns.md)
- [ ] 007 — Performance & backpressure (task-007-performance.md)
- [ ] 008 — Metrics interface (task-008-metrics-interface.md)
- [ ] 009 — Testing strategy (unit/integration/perf) (task-009-testing.md)
<!-- Removed: no v4/DSPy migration requirement. -->
