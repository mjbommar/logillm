# Phase 10 — Optimizers

Design sources: docs/design/10-optimizers.md, 10.1-optimizer-comparison.md, 10.2-optimizer-implementation-guide.md, 10.3-optimizer-summary.md, 10.4-optimizer-proposals.md

- Phase Acceptance Criteria
  - Base protocol, event system, evaluation framework, and algorithms implemented.
  - Proposal system and recipes functional; performance baselines recorded.
  - Tests (unit/integration/perf) pass; documentation finalized.

- Testing Scope
  - Unit: protocol conformance, mutation operations, event emission.
  - Integration: end-to-end optimization on sample datasets; reproducibility.
  - Performance: convergence speed, throughput, resource usage.
  - Integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

- [ ] 000 — Plain English API: Primary interface (task-000-plain-english-api.md)
- [ ] 001 — Base protocol & composition (task-001-base-protocol.md)
- [ ] 002 — Mutation types (task-002-mutation-types.md)
- [ ] 003 — Event system (task-003-event-system.md)
- [ ] 004 — Evaluation framework (task-004-evaluation-framework.md)
- [ ] 005 — Algorithm: SIMBA (task-005-simba.md)
- [ ] 006 — Algorithm: MIPROv2 (task-006-miprov2.md)
- [ ] 007 — Algorithm: CoOptimizer (task-007-cooptimizer.md)
- [ ] 008 — Recipes: quickstart/production (task-008-recipes.md)
- [ ] 010 — Performance & tests (task-010-performance-tests.md)
- [ ] 011 — Proposal system (task-011-proposals.md)
- [ ] 012 — Comparison & summary docs (task-012-comparison-summary.md)
