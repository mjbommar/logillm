# LogiLLM v5 — Project TODO Plan

Last Updated: 2025-09-28

Status legend: [ ] not started, [x] complete, [-] in progress

- [ ] Phase 01 — Configuration (docs/design/01-configuration.md)
- [ ] Phase 02 — Logging & Observability (docs/design/02-logging.md)
- [ ] Phase 03 — Exceptions & Error Handling (docs/design/03-exception-errors.md)
- [ ] Phase 04 — Providers (docs/design/04-providers.md)
- [ ] Phase 05 — Signatures (docs/design/05-signatures.md)
- [ ] Phase 06 — Agents & Modules (docs/design/06-agents-modules.md)
- [ ] Phase 07 — Adapters (docs/design/07.1-adapters-core.md, docs/design/07.2-adapters-parsing.md)
- [ ] Phase 08 — Tools & Function Calling (docs/design/08-tools.md)
- [ ] Phase 09 — Core Execution (docs/design/09-core-execution.md)
- [ ] Phase 10 — Optimizers (docs/design/10-optimizers.md, 10.1/10.2/10.3/10.4)

Notes
- Phases map 1:1 to design documents. Sub-docs (e.g., 07.x, 10.x) are included within their parent phase.
- Each phase folder has its own TODO.md and sequential `task-###-*.md` files.
- Adhere to AGENTS.md and CLAUDE.md for conventions, integration points, and testing guidance.

Project-wide Acceptance Criteria
- Every phase TODO shows all tasks completed with linked deliverables.
- Each task file includes explicit Acceptance Criteria and references to the relevant design sections.
- Tests: unit + integration (and performance where defined) added per phase and passing locally.
- Documentation: APIs and examples updated alongside implementation.

Default Integration Test Models
- anthropic: `claude-sonnet-4-20250514`
- openai: `gpt-5-mini`
- google-genai: `gemini-2.5-flash`

## Test Status (2025-09-28 - RESET)
- Agent tests: pending re-run
- Unit tests: pending re-run
- Error resilience suite: pending re-run
- Observability & state management: pending validation
- Core functionality: revert verification in progress
