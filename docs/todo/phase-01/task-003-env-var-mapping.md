# Task 003: Environment Variable Mapping

Goal
- Implement `LOGILLM_*` env overlay with nested field support and type-correct parsing.

Deliverables
- Env loader translating `LOGILLM_PROVIDERS__OPENAI__API_KEY` style to model fields.
- Precedence rules: code > env > file defaults (configurable per §2.4).

Steps
- Build prefix scanner and double-underscore nesting parser.
- Add casting for bool/int/float/JSON.

Acceptance Criteria
- Env-only bootstrap works with minimal file config.
- Conflict resolution follows documented precedence.

References
- docs/design/01-configuration.md §2.4, Appendix B
- AGENTS.md: “Favor environment variables”

