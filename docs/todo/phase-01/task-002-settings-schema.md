# Task 002: Settings Schema (Pydantic)

Goal
- Define typed `ApplicationConfig` with sub-models for logging, providers, hyperparameters, execution, and health.

Deliverables
- Pydantic models with validation, defaults, and descriptions.
- `__all__`-safe public API.

Steps
- Sketch schema per §2.2 components; include `logging`, `providers`, `hyperparameters`.
- Add validators for cross-field constraints; forbid extra unless required.

Acceptance Criteria
- Model round-trips from YAML/JSON/env.
- Validation errors informative and structured.

References
- docs/design/01-configuration.md §2.2, §2.6, Appendix C
- AGENTS.md: Code conventions, configuration rules

