# Task 005: Validation Strategy

Goal
- Centralize schema and runtime validation with helpful errors and suggestions.

Deliverables
- Pydantic validators plus custom cross-field checks.
- Consistent error format consumable by exceptions module.

Steps
- Implement validators with `@model_validator`/`@field_validator`.
- Add `explain()` helper to surface constraints.

Acceptance Criteria
- Invalid configs produce actionable messages and `suggestions`.

References
- docs/design/01-configuration.md §2.6
- docs/design/03-exception-errors.md (error context)

