# Task 004: Multi-Source Loading (file/env/code)

Goal
- Support config sources: file(s), env, in-code overrides, with deterministic merge.

Deliverables
- Source registry; loaders for YAML/TOML/JSON and `dict`.
- Merge strategy (deep, last-wins) with change events.

Steps
- Implement `load_from_file(s)`; normalize keys; deep-merge.
- Integrate env overlay (Task 003) and code overrides.

Acceptance Criteria
- Order-controlled merge; emits `ConfigChanged` events.
- Snapshot before/after diffs available.

References
- docs/design/01-configuration.md §2.4, §2.5
- AGENTS.md: Logging of lifecycle events

