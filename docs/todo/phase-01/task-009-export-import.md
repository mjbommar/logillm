# Task 009: Export/Import Configuration

Goal
- Export validated configuration to file and import back with versioned format.

Deliverables
- Exporter/importer with redaction options; versioned format.

Steps
- Implement `export_config(path, redact=True)`; `import_config(path)` with version awareness.

Acceptance Criteria
- Exported file restores exact runtime config; secrets redacted if requested.

References
- docs/design/01-configuration.md §2.5
- AGENTS.md: Keep secrets out of files/logs
