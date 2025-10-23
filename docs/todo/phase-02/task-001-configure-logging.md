# Task 001: Logging Configuration API ✅

Goal
- Implement `configure_logging(config=..., mask_sensitive_data=...)` and `get_logger(name)`. ✅

Deliverables
- Config-driven setup with sane defaults and environment overrides. ✅

Implementation
- Created `logillm/logging/base.py` with:
  - LoggingConfig model with environment override support ✅
  - StructuredLogger class with thread-safe operations ✅
  - configure_logging() function with idempotent initialization ✅
  - get_logger() factory with caching ✅
  - Console, File, and JSONL handlers ✅
  - PII masking support ✅
- Created comprehensive test suite (19 tests passing) ✅

Acceptance Criteria
- One-call initialization; thread-safe; idempotent; logs startup configuration. ✅

References
- docs/design/02-logging.md §2.1, §2.3
- AGENTS.md: Logging section

