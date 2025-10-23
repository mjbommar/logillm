# Task 005: PII Masking & Security ✅

Goal
- Mask sensitive fields; avoid logging secrets; support opt-in payload redaction. ✅

Acceptance Criteria
- No secrets in logs when `mask_sensitive_data=True`; unit tests for masking. ✅

Implementation
- Created `SensitiveDataMasker` class in `handlers.py` with regex patterns ✅
  - Detects and masks: API keys, tokens, emails, SSNs, credit cards, phones, IPs
  - Supports custom pattern addition
  - Recursive masking for nested data structures
  - Smart key-based detection for dictionary values

- Created `AuditLogger` class for security audit trails ✅
  - Logs access events
  - Logs configuration changes
  - Logs security-relevant events
  - Optional file-based persistence

- Enhanced `StructuredLogger` integration ✅
  - Uses `SensitiveDataMasker` when `mask_sensitive_data=True`
  - Masks both message content and extra data
  - Remains opt-in (disabled by default)

- Comprehensive test suite (20 tests) ✅
  - Pattern-based masking for various PII types
  - Recursive masking for complex structures
  - Opt-in behavior verification
  - Custom pattern support

Key Features
- **Opt-in by default**: `mask_sensitive_data=False` ensures no unwanted redaction
- **Comprehensive patterns**: Detects common PII formats automatically
- **Extensible**: Add custom patterns via `add_pattern()`
- **Performance**: Compiled regex patterns for efficiency
- **Safe fallback**: Errors in masking don't crash logging

Usage Example
```python
# Enable masking via config
config = LoggingConfig(mask_sensitive_data=True)
logger = StructuredLogger("app", config)

# Sensitive data is automatically masked
logger.info("User email: john@example.com")  # Logs: "User email: ***@***.***"

# Works with structured data too
logger.info("Login", extra={
    "api_key": "sk-123456",  # Masked as "sk-***"
    "credit_card": "4111111111111111"  # Masked as "****-****-****-****"
})
```

References
- docs/design/02-logging.md §2.6 Security and Privacy
- AGENTS.md: PII masking guidance
