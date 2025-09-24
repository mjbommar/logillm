# Zero Deprecation Warning Policy

## CRITICAL: Professional Quality Standard

**LogiLLM maintains ZERO tolerance for deprecation warnings.** As an AI assistant helping with this codebase, you MUST:

### 1. Always Check for Deprecation Warnings

Before declaring any task complete:
```bash
# Test imports with warnings as errors
uv run python -W error::DeprecationWarning -c "from logillm import *"

# Run tests with warnings as errors
uv run python -W error::DeprecationWarning -m pytest tests/
```

### 2. Follow Pydantic Best Practices

**NEVER** access Pydantic class attributes on instances:
```python
# ❌ WRONG - Will cause deprecation warnings
self.model_fields
instance.model_config

# ✅ CORRECT - Future-proof
self.__class__.model_fields
type(instance).model_config
```

### 3. Use Modern Python Patterns

```python
# ❌ DEPRECATED
datetime.utcnow()

# ✅ MODERN
from datetime import datetime, UTC
datetime.now(UTC)
```

### 4. Test Everything You Write

Every code change must:
1. Run without deprecation warnings
2. Include tests that also run without warnings
3. Use proper type hints
4. Follow the patterns in PYDANTIC_GUIDELINES.md

### 5. Fix Warnings Immediately

If you encounter ANY deprecation warning:
1. STOP what you're doing
2. Fix the warning
3. Test the fix
4. Only then continue

### Why This Matters

- Users lose confidence when they see warnings
- Deprecation warnings = future breaking changes
- Professional libraries must be warning-free
- Many CI/CD pipelines treat warnings as errors

### Your Responsibility

As an AI assistant working on LogiLLM:
- **NEVER** ship code with deprecation warnings
- **ALWAYS** test with `-W error::DeprecationWarning`
- **PROACTIVELY** check for and fix warnings
- **EDUCATE** about proper patterns when reviewing code

This is non-negotiable. Zero warnings. Zero exceptions.