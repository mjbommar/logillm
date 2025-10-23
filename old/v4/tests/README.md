# LogiLLM Test Suite

## Test Organization

The LogiLLM test suite is organized into the following directories:

### `/tests/unit/`
Unit tests for individual components. Tests should be isolated and fast.
- `core/` - Core functionality tests
  - `signatures/` - Signature system tests
- (Add more as needed)

### `/tests/test_*/`
Feature-specific test directories:
- `test_config/` - Configuration system tests
- `test_exceptions/` - Exception handling tests
- `test_integration/` - Integration tests
- `test_logging/` - Logging system tests

## Important: Test File Naming

**CRITICAL**: Test file names must be unique across the entire test suite!

Python's import system requires unique module names. Having files with the same name in different directories (e.g., `test_base.py` in multiple locations) will cause import conflicts and pytest collection errors.

### Naming Convention

If you have common test file names, prefix them with their module:
- ❌ `tests/test_config/test_base.py` 
- ✅ `tests/test_config/test_config_base.py`

### Common Issues and Solutions

#### Issue: "import file mismatch" errors
```
imported module 'test_base' has this __file__ attribute:
  /path/to/tests/test_config/test_base.py
which is not the same as the test file we want to collect:
  /path/to/tests/unit/core/test_base.py
```

**Solution**: Rename one of the files to have a unique name.

#### Issue: Tests not collecting
**Solution**: 
1. Clear all pycache: `find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null`
2. Check for duplicate file names: `find tests -name "*.py" -type f | xargs -I {} basename {} | sort | uniq -d`
3. Rename any duplicates

## Running Tests

### Basic test run
```bash
uv run pytest tests/
```

### With coverage
```bash
uv run pytest tests/ --cov=logillm/
```

### Run specific test file
```bash
uv run pytest tests/unit/signatures/base/test_base.py -v
```

### With deprecation warnings as errors
```bash
uv run python -W error::DeprecationWarning -m pytest tests/
```

## Writing Tests

### Test Template
```python
"""Tests for [module name]."""

import pytest
from typing import Any

# Import what you're testing
from logillm.module.submodule import Thing


class TestThing:
    """Test Thing functionality."""
    
    def test_basic_functionality(self):
        """Test that Thing does what it should."""
        thing = Thing()
        assert thing.works() == True
    
    def test_edge_case(self):
        """Test Thing handles edge cases."""
        thing = Thing()
        with pytest.raises(ValueError):
            thing.do_invalid_operation()
```

### Best Practices

1. **Use descriptive test names**: `test_signature_creation_from_string` not `test_1`
2. **One assertion per test** when possible
3. **Use fixtures** for common setup
4. **Mark tests appropriately**: `@pytest.mark.unit`, `@pytest.mark.integration`
5. **Test both success and failure cases**
6. **Use parametrize for multiple similar tests**

## Test Coverage

We aim for >90% test coverage on critical paths:
- Signature system
- Provider integration
- Core modules
- Error handling

Run coverage report:
```bash
uv run pytest tests/ --cov=logillm/ --cov-report=html
open htmlcov/index.html
```

## Continuous Integration

Tests are run automatically on:
- Every push to main
- Every pull request
- Nightly builds

Tests must pass with:
- Zero failures
- Zero deprecation warnings
- >90% coverage on critical paths