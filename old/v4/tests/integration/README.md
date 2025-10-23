# Integration Tests for Real API Providers

This directory contains comprehensive integration tests that use **real API calls** to verify the complete provider system implementation.

## ⚠️ Important Notes

- **These tests make real API calls** and will consume API credits/tokens
- **API keys must be provided** via environment variables
- **Costs are minimized** by using cheaper models (gpt-4o-mini, claude-3-haiku, gemini-1.5-flash)
- **Rate limiting** is implemented to avoid hitting API limits during tests

## Required Environment Variables

Set the following environment variables for the providers you want to test:

```bash
# OpenAI
export OPENAI_API_KEY="your-openai-api-key"

# Anthropic
export ANTHROPIC_API_KEY="your-anthropic-api-key"

# Google
export GOOGLE_API_KEY="your-google-api-key"

# Azure OpenAI (optional)
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-azure-key"

# Google Service Account (optional)
export GOOGLE_APPLICATION_CREDENTIALS="/path/to/service-account.json"
```

## Running the Tests

### Quick Unit Tests Only
```bash
# Run only unit tests (no API calls)
pytest -m unit
```

### Integration Tests with API Keys
```bash
# Run all integration tests (requires API keys)
pytest tests/integration/

# Run specific provider tests
pytest tests/integration/ -m requires_openai
pytest tests/integration/ -m requires_anthropic
pytest tests/integration/ -m requires_google

# Run with verbose output
pytest tests/integration/ -v

# Run without slow tests
pytest tests/integration/ -m "not slow"
```

### Run Specific Test Files
```bash
# Core provider functionality
pytest tests/integration/test_providers_real.py

# Streaming functionality
pytest tests/integration/test_streaming_real.py

# Error handling and edge cases
pytest tests/integration/test_error_handling_real.py
```

## Test Structure

### test_providers_real.py
Comprehensive tests covering:
- Basic text completion for all providers
- Structured output with Pydantic models
- Multiple field handling
- Adapter integration (JSON, Chat, Markdown)
- Azure OpenAI support
- Google service account authentication
- Performance and cost tracking
- Multi-provider consistency

### test_streaming_real.py
Streaming-specific tests covering:
- Basic streaming responses
- Stream interruption and recovery
- Structured output in streaming mode
- Performance characteristics
- Cross-provider streaming consistency
- Concurrent streaming requests
- Error handling in streaming mode

### test_error_handling_real.py
Error handling and edge cases:
- Invalid model names
- Invalid API keys
- Rate limit handling
- Network timeouts
- Content policy violations
- Quota exceeded scenarios
- Provider recovery after errors
- Connection stability

### conftest.py
Shared fixtures and configuration:
- Provider factory functions with rate limiting
- Cost tracking and reporting
- Timeout management
- Test data generators
- Error handling utilities

## Test Categories

Tests are marked with these categories:

- `@pytest.mark.integration` - Real API integration tests
- `@pytest.mark.requires_openai` - Requires OpenAI API key
- `@pytest.mark.requires_anthropic` - Requires Anthropic API key
- `@pytest.mark.requires_google` - Requires Google API key
- `@pytest.mark.requires_azure` - Requires Azure OpenAI
- `@pytest.mark.requires_any_api` - Requires at least one API key
- `@pytest.mark.slow` - Tests that take >5 seconds
- `@pytest.mark.expensive` - Tests that may cost more
- `@pytest.mark.asyncio` - Async tests

## Cost Control Measures

1. **Cheap Models**: Uses the most cost-effective models available
   - OpenAI: gpt-4o-mini
   - Anthropic: claude-3-haiku  
   - Google: gemini-1.5-flash

2. **Rate Limiting**: Built-in delays between requests to avoid rate limits

3. **Short Prompts**: Uses concise test prompts to minimize token usage

4. **Smart Skipping**: Tests are automatically skipped if API keys aren't available

5. **Cost Tracking**: Reports estimated costs at the end of test runs

## Expected API Costs

Rough estimates for a full test run (actual costs may vary):

- **OpenAI**: ~$0.01-0.05 USD
- **Anthropic**: ~$0.005-0.03 USD  
- **Google**: ~$0.003-0.02 USD

**Total estimated cost per full run: ~$0.02-0.10 USD**

## Troubleshooting

### Tests Are Skipped
- Check that environment variables are set correctly
- Verify API keys are valid and have sufficient credits
- Ensure models are available in your region

### Rate Limit Errors
- Tests include rate limiting, but you may need to increase delays
- Consider running fewer tests in parallel
- Check your API usage limits

### Authentication Errors
- Verify API keys are correct and active
- For Azure OpenAI, check endpoint URL format
- For Google, verify service account permissions

### Timeout Errors
- Some models may be slower than others
- Network conditions can affect response times
- Consider increasing timeout values for slow networks

## Adding New Tests

When adding new integration tests:

1. **Use appropriate markers** (`@pytest.mark.requires_*`)
2. **Keep costs low** by using short prompts and cheap models
3. **Handle errors gracefully** - API failures should not fail tests unexpectedly
4. **Add rate limiting** for new provider interactions
5. **Test with real signatures** from the LogiLLM signature system
6. **Verify structured output** matches expected Pydantic models
7. **Check for deprecation warnings** in all new code

## Continuous Integration

For CI/CD pipelines:

```yaml
# GitHub Actions example
- name: Run Integration Tests
  env:
    OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
    GOOGLE_API_KEY: ${{ secrets.GOOGLE_API_KEY }}
  run: |
    pytest tests/integration/ -m "not expensive and not slow"
```

Set API keys as repository secrets, and consider running only essential tests in CI to control costs.