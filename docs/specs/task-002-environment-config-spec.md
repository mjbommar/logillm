# Test Specification: Environment Configuration Helpers

## Component Under Test
`logillm.models.environment` - Environment configuration and model recommendation utilities

## Test Categories

### 1. Environment Detection Tests

#### Test: `test_detect_api_keys`
- **Purpose**: Verify detection of provider API keys in environment
- **Setup**: Mock environment variables with various API keys
- **Expected**: Correctly identify available providers
- **Edge Cases**:
  - No API keys set
  - Multiple API keys set
  - Invalid/empty API key values
  - Deprecated key names (e.g., OPENAI_KEY vs OPENAI_API_KEY)

#### Test: `test_validate_environment`
- **Purpose**: Validate environment setup for specific providers
- **Setup**: Various environment configurations
- **Expected**: Return validation status and missing requirements
- **Edge Cases**:
  - Missing required variables
  - Invalid base URLs
  - Conflicting configurations

### 2. Model Recommendation Tests

#### Test: `test_recommend_model_for_use_case`
- **Purpose**: Recommend appropriate model based on use case
- **Setup**: Various use cases (chat, analysis, translation, etc.)
- **Expected**: Return suitable model string with rationale
- **Test Cases**:
  - "chat" → fast, conversational model
  - "analysis" → powerful reasoning model
  - "translation" → multilingual model
  - "code" → code-optimized model
  - "multimodal" → image-capable model

#### Test: `test_recommend_model_with_constraints`
- **Purpose**: Recommend model with specific constraints
- **Setup**: Constraints like cost, latency, context length
- **Expected**: Best model meeting constraints
- **Test Cases**:
  - Low cost → smaller models
  - Low latency → fast models
  - Long context → 100k+ context models
  - Multimodal → image/audio capable

#### Test: `test_fallback_recommendations`
- **Purpose**: Provide fallback options when primary unavailable
- **Setup**: Limited API keys available
- **Expected**: Recommend best available option
- **Edge Cases**:
  - Only OpenAI available
  - Only Anthropic available
  - No API keys (suggest test model)

### 3. Model Configuration Tests

#### Test: `test_get_model_info`
- **Purpose**: Retrieve model capabilities and metadata
- **Setup**: Various model identifiers
- **Expected**: Return model info dictionary
- **Test Data**:
  - "gpt-5-mini" → {context: 128k, multimodal: true, ...}
  - "claude-sonnet-4-20250514" → {context: 200k, ...}
  - "gemini-2.5-flash" → {context: 1M, ...}

#### Test: `test_format_model_string`
- **Purpose**: Format model strings correctly for pydantic-ai
- **Setup**: Various model names and providers
- **Expected**: Properly formatted "provider:model" strings
- **Test Cases**:
  - ("openai", "gpt-5") → "openai:gpt-5"
  - ("anthropic", "claude-sonnet-4-20250514") → "anthropic:claude-sonnet-4-20250514"
  - ("google", "gemini-2.5-flash") → "google-gla:gemini-2.5-flash"

#### Test: `test_parse_model_string`
- **Purpose**: Parse model strings into components
- **Setup**: Various model string formats
- **Expected**: Tuple of (provider, model_name)
- **Test Cases**:
  - "openai:gpt-5" → ("openai", "gpt-5")
  - "gpt-5" → ("openai", "gpt-5")  # Default provider
  - "test" → ("test", "test")  # Test model

### 4. Configuration Helper Tests

#### Test: `test_configure_env_interactive`
- **Purpose**: Test interactive environment setup
- **Setup**: Mock user input and file operations
- **Expected**: Create proper .env file with guidance
- **Test Flow**:
  1. Detect missing keys
  2. Prompt for values
  3. Validate inputs
  4. Write .env file

#### Test: `test_get_provider_config`
- **Purpose**: Get provider-specific configuration
- **Setup**: Various provider setups
- **Expected**: Complete configuration dictionary
- **Test Cases**:
  - OpenAI with custom base URL
  - Anthropic with version header
  - Google with service account
  - Azure OpenAI configuration

#### Test: `test_validate_api_key_format`
- **Purpose**: Validate API key format for providers
- **Setup**: Various API key strings
- **Expected**: Validation result with error details
- **Test Cases**:
  - Valid OpenAI key format (sk-...)
  - Valid Anthropic key format
  - Invalid formats
  - Empty/None values

### 5. Cost and Usage Tests

#### Test: `test_estimate_cost`
- **Purpose**: Estimate cost for model usage
- **Setup**: Model and token counts
- **Expected**: Cost estimate in USD
- **Test Cases**:
  - GPT-5 with 1000 tokens
  - Claude Sonnet 4 with images
  - Gemini 2.5 with long context

#### Test: `test_get_rate_limits`
- **Purpose**: Get rate limit information
- **Setup**: Various models and tiers
- **Expected**: Rate limit dictionary
- **Test Data**:
  - Free tier limits
  - Paid tier limits
  - Enterprise limits

### 6. Integration Tests

#### Test: `test_full_environment_setup`
- **Purpose**: Test complete environment configuration flow
- **Setup**: Fresh environment
- **Expected**: Working configuration for all providers
- **Test Flow**:
  1. Check environment
  2. Detect available providers
  3. Validate configurations
  4. Test with actual API calls

#### Test: `test_model_compatibility_matrix`
- **Purpose**: Verify model compatibility information
- **Setup**: Load model compatibility data
- **Expected**: Accurate capability matrix
- **Validations**:
  - Multimodal support
  - Streaming support
  - Tool calling support
  - Structured output support

### 7. Error Handling Tests

#### Test: `test_handle_missing_dependencies`
- **Purpose**: Handle missing optional dependencies gracefully
- **Setup**: Mock import errors
- **Expected**: Helpful error messages with installation instructions

#### Test: `test_handle_invalid_configurations`
- **Purpose**: Handle invalid configurations gracefully
- **Setup**: Various invalid configs
- **Expected**: Clear error messages with fix suggestions

## Test Data

### Mock Environment Variables
```python
MOCK_ENVS = {
    "complete": {
        "OPENAI_API_KEY": "sk-test123",
        "ANTHROPIC_API_KEY": "test-anthropic",
        "GOOGLE_API_KEY": "test-google",
    },
    "partial": {
        "OPENAI_API_KEY": "sk-test123",
    },
    "empty": {},
}
```

### Model Metadata
```python
MODEL_INFO = {
    "gpt-5-mini": {
        "context_length": 128000,
        "multimodal": True,
        "cost_per_1k_input": 0.00015,
        "cost_per_1k_output": 0.0006,
    },
    "claude-sonnet-4-20250514": {
        "context_length": 200000,
        "multimodal": True,
        "cost_per_1k_input": 0.003,
        "cost_per_1k_output": 0.015,
    },
}
```

## Coverage Requirements
- Line coverage: > 95%
- Branch coverage: > 90%
- All public APIs tested
- All error paths tested

## Performance Requirements
- Model recommendation: < 10ms
- Environment validation: < 50ms
- Configuration loading: < 100ms