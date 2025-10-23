# Test Specification: Hyperparameter Translation

## Component Under Test
`logillm.core.signatures.adapter.SignatureAdapter` - Translation of LogiLLM HyperparameterConfig to pydantic-ai ModelSettings

## Overview
The SignatureAdapter must translate LogiLLM's rich HyperparameterConfig system into pydantic-ai's ModelSettings format, handling provider-specific parameter naming, validation constraints, and cross-field dependencies.

## Test Categories

### 1. Basic Parameter Translation Tests

#### Test: `test_model_hyperparameters_to_model_settings`
- **Purpose**: Verify ModelHyperparameters fields map correctly to ModelSettings
- **Setup**: Create HyperparameterConfig with various ModelHyperparameters values
- **Expected**: Correct translation to pydantic-ai ModelSettings dictionary
- **Test Cases**:
  ```python
  # Basic mapping
  model_params = ModelHyperparameters(
      temperature=0.8,
      max_tokens=4096,
      top_p=0.9,
      frequency_penalty=0.5,
      presence_penalty=0.3,
      stop_sequences=["END", "STOP"],
      seed=42
  )
  expected_settings = {
      "temperature": 0.8,
      "max_tokens": 4096,
      "top_p": 0.9,
      "frequency_penalty": 0.5,
      "presence_penalty": 0.3,
      "stop_sequences": ["END", "STOP"],
      "seed": 42
  }
  ```

#### Test: `test_execution_hyperparameters_timeout_mapping`
- **Purpose**: Verify ExecutionHyperparameters.timeout_seconds maps to ModelSettings.timeout
- **Setup**: Various timeout configurations
- **Expected**: Correct timeout value in ModelSettings
- **Test Cases**:
  ```python
  exec_params = ExecutionHyperparameters(timeout_seconds=45)
  expected_settings = {"timeout": 45}
  ```

#### Test: `test_optional_parameter_handling`
- **Purpose**: Test handling of optional/None values
- **Setup**: HyperparameterConfig with optional fields set to None
- **Expected**: Optional fields excluded from ModelSettings
- **Test Cases**:
  - top_k=None → not included in ModelSettings
  - seed=None → not included in ModelSettings
  - Non-None optional values → included in ModelSettings

### 2. Provider-Specific Parameter Tests

#### Test: `test_gpt5_max_completion_tokens`
- **Purpose**: Test GPT-5 models use max_completion_tokens with structured output
- **Setup**: GPT-5 models with and without structured output
- **Expected**: Correct parameter name based on context
- **Test Cases**:
  ```python
  # GPT-5 with structured output (tools/JSON)
  model = "openai:gpt-5"
  has_structured_output = True
  expected_param = "max_completion_tokens"

  # GPT-5 without structured output
  model = "openai:gpt-5"
  has_structured_output = False
  expected_param = "max_tokens"

  # Other models always use max_tokens
  model = "anthropic:claude-sonnet-4"
  has_structured_output = True
  expected_param = "max_tokens"
  ```

#### Test: `test_model_specific_parameter_detection`
- **Purpose**: Test detection of models requiring special parameter handling
- **Setup**: Various model strings
- **Expected**: Correct parameter name selection
- **Test Cases**:
  - "gpt-5", "gpt-5-mini", "gpt-5-nano" → completion_tokens models
  - "openai:gpt-5-mini" → completion_tokens models
  - "gpt-4", "claude-sonnet-4", "gemini-2.5-flash" → standard models

#### Test: `test_provider_overrides`
- **Purpose**: Test provider-specific parameter overrides
- **Setup**: HyperparameterConfig with provider_overrides
- **Expected**: Provider overrides applied correctly
- **Test Cases**:
  ```python
  config = HyperparameterConfig(
      provider_overrides={
          "openai": {"temperature": 0.9, "top_p": 0.8},
          "anthropic": {"temperature": 0.7}
      }
  )
  # Test that provider overrides take precedence over base values
  ```

### 3. Parameter Validation Tests

#### Test: `test_temperature_range_validation`
- **Purpose**: Verify temperature validation (0.0-2.0)
- **Setup**: Various temperature values
- **Expected**: Valid values accepted, invalid values rejected
- **Test Cases**:
  - Valid: 0.0, 0.7, 1.0, 2.0
  - Invalid: -0.1, 2.1, None (when required)

#### Test: `test_top_p_range_validation`
- **Purpose**: Verify top_p validation (0.0-1.0)
- **Setup**: Various top_p values
- **Expected**: Valid values accepted, invalid values rejected
- **Test Cases**:
  - Valid: 0.0, 0.5, 1.0
  - Invalid: -0.1, 1.1

#### Test: `test_max_tokens_validation`
- **Purpose**: Verify max_tokens constraints (1-128000)
- **Setup**: Various max_tokens values
- **Expected**: Valid values accepted, invalid values rejected
- **Test Cases**:
  - Valid: 1, 4096, 128000
  - Invalid: 0, -1, 128001

#### Test: `test_penalty_range_validation`
- **Purpose**: Verify frequency/presence penalty validation (-2.0 to 2.0)
- **Setup**: Various penalty values
- **Expected**: Valid values accepted, invalid values rejected
- **Test Cases**:
  - Valid: -2.0, 0.0, 1.5, 2.0
  - Invalid: -2.1, 2.1

### 4. Cross-Field Validation Tests

#### Test: `test_streaming_batch_incompatibility`
- **Purpose**: Verify streaming and batch processing are mutually exclusive
- **Setup**: Various streaming/batch combinations
- **Expected**: Validation errors for incompatible combinations
- **Test Cases**:
  ```python
  # Invalid combination
  config = HyperparameterConfig(
      streaming=StreamingHyperparameters(enabled=True),
      parallel=ParallelExecutionHyperparameters(batch_size=5)
  )
  # Should raise ConfigurationError
  ```

#### Test: `test_deterministic_vs_sampling_validation`
- **Purpose**: Verify temperature=0 conflicts with sampling parameters
- **Setup**: Deterministic settings with sampling parameters
- **Expected**: Validation errors for conflicting configurations
- **Test Cases**:
  ```python
  # Invalid: temperature=0 with top_k
  config = HyperparameterConfig(
      model=ModelHyperparameters(temperature=0.0, top_k=50)
  )
  # Should raise ConfigurationError

  # Invalid: temperature=0 with top_p < 1.0
  config = HyperparameterConfig(
      model=ModelHyperparameters(temperature=0.0, top_p=0.8)
  )
  # Should raise ConfigurationError
  ```

#### Test: `test_retry_configuration_validation`
- **Purpose**: Verify exponential backoff configuration consistency
- **Setup**: Various retry configurations
- **Expected**: Validation errors for invalid retry setups
- **Test Cases**:
  ```python
  # Invalid: exponential_backoff=True with multiplier <= 1.0
  config = HyperparameterConfig(
      execution=ExecutionHyperparameters(
          exponential_backoff=True,
          backoff_multiplier=0.5
      )
  )
  # Should raise ConfigurationError
  ```

#### Test: `test_optimization_patience_validation`
- **Purpose**: Verify early stopping patience doesn't exceed total trials
- **Setup**: Various optimization configurations
- **Expected**: Validation errors for invalid patience settings
- **Test Cases**:
  ```python
  # Invalid: patience > n_trials
  config = HyperparameterConfig(
      optimization=OptimizationHyperparameters(
          n_trials=10,
          early_stopping_patience=15
      )
  )
  # Should raise ConfigurationError
  ```

### 5. Default Values and Edge Cases Tests

#### Test: `test_default_hyperparameter_values`
- **Purpose**: Verify default values are applied correctly
- **Setup**: Empty/minimal HyperparameterConfig
- **Expected**: Correct default values in ModelSettings
- **Test Cases**:
  ```python
  config = HyperparameterConfig()  # All defaults
  expected_defaults = {
      "temperature": 0.7,
      "max_tokens": 8192,
      "top_p": 1.0,
      "frequency_penalty": 0.0,
      "presence_penalty": 0.0,
      "stop_sequences": []
  }
  ```

#### Test: `test_partial_configuration_handling`
- **Purpose**: Test partial configurations with some fields specified
- **Setup**: HyperparameterConfig with subset of fields
- **Expected**: Specified values used, others default
- **Test Cases**:
  - Only temperature specified → other defaults applied
  - Only max_tokens specified → other defaults applied

#### Test: `test_empty_collections_handling`
- **Purpose**: Test handling of empty collections (lists, dicts)
- **Setup**: HyperparameterConfig with empty stop_sequences, provider_overrides
- **Expected**: Empty collections handled correctly
- **Test Cases**:
  - Empty stop_sequences → empty list in ModelSettings
  - Empty provider_overrides → no overrides applied

### 6. Translation Integration Tests

#### Test: `test_signature_adapter_integration`
- **Purpose**: Test full integration with SignatureAdapter.to_agent()
- **Setup**: Complete signature with HyperparameterConfig
- **Expected**: Agent created with translated ModelSettings
- **Test Cases**:
  ```python
  adapter = SignatureAdapter()
  config = HyperparameterConfig(
      model=ModelHyperparameters(temperature=0.8, max_tokens=4096)
  )

  agent = adapter.to_agent(
      signature=MySignature,
      model="openai:gpt-4",
      hyperparameters=config
  )

  # Verify agent has correct ModelSettings
  assert agent.model_settings["temperature"] == 0.8
  assert agent.model_settings["max_tokens"] == 4096
  ```

#### Test: `test_hyperparameter_priority_order`
- **Purpose**: Test parameter priority: explicit args > provider overrides > config defaults
- **Setup**: Overlapping parameter sources
- **Expected**: Correct priority order respected
- **Test Cases**:
  ```python
  config = HyperparameterConfig(
      model=ModelHyperparameters(temperature=0.5),
      provider_overrides={"openai": {"temperature": 0.7}}
  )

  # Explicit parameter should win
  agent = adapter.to_agent(
      signature=MySignature,
      model="openai:gpt-4",
      hyperparameters=config,
      temperature=0.9  # This should win
  )
  assert agent.model_settings["temperature"] == 0.9
  ```

### 7. Error Handling and Edge Cases

#### Test: `test_invalid_model_string_handling`
- **Purpose**: Test handling of invalid/malformed model strings
- **Setup**: Various invalid model strings
- **Expected**: Graceful handling or clear error messages
- **Test Cases**:
  - Empty string: ""
  - Invalid format: "invalid-model-string"
  - Missing provider: ":gpt-4"

#### Test: `test_unsupported_parameter_filtering`
- **Purpose**: Test filtering of parameters not supported by pydantic-ai
- **Setup**: HyperparameterConfig with LogiLLM-specific parameters
- **Expected**: Unsupported parameters filtered out
- **Test Cases**:
  - top_k (not in pydantic-ai ModelSettings) → filtered out
  - retry parameters → not included in ModelSettings
  - optimization parameters → not included in ModelSettings

#### Test: `test_type_conversion_edge_cases`
- **Purpose**: Test type conversions and edge cases
- **Setup**: Parameters with edge case values
- **Expected**: Correct type handling
- **Test Cases**:
  - Float vs int for numeric parameters
  - String vs numeric for seed values
  - Boolean vs string for flags

### 8. Performance Tests

#### Test: `test_translation_performance`
- **Purpose**: Verify translation performance is acceptable
- **Setup**: Large HyperparameterConfig objects
- **Expected**: Translation completes within performance bounds
- **Performance Requirements**:
  - Simple config: < 1ms
  - Complex config with overrides: < 5ms
  - Batch translation (100 configs): < 50ms

#### Test: `test_memory_usage`
- **Purpose**: Verify memory usage is reasonable
- **Setup**: Multiple translation operations
- **Expected**: No memory leaks, reasonable memory usage
- **Test Method**: Memory profiling with repeated operations

## Test Data and Fixtures

### Mock HyperparameterConfig Variants
```python
MINIMAL_CONFIG = HyperparameterConfig()

BASIC_CONFIG = HyperparameterConfig(
    model=ModelHyperparameters(
        temperature=0.8,
        max_tokens=4096,
        top_p=0.9
    )
)

COMPLETE_CONFIG = HyperparameterConfig(
    model=ModelHyperparameters(
        temperature=0.7,
        max_tokens=8192,
        top_p=0.95,
        top_k=50,
        frequency_penalty=0.1,
        presence_penalty=0.2,
        stop_sequences=["END", "STOP"],
        seed=42
    ),
    execution=ExecutionHyperparameters(
        timeout_seconds=60,
        max_retries=3
    ),
    provider_overrides={
        "openai": {"temperature": 0.9, "max_tokens": 4000},
        "anthropic": {"temperature": 0.6}
    }
)

GPT5_CONFIG = HyperparameterConfig(
    model=ModelHyperparameters(
        temperature=0.8,
        max_tokens=8192
    )
)
```

### Expected ModelSettings
```python
EXPECTED_MINIMAL = {
    "temperature": 0.7,
    "max_tokens": 8192,
    "top_p": 1.0,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "stop_sequences": []
}

EXPECTED_BASIC = {
    "temperature": 0.8,
    "max_tokens": 4096,
    "top_p": 0.9,
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "stop_sequences": []
}

EXPECTED_GPT5_STRUCTURED = {
    "temperature": 0.8,
    "max_completion_tokens": 8192,  # Note: completion_tokens for GPT-5
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
    "stop_sequences": [],
    "top_p": 1.0
}
```

### Provider Test Matrix
```python
PROVIDER_TEST_CASES = [
    {
        "model": "openai:gpt-4",
        "has_structured_output": False,
        "expected_token_param": "max_tokens"
    },
    {
        "model": "openai:gpt-5",
        "has_structured_output": True,
        "expected_token_param": "max_completion_tokens"
    },
    {
        "model": "openai:gpt-5-mini",
        "has_structured_output": True,
        "expected_token_param": "max_completion_tokens"
    },
    {
        "model": "anthropic:claude-sonnet-4",
        "has_structured_output": True,
        "expected_token_param": "max_tokens"
    },
    {
        "model": "google-gla:gemini-2.5-flash",
        "has_structured_output": True,
        "expected_token_param": "max_tokens"
    }
]
```

### Validation Test Cases
```python
VALIDATION_TEST_CASES = [
    # Temperature validation
    {"field": "temperature", "valid": [0.0, 0.7, 1.0, 2.0], "invalid": [-0.1, 2.1]},
    # Top-p validation
    {"field": "top_p", "valid": [0.0, 0.5, 1.0], "invalid": [-0.1, 1.1]},
    # Max tokens validation
    {"field": "max_tokens", "valid": [1, 4096, 128000], "invalid": [0, -1, 128001]},
    # Penalty validation
    {"field": "frequency_penalty", "valid": [-2.0, 0.0, 1.5, 2.0], "invalid": [-2.1, 2.1]},
    {"field": "presence_penalty", "valid": [-2.0, 0.0, 1.5, 2.0], "invalid": [-2.1, 2.1]}
]
```

## Coverage Requirements
- **Line coverage**: > 95%
- **Branch coverage**: > 90%
- **All parameter mappings tested**
- **All validation rules tested**
- **All provider-specific behavior tested**
- **All error conditions tested**

## Performance Requirements
- **Simple translation**: < 1ms
- **Complex translation**: < 5ms
- **Batch operations**: < 10ms per config
- **Memory usage**: < 1MB for typical configurations

## Integration Requirements
- **Must work with SignatureAdapter.to_agent()**
- **Must work with all supported pydantic-ai providers**
- **Must handle both sync and async contexts**
- **Must maintain thread safety**

## Error Handling Requirements
- **Clear error messages for validation failures**
- **Helpful suggestions for configuration fixes**
- **Graceful handling of unsupported parameters**
- **Type conversion error handling**