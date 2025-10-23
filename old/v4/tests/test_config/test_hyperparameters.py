"""
Unit tests for hyperparameter configuration classes.

This module tests hyperparameter definitions, validation, constraints,
and change tracking for optimization workflows.
"""

from datetime import datetime

import pytest
from pydantic import ValidationError as PydanticValidationError

from logillm.config.hyperparameters import (
    HyperparameterConfig,
    HyperparameterConstraint,
    HyperparameterType,
    ModelHyperparameters,
    OptimizationHyperparameters,
    OptimizationStrategy,
    PerformanceHyperparameters,
)


class TestHyperparameterEnums:
    """Test hyperparameter-related enums."""

    @pytest.mark.unit
    def test_hyperparameter_type_enum(self):
        """Test HyperparameterType enum values."""
        types = [
            HyperparameterType.INTEGER,
            HyperparameterType.FLOAT,
            HyperparameterType.BOOLEAN,
            HyperparameterType.STRING,
            HyperparameterType.CATEGORICAL,
            HyperparameterType.LIST,
        ]

        # All types should be unique
        assert len(types) == len(set(types))

        # Test specific values
        assert HyperparameterType.INTEGER == "integer"
        assert HyperparameterType.FLOAT == "float"

    @pytest.mark.unit
    def test_optimization_strategy_enum(self):
        """Test OptimizationStrategy enum values."""
        strategies = [
            OptimizationStrategy.RANDOM,
            OptimizationStrategy.GRID,
            OptimizationStrategy.BAYESIAN,
            OptimizationStrategy.EVOLUTIONARY,
            OptimizationStrategy.GRADIENT_BASED,
            OptimizationStrategy.HYBRID,
        ]

        assert len(strategies) == len(set(strategies))
        assert OptimizationStrategy.BAYESIAN == "bayesian"


class TestModelHyperparameters:
    """Test ModelHyperparameters class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default model hyperparameters."""
        params = ModelHyperparameters()

        assert params.temperature == 0.7
        assert params.top_p == 0.9
        assert params.top_k is None
        assert params.max_tokens == 2048
        assert params.frequency_penalty == 0.0
        assert params.presence_penalty == 0.0
        assert params.reasoning_depth == 3
        assert params.confidence_threshold == 0.7

    @pytest.mark.unit
    def test_custom_initialization(self):
        """Test custom model hyperparameters."""
        params = ModelHyperparameters(
            temperature=0.8,
            top_p=0.95,
            top_k=50,
            max_tokens=1024,
            frequency_penalty=0.1,
            presence_penalty=0.2,
            reasoning_depth=5,
            confidence_threshold=0.8,
        )

        assert params.temperature == 0.8
        assert params.top_p == 0.95
        assert params.top_k == 50
        assert params.max_tokens == 1024
        assert params.frequency_penalty == 0.1
        assert params.presence_penalty == 0.2
        assert params.reasoning_depth == 5
        assert params.confidence_threshold == 0.8

    @pytest.mark.unit
    def test_temperature_validation(self):
        """Test temperature validation bounds."""
        # Valid values
        params = ModelHyperparameters(temperature=0.0)
        assert params.temperature == 0.0

        params = ModelHyperparameters(temperature=2.0)
        assert params.temperature == 2.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(temperature=-0.1)

        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(temperature=2.1)

    @pytest.mark.unit
    def test_top_p_validation(self):
        """Test top_p validation bounds."""
        # Valid boundary values
        params = ModelHyperparameters(top_p=0.0)
        assert params.top_p == 0.0

        params = ModelHyperparameters(top_p=1.0)
        assert params.top_p == 1.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(top_p=-0.1)

        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(top_p=1.1)

    @pytest.mark.unit
    def test_max_tokens_validation(self):
        """Test max_tokens validation bounds."""
        # Valid values
        params = ModelHyperparameters(max_tokens=1)
        assert params.max_tokens == 1

        params = ModelHyperparameters(max_tokens=128000)
        assert params.max_tokens == 128000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(max_tokens=0)

        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(max_tokens=128001)

    @pytest.mark.unit
    def test_penalty_validation(self):
        """Test frequency and presence penalty validation."""
        # Valid boundary values
        params = ModelHyperparameters(frequency_penalty=-2.0, presence_penalty=-2.0)
        assert params.frequency_penalty == -2.0
        assert params.presence_penalty == -2.0

        params = ModelHyperparameters(frequency_penalty=2.0, presence_penalty=2.0)
        assert params.frequency_penalty == 2.0
        assert params.presence_penalty == 2.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(frequency_penalty=-2.1)

        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(presence_penalty=2.1)

    @pytest.mark.unit
    def test_reasoning_depth_validation(self):
        """Test reasoning depth validation."""
        # Valid values
        params = ModelHyperparameters(reasoning_depth=1)
        assert params.reasoning_depth == 1

        params = ModelHyperparameters(reasoning_depth=10)
        assert params.reasoning_depth == 10

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(reasoning_depth=0)

        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(reasoning_depth=11)

    @pytest.mark.unit
    def test_top_k_optional_validation(self):
        """Test top_k optional validation."""
        # None should be valid
        params = ModelHyperparameters(top_k=None)
        assert params.top_k is None

        # Valid positive values
        params = ModelHyperparameters(top_k=1)
        assert params.top_k == 1

        params = ModelHyperparameters(top_k=100)
        assert params.top_k == 100

        # Invalid values
        with pytest.raises(PydanticValidationError):
            ModelHyperparameters(top_k=0)

    @pytest.mark.unit
    def test_probability_validator(self):
        """Test probability validation for temperature, top_p, confidence_threshold."""
        # Test that the validator properly validates probability fields
        # Valid probabilities
        params = ModelHyperparameters(temperature=0.5, top_p=0.8, confidence_threshold=0.9)
        assert params.temperature == 0.5
        assert params.top_p == 0.8
        assert params.confidence_threshold == 0.9


class TestOptimizationHyperparameters:
    """Test OptimizationHyperparameters class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default optimization hyperparameters."""
        params = OptimizationHyperparameters()

        assert params.max_iterations == 100
        assert params.convergence_threshold == 0.001
        assert params.early_stopping_patience == 10
        assert params.search_strategy == OptimizationStrategy.BAYESIAN
        assert params.population_size == 20
        assert params.mutation_rate == 0.1
        assert params.crossover_rate == 0.8
        assert params.learning_rate == 0.01
        assert params.learning_rate_decay == 0.9

    @pytest.mark.unit
    def test_max_iterations_validation(self):
        """Test max_iterations validation."""
        # Valid values
        params = OptimizationHyperparameters(max_iterations=1)
        assert params.max_iterations == 1

        params = OptimizationHyperparameters(max_iterations=10000)
        assert params.max_iterations == 10000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(max_iterations=0)

        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(max_iterations=10001)

    @pytest.mark.unit
    def test_convergence_threshold_validation(self):
        """Test convergence threshold validation."""
        # Valid values
        params = OptimizationHyperparameters(convergence_threshold=1e-10)
        assert params.convergence_threshold == 1e-10

        params = OptimizationHyperparameters(convergence_threshold=1.0)
        assert params.convergence_threshold == 1.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(convergence_threshold=1e-11)

        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(convergence_threshold=1.1)

    @pytest.mark.unit
    def test_population_size_validation(self):
        """Test population size validation."""
        # Valid values
        params = OptimizationHyperparameters(population_size=2)
        assert params.population_size == 2

        params = OptimizationHyperparameters(population_size=1000)
        assert params.population_size == 1000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(population_size=1)

        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(population_size=1001)

    @pytest.mark.unit
    def test_rate_validation(self):
        """Test mutation and crossover rate validation."""
        # Valid values
        params = OptimizationHyperparameters(mutation_rate=0.0, crossover_rate=0.0)
        assert params.mutation_rate == 0.0
        assert params.crossover_rate == 0.0

        params = OptimizationHyperparameters(mutation_rate=1.0, crossover_rate=1.0)
        assert params.mutation_rate == 1.0
        assert params.crossover_rate == 1.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(mutation_rate=-0.1)

        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(crossover_rate=1.1)

    @pytest.mark.unit
    def test_learning_rate_validation(self):
        """Test learning rate validation."""
        # Valid values
        params = OptimizationHyperparameters(learning_rate=1e-6)
        assert params.learning_rate == 1e-6

        params = OptimizationHyperparameters(learning_rate=1.0)
        assert params.learning_rate == 1.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(learning_rate=1e-7)

        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(learning_rate=1.1)

    @pytest.mark.unit
    def test_learning_rate_decay_validation(self):
        """Test learning rate decay validation."""
        # Valid values
        params = OptimizationHyperparameters(learning_rate_decay=0.1)
        assert params.learning_rate_decay == 0.1

        params = OptimizationHyperparameters(learning_rate_decay=1.0)
        assert params.learning_rate_decay == 1.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(learning_rate_decay=0.09)

        with pytest.raises(PydanticValidationError):
            OptimizationHyperparameters(learning_rate_decay=1.1)


class TestPerformanceHyperparameters:
    """Test PerformanceHyperparameters class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default performance hyperparameters."""
        params = PerformanceHyperparameters()

        assert params.batch_size == 32
        assert params.max_concurrent_requests == 10
        assert params.request_timeout == 30.0
        assert params.max_retries == 3
        assert params.retry_delay == 1.0
        assert params.exponential_backoff is True
        assert params.cache_enabled is True
        assert params.cache_ttl == 3600

    @pytest.mark.unit
    def test_batch_size_validation(self):
        """Test batch size validation."""
        # Valid values
        params = PerformanceHyperparameters(batch_size=1)
        assert params.batch_size == 1

        params = PerformanceHyperparameters(batch_size=1000)
        assert params.batch_size == 1000

        # Invalid values
        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(batch_size=0)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(batch_size=1001)

    @pytest.mark.unit
    def test_concurrent_requests_validation(self):
        """Test max concurrent requests validation."""
        # Valid values
        params = PerformanceHyperparameters(max_concurrent_requests=1)
        assert params.max_concurrent_requests == 1

        params = PerformanceHyperparameters(max_concurrent_requests=100)
        assert params.max_concurrent_requests == 100

        # Invalid values
        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(max_concurrent_requests=0)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(max_concurrent_requests=101)

    @pytest.mark.unit
    def test_timeout_validation(self):
        """Test request timeout validation."""
        # Valid values
        params = PerformanceHyperparameters(request_timeout=1.0)
        assert params.request_timeout == 1.0

        params = PerformanceHyperparameters(request_timeout=300.0)
        assert params.request_timeout == 300.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(request_timeout=0.9)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(request_timeout=300.1)

    @pytest.mark.unit
    def test_retry_validation(self):
        """Test retry configuration validation."""
        # Valid values
        params = PerformanceHyperparameters(max_retries=0, retry_delay=0.1)
        assert params.max_retries == 0
        assert params.retry_delay == 0.1

        params = PerformanceHyperparameters(max_retries=10, retry_delay=60.0)
        assert params.max_retries == 10
        assert params.retry_delay == 60.0

        # Invalid values
        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(max_retries=-1)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(max_retries=11)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(retry_delay=0.09)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(retry_delay=60.1)

    @pytest.mark.unit
    def test_cache_ttl_validation(self):
        """Test cache TTL validation."""
        # Valid values
        params = PerformanceHyperparameters(cache_ttl=60)
        assert params.cache_ttl == 60

        params = PerformanceHyperparameters(cache_ttl=86400)
        assert params.cache_ttl == 86400

        # Invalid values
        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(cache_ttl=59)

        with pytest.raises(PydanticValidationError):
            PerformanceHyperparameters(cache_ttl=86401)


class TestHyperparameterConstraint:
    """Test HyperparameterConstraint class."""

    @pytest.mark.unit
    def test_basic_constraint(self):
        """Test basic constraint creation."""
        constraint = HyperparameterConstraint(
            parameter_name="temperature",
            parameter_type=HyperparameterType.FLOAT,
            min_value=0.0,
            max_value=2.0,
        )

        assert constraint.parameter_name == "temperature"
        assert constraint.parameter_type == HyperparameterType.FLOAT
        assert constraint.min_value == 0.0
        assert constraint.max_value == 2.0
        assert constraint.allowed_values is None
        assert constraint.step_size is None
        assert constraint.dependencies is None

    @pytest.mark.unit
    def test_categorical_constraint(self):
        """Test categorical constraint."""
        constraint = HyperparameterConstraint(
            parameter_name="strategy",
            parameter_type=HyperparameterType.CATEGORICAL,
            allowed_values=["random", "grid", "bayesian"],
        )

        assert constraint.parameter_name == "strategy"
        assert constraint.parameter_type == HyperparameterType.CATEGORICAL
        assert constraint.allowed_values == ["random", "grid", "bayesian"]

    @pytest.mark.unit
    def test_integer_constraint_with_step(self):
        """Test integer constraint with step size."""
        constraint = HyperparameterConstraint(
            parameter_name="batch_size",
            parameter_type=HyperparameterType.INTEGER,
            min_value=1,
            max_value=1000,
            step_size=1,
        )

        assert constraint.parameter_name == "batch_size"
        assert constraint.parameter_type == HyperparameterType.INTEGER
        assert constraint.min_value == 1
        assert constraint.max_value == 1000
        assert constraint.step_size == 1

    @pytest.mark.unit
    def test_constraint_with_dependencies(self):
        """Test constraint with dependencies."""
        constraint = HyperparameterConstraint(
            parameter_name="population_size",
            parameter_type=HyperparameterType.INTEGER,
            min_value=2,
            max_value=1000,
            dependencies=["search_strategy"],
        )

        assert constraint.dependencies == ["search_strategy"]


class TestHyperparameterConfig:
    """Test HyperparameterConfig class."""

    @pytest.mark.unit
    def test_default_initialization(self):
        """Test default hyperparameter configuration."""
        config = HyperparameterConfig()

        assert isinstance(config.model, ModelHyperparameters)
        assert isinstance(config.optimization, OptimizationHyperparameters)
        assert isinstance(config.performance, PerformanceHyperparameters)
        assert config.change_history == []
        assert config.change_tracking_enabled is True
        assert config.max_history_length == 1000
        assert isinstance(config.constraints, dict)

    @pytest.mark.unit
    def test_custom_initialization(
        self, model_hyperparameters, optimization_hyperparameters, performance_hyperparameters
    ):
        """Test custom hyperparameter configuration."""
        config = HyperparameterConfig(
            model=model_hyperparameters,
            optimization=optimization_hyperparameters,
            performance=performance_hyperparameters,
            change_tracking_enabled=False,
            max_history_length=500,
        )

        assert config.model == model_hyperparameters
        assert config.optimization == optimization_hyperparameters
        assert config.performance == performance_hyperparameters
        assert config.change_tracking_enabled is False
        assert config.max_history_length == 500

    @pytest.mark.unit
    def test_record_change_enabled(self):
        """Test recording changes when enabled."""
        config = HyperparameterConfig(change_tracking_enabled=True)
        initial_count = len(config.change_history)

        config.record_change(
            field_path="model.temperature", old_value=0.7, new_value=0.8, source="test"
        )

        assert len(config.change_history) == initial_count + 1
        change = config.change_history[-1]
        assert change.field_path == "model.temperature"
        assert change.old_value == 0.7
        assert change.new_value == 0.8
        assert change.source == "test"
        assert isinstance(change.timestamp, datetime)

    @pytest.mark.unit
    def test_record_change_disabled(self):
        """Test recording changes when disabled."""
        config = HyperparameterConfig(change_tracking_enabled=False)
        initial_count = len(config.change_history)

        config.record_change(field_path="model.temperature", old_value=0.7, new_value=0.8)

        # Should not add any changes
        assert len(config.change_history) == initial_count

    @pytest.mark.unit
    def test_change_history_trimming(self):
        """Test change history trimming."""
        config = HyperparameterConfig(change_tracking_enabled=True, max_history_length=3)

        # Add more changes than the limit
        for i in range(5):
            config.record_change(
                field_path=f"test.field{i}", old_value=i, new_value=i + 1, source="test"
            )

        # Should only keep the last 3 changes
        assert len(config.change_history) == 3
        assert config.change_history[0].field_path == "test.field2"
        assert config.change_history[-1].field_path == "test.field4"

    @pytest.mark.unit
    def test_get_parameter_value_simple(self):
        """Test getting simple parameter values."""
        config = HyperparameterConfig()

        # Test getting nested values
        temperature = config.get_parameter_value("model.temperature")
        assert temperature == 0.7

        max_iterations = config.get_parameter_value("optimization.max_iterations")
        assert max_iterations == 100

        batch_size = config.get_parameter_value("performance.batch_size")
        assert batch_size == 32

    @pytest.mark.unit
    def test_get_parameter_value_invalid_path(self):
        """Test getting parameter value with invalid path."""
        config = HyperparameterConfig()

        with pytest.raises(KeyError, match="Parameter path 'invalid.path' not found"):
            config.get_parameter_value("invalid.path")

        with pytest.raises(KeyError, match="Parameter path 'model.invalid' not found"):
            config.get_parameter_value("model.invalid")

    @pytest.mark.unit
    def test_set_parameter_value_simple(self):
        """Test setting simple parameter values."""
        config = HyperparameterConfig(change_tracking_enabled=True)
        initial_changes = len(config.change_history)

        # Set a valid parameter
        config.set_parameter_value("model.temperature", 0.8)

        # Verify the value was set
        assert config.model.temperature == 0.8

        # Verify change was recorded
        assert len(config.change_history) == initial_changes + 1
        change = config.change_history[-1]
        assert change.field_path == "model.temperature"
        assert change.old_value == 0.7
        assert change.new_value == 0.8

    @pytest.mark.unit
    def test_set_parameter_value_invalid_path(self):
        """Test setting parameter value with invalid path."""
        config = HyperparameterConfig()

        with pytest.raises(KeyError, match="Parameter path 'invalid.path' not found"):
            config.set_parameter_value("invalid.path", 123)

        with pytest.raises(KeyError, match="Parameter 'invalid' not found"):
            config.set_parameter_value("model.invalid", 123)

    @pytest.mark.unit
    def test_set_parameter_value_validation_error(self):
        """Test setting parameter value that fails validation."""
        config = HyperparameterConfig()

        # This should fail due to validation
        with pytest.raises(PydanticValidationError):
            config.set_parameter_value("model.temperature", 5.0)  # Too high

    @pytest.mark.unit
    def test_to_optimization_dict(self):
        """Test converting to optimization dictionary."""
        config = HyperparameterConfig()
        opt_dict = config.to_optimization_dict()

        # Should contain flattened parameters
        assert "model.temperature" in opt_dict
        assert "model.max_tokens" in opt_dict
        assert "optimization.max_iterations" in opt_dict
        assert "performance.batch_size" in opt_dict

        # Should not contain excluded fields
        assert "change_history" not in opt_dict
        assert "constraints" not in opt_dict

        # Values should be correct
        assert opt_dict["model.temperature"] == 0.7
        assert opt_dict["optimization.max_iterations"] == 100
        assert opt_dict["performance.batch_size"] == 32

    @pytest.mark.unit
    def test_constraints_management(self, hyperparameter_constraint):
        """Test managing hyperparameter constraints."""
        config = HyperparameterConfig()

        # Add a constraint
        config.constraints["temperature"] = hyperparameter_constraint

        # Verify constraint was added
        assert "temperature" in config.constraints
        assert config.constraints["temperature"] == hyperparameter_constraint

        # Remove constraint
        del config.constraints["temperature"]
        assert "temperature" not in config.constraints


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    @pytest.mark.unit
    def test_extreme_parameter_values(self):
        """Test extreme but valid parameter values."""
        # Minimum valid values
        params = ModelHyperparameters(
            temperature=0.0,
            top_p=0.0,
            max_tokens=1,
            frequency_penalty=-2.0,
            presence_penalty=-2.0,
            reasoning_depth=1,
            confidence_threshold=0.0,
        )
        assert params.temperature == 0.0
        assert params.max_tokens == 1

        # Maximum valid values
        params = ModelHyperparameters(
            temperature=2.0,
            top_p=1.0,
            max_tokens=128000,
            frequency_penalty=2.0,
            presence_penalty=2.0,
            reasoning_depth=10,
            confidence_threshold=1.0,
        )
        assert params.temperature == 2.0
        assert params.max_tokens == 128000

    @pytest.mark.unit
    def test_change_tracking_with_complex_values(self):
        """Test change tracking with complex data structures."""
        config = HyperparameterConfig(change_tracking_enabled=True)

        old_params = config.model.model_copy()
        new_params = ModelHyperparameters(temperature=0.9, max_tokens=2000)

        # Record change with complex objects
        config.record_change(
            field_path="model", old_value=old_params, new_value=new_params, source="complex_test"
        )

        change = config.change_history[-1]
        assert change.field_path == "model"
        assert isinstance(change.old_value, ModelHyperparameters)
        assert isinstance(change.new_value, ModelHyperparameters)

    @pytest.mark.unit
    def test_deep_parameter_paths(self):
        """Test handling of deep parameter paths."""
        config = HyperparameterConfig()

        # These should work even though they're nested
        value = config.get_parameter_value("model.temperature")
        assert value == 0.7

        # Test setting through deep paths
        config.set_parameter_value("optimization.search_strategy", OptimizationStrategy.GRID)
        assert config.optimization.search_strategy == OptimizationStrategy.GRID

    @pytest.mark.unit
    def test_constraint_edge_cases(self):
        """Test edge cases in constraint definitions."""
        # Constraint with no limits
        constraint = HyperparameterConstraint(
            parameter_name="unlimited", parameter_type=HyperparameterType.FLOAT
        )
        assert constraint.min_value is None
        assert constraint.max_value is None

        # Constraint with empty allowed values
        constraint = HyperparameterConstraint(
            parameter_name="empty_cat",
            parameter_type=HyperparameterType.CATEGORICAL,
            allowed_values=[],
        )
        assert constraint.allowed_values == []

    @pytest.mark.unit
    def test_optimization_dict_with_custom_values(self):
        """Test optimization dict with custom parameter values."""
        model_params = ModelHyperparameters(temperature=0.5, max_tokens=1024, top_k=10)

        config = HyperparameterConfig(model=model_params)
        opt_dict = config.to_optimization_dict()

        assert opt_dict["model.temperature"] == 0.5
        assert opt_dict["model.max_tokens"] == 1024
        assert opt_dict["model.top_k"] == 10


@pytest.mark.unit
class TestIntegrationScenarios:
    """Test integration scenarios within hyperparameters module."""

    def test_full_hyperparameter_lifecycle(self):
        """Test complete hyperparameter configuration lifecycle."""
        # Create configuration with change tracking
        config = HyperparameterConfig(change_tracking_enabled=True)

        # Modify parameters and track changes
        config.set_parameter_value("model.temperature", 0.8)
        config.set_parameter_value("optimization.max_iterations", 200)
        config.set_parameter_value("performance.batch_size", 64)

        # Verify all changes were tracked
        assert len(config.change_history) == 3

        # Verify final values
        assert config.model.temperature == 0.8
        assert config.optimization.max_iterations == 200
        assert config.performance.batch_size == 64

        # Test optimization dict export
        opt_dict = config.to_optimization_dict()
        assert opt_dict["model.temperature"] == 0.8
        assert opt_dict["optimization.max_iterations"] == 200
        assert opt_dict["performance.batch_size"] == 64

    def test_constraint_validation_workflow(self, hyperparameter_constraint):
        """Test workflow with constraints."""
        config = HyperparameterConfig()

        # Add constraint
        config.constraints["temperature"] = hyperparameter_constraint

        # Verify constraint exists
        assert "temperature" in config.constraints
        constraint = config.constraints["temperature"]
        assert constraint.min_value == 0.0
        assert constraint.max_value == 2.0

        # Test parameter modification within constraints
        config.set_parameter_value("model.temperature", 1.5)  # Should work
        assert config.model.temperature == 1.5

        # Test parameter modification outside constraints (validation happens at pydantic level)
        with pytest.raises(PydanticValidationError):
            config.set_parameter_value("model.temperature", 3.0)  # Should fail

    def test_change_history_analysis(self):
        """Test analyzing change history."""
        config = HyperparameterConfig(change_tracking_enabled=True)

        # Make several changes
        changes = [
            ("model.temperature", 0.7, 0.8),
            ("model.temperature", 0.8, 0.9),
            ("optimization.max_iterations", 100, 150),
            ("model.temperature", 0.9, 0.75),
        ]

        for field_path, old_val, new_val in changes:
            config.set_parameter_value(field_path, new_val)

        history = config.change_history
        assert len(history) == len(changes)

        # Check temperature changes
        temp_changes = [c for c in history if c.field_path == "model.temperature"]
        assert len(temp_changes) == 3

        # Check final temperature value
        assert config.model.temperature == 0.75
