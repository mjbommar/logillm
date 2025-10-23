"""
LogiLLM v3 Adapter System - Base Classes

Base adapter classes that bridge LogiLLM signatures with pydantic-ai tools.
Provides the core infrastructure for converting signatures into structured prompts
and parsing results back into Prediction objects.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, cast

from pydantic import BaseModel, Field, create_model
from pydantic_ai import Agent
from pydantic_ai.tools import Tool

from ...exceptions import AdapterError
from ...logging import get_logger
from ..signatures.base import Signature
from ..types import AdapterFormat, ExecutionTrace, ModuleState, Prediction, Usage

logger = get_logger(__name__)


class BaseAdapter(ABC):
    """
    Base class for all LogiLLM adapters.

    Adapters convert LogiLLM signatures into pydantic-ai compatible tools
    and handle the conversion of responses back to LogiLLM Prediction objects.
    """

    def __init__(
        self,
        signature: Signature,
        adapter_format: AdapterFormat,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = True,
    ):
        """
        Initialize the adapter.

        Args:
            signature: The LogiLLM signature to adapt
            adapter_format: The adapter format type
            system_prompt_template: Optional custom system prompt template
            include_examples: Whether to include examples in prompts
            should_validate_outputs: Whether to validate outputs against signature
        """
        self.signature = signature
        self.adapter_format = adapter_format
        self.system_prompt_template = system_prompt_template
        self.include_examples = include_examples
        # Config flag (renamed to avoid method shadowing)
        self.should_validate_outputs = should_validate_outputs

        # Cache for generated tools and models
        self._cached_tool: Tool | None = None
        self._cached_result_model: type[BaseModel] | None = None
        # Cache system prompts keyed by current instructions hash for safety
        self._cached_system_prompts: dict[int, str] | None = {}

    @abstractmethod
    def format_system_prompt(self, **context: Any) -> str:
        """
        Format the system prompt for this adapter.

        Args:
            **context: Additional context variables

        Returns:
            Formatted system prompt string
        """
        pass

    @abstractmethod
    def create_result_model(self) -> type[BaseModel]:
        """
        Create a pydantic model for the expected result structure.

        Returns:
            Pydantic model class for structured output
        """
        pass

    @abstractmethod
    def format_user_prompt(self, inputs: dict[str, Any], **context: Any) -> str:
        """
        Format the user prompt with input values.

        Args:
            inputs: Input field values
            **context: Additional context variables

        Returns:
            Formatted user prompt string
        """
        pass

    @abstractmethod
    def parse_result(self, result: Any, agent_result: Any) -> Prediction:
        """
        Parse the agent result into a LogiLLM Prediction.

        Args:
            result: Structured result from pydantic-ai
            agent_result: Raw agent result object

        Returns:
            LogiLLM Prediction object
        """
        pass

    def get_pydantic_tool(self) -> Tool:
        """
        Get or create a pydantic-ai Tool for this signature.

        Returns:
            Configured pydantic-ai Tool
        """
        if self._cached_tool is None:
            self._cached_tool = self._create_pydantic_tool()
        return self._cached_tool

    def create_tools(self) -> list[Tool]:
        """Return the list of tools exposed by this adapter.

        Aligns with adapter protocol that expects a list; by default,
        we expose a single validation tool used in TOOL mode for
        structured output integrity.
        """
        try:
            return [self.get_pydantic_tool()]
        except Exception:
            return []

    def _create_pydantic_tool(self) -> Tool:
        """Create the pydantic-ai Tool used for output argument validation.

        This Tool performs NO model calls. It only validates/coerces arguments
        provided by the LLM (via tool-calling) into the result model type and
        returns that typed object. Any invalid arguments raise AdapterError.
        """
        result_model = self.get_result_model()

        def tool_function(**outputs: Any) -> BaseModel:
            try:
                # Validate against signature first if enabled
                validated = self.signature.validate_outputs(**outputs)
                # Construct the typed result model for downstream consumers
                return result_model(**validated)
            except Exception as e:  # noqa: BLE001 - surface as AdapterError
                raise AdapterError(f"Tool argument validation failed: {e}") from e

        tool_function.__name__ = f"{self.signature.__class__.__name__}_tool"
        tool_function.__doc__ = self._generate_tool_docstring()

        return Tool(tool_function)

    def get_result_model(self) -> type[BaseModel]:
        """
        Get or create the result model for structured output.

        Returns:
            Pydantic model class
        """
        if self._cached_result_model is None:
            self._cached_result_model = self.create_result_model()
        return self._cached_result_model

    def get_system_prompt(self, **context: Any) -> str:
        """
        Get or create the system prompt.

        Args:
            **context: Additional context variables

        Returns:
            System prompt string
        """
        # Cache only the base (no-context) prompt keyed by current instructions
        if not context:
            try:
                instr = getattr(self.signature, "instructions", None)
                key = hash(instr) if instr is not None else 0
            except Exception:
                key = 0
            if self._cached_system_prompts is None:
                self._cached_system_prompts = {}
            if key not in self._cached_system_prompts:
                self._cached_system_prompts[key] = self.format_system_prompt(**context)
            return self._cached_system_prompts[key]
        # For context-aware prompts, bypass cache (could be upgraded to LRU)
        return self.format_system_prompt(**context)

    def validate_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """
        Validate input values against the signature.

        Args:
            inputs: Input values to validate

        Returns:
            Validated input values

        Raises:
            DataValidationError: If validation fails
        """
        return self.signature.validate_inputs(**inputs)

    def validate_outputs(self, outputs: dict[str, Any]) -> dict[str, Any]:
        """
        Validate output values against the signature.

        Args:
            outputs: Output values to validate

        Returns:
            Validated output values

        Raises:
            DataValidationError: If validation fails
        """
        if not self.should_validate_outputs:
            return outputs
        return self.signature.validate_outputs(**outputs)

    def create_agent(self, model: Any, **agent_kwargs: Any) -> Agent:
        """
        Create a pydantic-ai Agent configured for this signature.

        Args:
            model_name: Model name for the agent
            **agent_kwargs: Additional agent configuration

        Returns:
            Configured Agent instance
        """
        result_model = self.get_result_model()
        system_prompt = self.get_system_prompt()

        # Align with pydantic-ai Agent signature (model, result_type/system_prompt)
        return Agent(
            model=model,
            output_type=result_model,
            system_prompt=system_prompt,
            **agent_kwargs,
        )

    def run_with_agent(self, agent: Agent, inputs: dict[str, Any], **run_kwargs: Any) -> Prediction:
        """
        Run the signature with a pydantic-ai Agent.

        Args:
            agent: Configured Agent instance
            inputs: Input values
            **run_kwargs: Additional run arguments

        Returns:
            LogiLLM Prediction object
        """
        start_time = datetime.now(timezone.utc)

        try:
            # Validate inputs
            validated_inputs = self.validate_inputs(inputs)

            # Format user prompt
            user_prompt = self.format_user_prompt(validated_inputs)

            # Run agent
            agent_result = agent.run_sync(user_prompt, **run_kwargs)

            # Parse result (support both raw return and wrapped result with .data or .output)
            # Try multiple attributes for compatibility with different pydantic-ai versions
            result_data = (
                getattr(agent_result, "data", None)
                or getattr(agent_result, "output", None)
                or agent_result
            )
            if result_data is None:
                raise AdapterError("Unable to extract result data from agent_result")
            logger.debug(
                "Extracted result_data",
                result_type=type(result_data).__name__,
                has_data=hasattr(agent_result, "data"),
                has_output=hasattr(agent_result, "output"),
            )
            prediction = self.parse_result(result_data, agent_result)

            # Add execution metadata
            end_time = datetime.now(timezone.utc)
            trace = ExecutionTrace(
                module_name=self.__class__.__name__,
                signature_name=self.signature.__class__.__name__,
                start_time=start_time,
                end_time=end_time,
                state=ModuleState.COMPLETED,
                success=True,
                inputs=validated_inputs,
                outputs=prediction.outputs,
            )

            prediction.trace = trace

            # Extract usage information from agent result if available
            if getattr(agent_result, "usage", None) is not None:
                usage = Usage(
                    prompt_tokens=getattr(agent_result.usage, "prompt_tokens", 0),
                    completion_tokens=getattr(agent_result.usage, "completion_tokens", 0),
                    total_tokens=getattr(agent_result.usage, "total_tokens", 0),
                    model=getattr(agent_result, "model", None),
                )
                prediction.usage = usage
                trace.usage = usage

            return prediction

        except Exception as e:
            # Create error prediction
            end_time = datetime.now(timezone.utc)
            trace = ExecutionTrace(
                module_name=self.__class__.__name__,
                signature_name=self.signature.__class__.__name__,
                start_time=start_time,
                end_time=end_time,
                state=ModuleState.FAILED,
                success=False,
                error=str(e),
                inputs=inputs,
            )

            return Prediction(success=False, error=str(e), trace=trace)

    def _generate_tool_docstring(self) -> str:
        """Generate docstring for the tool function."""
        input_fields = self.signature.get_input_fields()
        output_fields = self.signature.get_output_fields()

        parts = [f"LogiLLM tool for {self.signature.__class__.__name__}"]

        if self.signature.instructions:
            parts.append(f"\n{self.signature.instructions}")

        if input_fields:
            parts.append("\nInputs:")
            for name, info in input_fields.items():
                type_name = getattr(info["type"], "__name__", str(info["type"]))
                desc = info.get("description", "No description")
                parts.append(f"  {name} ({type_name}): {desc}")

        if output_fields:
            parts.append("\nOutputs:")
            for name, info in output_fields.items():
                type_name = getattr(info["type"], "__name__", str(info["type"]))
                desc = info.get("description", "No description")
                parts.append(f"  {name} ({type_name}): {desc}")

        return "".join(parts)

    def _get_field_examples(self, field_name: str) -> list[str]:
        """Get examples for a specific field."""
        all_fields = self.signature.get_all_fields()
        field_info = all_fields.get(field_name)

        if not field_info:
            return []

        # Get examples from LogiLLM field info
        logillm_info = field_info.get("logillm_info")
        if logillm_info and logillm_info.examples:
            return [str(ex) for ex in logillm_info.examples]

        # Get examples from signature's stored examples
        if hasattr(self.signature, "_examples"):
            examples = []
            for example in self.signature._examples:
                if field_name in example.get("input", {}):
                    examples.append(str(example["input"][field_name]))
                elif field_name in example.get("output", {}):
                    examples.append(str(example["output"][field_name]))
            return examples

        return []

    def parse_streaming_result(
        self, partial_content: str, is_complete: bool = False
    ) -> Prediction | None:
        """
        Parse partial streaming content into a prediction.

        Base implementation that should be overridden by specific adapters.

        Args:
            partial_content: Partial content from streaming
            is_complete: Whether this is the final chunk

        Returns:
            Prediction object if parseable, None otherwise
        """
        # Base implementation - try to parse as final result
        if is_complete and partial_content.strip():
            try:
                return self.parse_result(partial_content, None)
            except Exception:
                return None
        return None

    def supports_streaming(self) -> bool:
        """
        Check if this adapter supports streaming responses.

        Returns:
            True if streaming is supported, False otherwise
        """
        return False

    def get_streaming_instructions(self) -> str:
        """
        Get additional instructions for streaming output.

        Returns:
            Streaming-specific instructions (empty by default)
        """
        return ""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.signature.__class__.__name__}, {self.adapter_format.value})"


class StructuredAdapter(BaseAdapter):
    """
    Base class for adapters that produce structured output.

    Provides common functionality for JSON, XML, and other structured formats.
    """

    def create_result_model(self) -> type[BaseModel]:
        """
        Create a Pydantic model based on output fields.

        Returns:
            Dynamically created Pydantic model
        """
        output_fields = self.signature.get_output_fields()

        if not output_fields:
            # Create a simple result model with a generic output field
            return create_model(
                f"{self.signature.__class__.__name__}Result",
                result=(str, Field(description="Generated result")),
            )

        # Build fields for the model
        model_fields: dict[str, tuple[Any, Any]] = {}

        for field_name, field_info in output_fields.items():
            field_type = field_info["type"]
            description = field_info.get("description", f"Output field: {field_name}")
            required = field_info.get("required", True)
            default = field_info.get("default")

            if required:
                # Required field: no default provided
                model_fields[field_name] = (field_type, Field(description=description))
            else:
                # Optional field: use provided default (may be None)
                model_fields[field_name] = (
                    field_type,
                    Field(default=default, description=description),
                )

        # Create the model dynamically
        model_name = f"{self.signature.__class__.__name__}Result"
        # mypy struggles with dynamic **field_definitions for create_model
        return cast(type[BaseModel], create_model(model_name, __base__=BaseModel, **model_fields))  # type: ignore[call-overload]


__all__ = ["BaseAdapter", "StructuredAdapter"]
