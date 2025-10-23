"""
LogiLLM v3 Chat Adapter

Conversational adapter that formats interactions as natural chat exchanges.
Ideal for dialogue systems, conversational AI, and human-like interactions.
Supports both structured and free-form outputs.
"""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any, cast

from pydantic import BaseModel, Field, create_model

from ...exceptions import DataValidationError
from ...logging import get_logger
from ..signatures.base import Signature
from ..types import AdapterFormat, FieldValue, Prediction
from .base import BaseAdapter
from .types.handlers import (
    coerce_typed_output,
    get_field_adapter_type,
    type_instruction_snippets,
)

logger = get_logger(__name__)


class ChatAdapter(BaseAdapter):
    """
    Chat adapter for conversational interactions.

    Formats prompts as natural conversations and can handle both structured
    outputs (using special formatting) and free-form conversational responses.

    Example usage:
        ```python
        class ConversationSignature(Signature):
            user_message: str = Input(description="User's message")
            response: str = Output(description="Assistant's response")
            sentiment: str = Output(description="User sentiment")

        adapter = ChatAdapter(ConversationSignature())
        prediction = adapter.run_with_agent(agent, {"user_message": "Hello!"})
        ```
    """

    def __init__(
        self,
        signature: Signature,
        system_prompt_template: str | None = None,
        include_examples: bool = True,
        should_validate_outputs: bool = False,  # Default to lenient for ease of use
        conversation_style: str = "assistant",
        structured_output: bool | None = None,
        output_delimiter: str = "---",
    ):
        """
        Initialize chat adapter.

        Args:
            signature: LogiLLM signature to adapt
            system_prompt_template: Custom system prompt template
            include_examples: Whether to include examples in prompts
            should_validate_outputs: Whether to validate outputs
            conversation_style: Style of conversation ("assistant", "character", "expert")
            structured_output: If None, prefer delimited structured output when multiple outputs; otherwise explicit boolean.
            output_delimiter: Delimiter for structured output sections
        """
        super().__init__(
            signature=signature,
            adapter_format=AdapterFormat.CHAT,
            system_prompt_template=system_prompt_template,
            include_examples=include_examples,
            should_validate_outputs=should_validate_outputs,
        )
        self.conversation_style = conversation_style
        self._structured_override = structured_output
        self.output_delimiter = output_delimiter

    def _should_use_delimited(self) -> bool:
        """Decide whether to use delimited structured output for this signature."""
        output_fields = self.signature.get_output_fields()
        if self._structured_override is not None:
            return bool(self._structured_override)
        return len(output_fields) > 1

    def format_system_prompt(self, **context: Any) -> str:
        """
        Format the system prompt for conversational interaction.

        Args:
            **context: Additional context variables

        Returns:
            Formatted system prompt for chat interaction
        """
        if self.system_prompt_template:
            return self.system_prompt_template.format(**context)

        parts = []

        # Basic role setup based on conversation style
        if self.conversation_style == "assistant":
            parts.append(
                "You are a helpful AI assistant. Engage in natural conversation while providing accurate and helpful responses."
            )
        elif self.conversation_style == "character":
            parts.append(
                "You are playing a character in a conversation. Stay in character and respond naturally."
            )
        elif self.conversation_style == "expert":
            parts.append(
                "You are an expert in your field. Provide knowledgeable, professional responses while maintaining a conversational tone."
            )
        else:
            parts.append("You are an AI assistant engaging in conversation.")

        # Add specific instructions from signature
        if self.signature.instructions:
            parts.append(f"\n{self.signature.instructions}")

        # Output format instructions
        output_fields = self.signature.get_output_fields()
        use_delimited = self._should_use_delimited()
        if len(output_fields) > 1 or use_delimited:
            parts.append("\nWhen responding, structure your answer as follows:")

            if use_delimited:
                parts.append(f"\n{self.output_delimiter}")
                for field_name, field_info in output_fields.items():
                    desc = field_info.get("description", field_name)
                    parts.append(f"{field_name.upper()}: [Your {desc.lower()}]")
                parts.append(f"{self.output_delimiter}")
            else:
                # Natural language structure
                if len(output_fields) == 2:
                    field_names = list(output_fields.keys())
                    parts.append(
                        f"\nProvide your {field_names[0]} followed by your {field_names[1]}."
                    )
                else:
                    parts.append("\nAddress each of the following in your response:")
                    for field_name, field_info in output_fields.items():
                        desc = field_info.get("description", field_name)
                        parts.append(f"- {desc}")

        # Examples
        if self.include_examples:
            examples_text = self._format_conversation_examples()
            if examples_text:
                parts.append(f"\n{examples_text}")

        # Type-aware guidance per field
        if output_fields:
            for field_name, field_info in output_fields.items():
                atype = get_field_adapter_type(field_info, field_name)
                if atype:
                    parts.append("\n")
                    for snippet in type_instruction_snippets(atype):
                        parts.append(f"- {field_name}: {snippet}")

        # Conversation guidelines
        parts.append("\nConversation guidelines:")
        parts.append("- Be natural and conversational")
        parts.append("- Stay on topic and be helpful")
        parts.append("- Adapt your tone to the conversation context")
        parts.append(
            "- If inputs are empty, still complete the requested task; do not ask for more details"
        )
        if self._should_use_delimited():
            parts.append(f"- Use the {self.output_delimiter} format for structured responses")

        return "".join(parts)

    def format_user_prompt(self, inputs: dict[str, Any], **context: Any) -> str:
        """
        Format the user prompt for conversation.

        Args:
            inputs: Input field values
            **context: Additional context variables

        Returns:
            Formatted conversational prompt
        """
        parts = []
        input_fields = self.signature.get_input_fields()

        # Handle conversation context
        if "conversation_history" in context:
            history = context["conversation_history"]
            if history:
                parts.append("Previous conversation:")
                parts.append(str(history))
                parts.append("\n")

        # Format current input; if empty/missing, restate instructions as the task
        def _is_empty(v: Any) -> bool:
            return v is None or (isinstance(v, str) and not v.strip())

        if not inputs or all(_is_empty(v) for v in inputs.values()):
            instr = getattr(self.signature, "instructions", None)
            if instr and isinstance(instr, str) and instr.strip():
                parts.append(instr.strip())
            else:
                parts.append("Please follow the system instructions and respond accordingly.")
        elif len(input_fields) == 1:
            # Single input - treat as direct user message
            field_name, field_value = next(iter(inputs.items()))
            parts.append(str(field_value))
        else:
            # Multiple inputs - format contextually
            user_message_fields = ["message", "user_message", "query", "question", "text"]
            user_field = None

            # Look for a primary message field
            for field_name in user_message_fields:
                if field_name in inputs:
                    user_field = field_name
                    break

            if user_field:
                # Primary message + context
                parts.append(str(inputs[user_field]))

                # Add other fields as context
                context_items = []
                for field_name, value in inputs.items():
                    if field_name != user_field:
                        field_info = input_fields[field_name]
                        desc = field_info.get("description", field_name)
                        context_items.append(f"{desc}: {value}")

                if context_items:
                    parts.append(f"\nContext: {'; '.join(context_items)}")
            else:
                # All fields are context - format as structured input
                parts.append("Based on the following information:")
                for field_name, value in inputs.items():
                    field_info = input_fields[field_name]
                    desc = field_info.get("description", field_name)
                    parts.append(f"- {desc}: {value}")

        # Add additional context
        for key, value in context.items():
            if key not in inputs and key != "conversation_history":
                parts.append(f"\nAdditional context - {key}: {value}")

        return "\n".join(parts) if parts else "Let's continue our conversation."

    def create_result_model(self) -> type[BaseModel]:
        """
        Create a result model for chat responses.

        Returns:
            Pydantic model for structured chat output
        """
        output_fields = self.signature.get_output_fields()

        if not output_fields:
            # Simple response model
            return create_model(
                f"{self.signature.__class__.__name__}ChatResult",
                response=(str, Field(description="Conversational response")),
            )

        # Build fields for structured output
        model_fields: dict[str, tuple[Any, Any]] = {}

        for field_name, field_info in output_fields.items():
            field_type = field_info["type"]
            description = field_info.get("description", f"Response field: {field_name}")
            required = field_info.get("required", True)
            default = field_info.get("default")

            if required:
                model_fields[field_name] = (field_type, Field(description=description))
            else:
                model_fields[field_name] = (
                    field_type,
                    Field(default=default, description=description),
                )

        # Create the model
        model_name = f"{self.signature.__class__.__name__}ChatResult"
        # mypy struggles with dynamic **field_definitions for create_model
        return create_model(model_name, **model_fields)  # type: ignore[call-overload]

    def parse_result(self, result: Any, agent_result: Any) -> Prediction:
        """
        Parse the conversational result into a LogiLLM Prediction.

        Args:
            result: Result from pydantic-ai (could be structured or text)
            agent_result: Raw agent result object

        Returns:
            LogiLLM Prediction object
        """
        t0 = perf_counter()
        try:
            outputs = {}

            logger.debug(
                "Parsing chat result",
                result_type=type(result).__name__,
                result_str=str(result)[:100],
                is_basemodel=isinstance(result, BaseModel),
                is_str=isinstance(result, str),
                is_dict=isinstance(result, dict),
            )

            used_delimited = False  # Default value

            if isinstance(result, BaseModel):
                # Structured result from pydantic-ai
                outputs = result.model_dump()
                logger.debug("Parsed BaseModel result", outputs=outputs)
            elif isinstance(result, str):
                # Parse conversational text
                outputs, used_delimited = self._parse_conversational_text(result)
            elif isinstance(result, dict):
                outputs = result
            else:
                # Fallback - treat as single response
                outputs = {"response": str(result)}
                logger.debug("Fallback parsing", outputs=outputs)

            # Always apply type-aware coercion for special adapter types
            try:
                output_specs = self.signature.get_output_fields()
                for fname, spec in output_specs.items():
                    atype = get_field_adapter_type(spec, fname)
                    if atype is not None and fname in outputs:
                        outputs[fname] = coerce_typed_output(atype, outputs[fname])
            except Exception:
                pass

            # Validate outputs if required
            if self.should_validate_outputs:
                # If we used delimited parsing, enforce unknown key rejection
                expected_keys = set(self.signature.get_output_fields().keys())
                received_keys = set(outputs.keys())
                unknown_keys = list(received_keys - expected_keys)
                if used_delimited and unknown_keys:
                    raise DataValidationError(
                        f"Unexpected keys in delimited output: {unknown_keys}"
                    )

                outputs = self.signature.validate_outputs(
                    coerce=True, **cast(dict[str, Any], outputs)
                )

                # Coerce nested Pydantic models if declared
                try:
                    output_specs = self.signature.get_output_fields()
                    for fname, spec in output_specs.items():
                        expected_type = spec.get("type")
                        if expected_type and isinstance(outputs.get(fname), dict):
                            from pydantic import BaseModel as _BM

                            if isinstance(expected_type, type) and issubclass(expected_type, _BM):
                                outputs[fname] = expected_type(**outputs[fname])
                except Exception:
                    pass

            t1 = perf_counter()
            return Prediction(
                outputs=cast(dict[str, FieldValue], outputs),
                success=True,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "chat",
                    "adapter_name": self.__class__.__name__,
                    "adapter_format": self.adapter_format.value,
                    "conversation_style": self.conversation_style,
                    "structured_output": self._should_use_delimited(),
                    "validated": self.should_validate_outputs,
                    "parse_time_ms": int((t1 - t0) * 1000),
                },
            )

        except Exception as e:
            error_msg = f"Failed to parse chat result: {e}"
            return Prediction(
                success=False,
                error=error_msg,
                agent_result=agent_result,
                metadata={
                    "adapter_type": "chat",
                    "adapter_name": self.__class__.__name__,
                    "adapter_format": self.adapter_format.value,
                    "parse_error": str(e),
                    "raw_result": (str(result)[:500] + "…") if result is not None else None,
                },
            )

    def _parse_conversational_text(self, text: str) -> tuple[dict[str, Any], bool]:
        """
        Parse conversational text to extract structured outputs.

        Args:
            text: Conversational response text

        Returns:
            Dictionary of extracted outputs
        """
        outputs: dict[str, Any] = {}
        output_fields = self.signature.get_output_fields()

        if not output_fields:
            return {"response": text}, False

        # Check for structured format with delimiters
        use_delimited = self._should_use_delimited()
        used_delimited = False
        if use_delimited and self.output_delimiter in text:
            outputs.update(self._parse_delimited_output(text))
            used_delimited = True
        else:
            # Natural language parsing for common patterns
            outputs.update(self._parse_natural_output(text, output_fields))

        # If we only have one output field and no structured parsing worked
        if len(output_fields) == 1 and not outputs:
            field_name = next(iter(output_fields.keys()))
            outputs[field_name] = text.strip()

        # Ensure we have at least the full text as "response" if available
        if "response" in output_fields and "response" not in outputs:
            outputs["response"] = text.strip()

        return outputs, used_delimited

    def _parse_delimited_output(self, text: str) -> dict[str, Any]:
        """Parse structured output using delimiters."""
        outputs: dict[str, Any] = {}

        # Find content between delimiters
        pattern = rf"{re.escape(self.output_delimiter)}(.*?){re.escape(self.output_delimiter)}"
        matches = re.findall(pattern, text, re.DOTALL)

        for match in matches:
            # Parse field: value patterns
            lines = match.strip().split("\n")
            for line in lines:
                if ":" in line:
                    key, value = line.split(":", 1)
                    key = key.strip().lower()
                    value = value.strip()
                    if key and value:
                        outputs[key] = value

        return outputs

    def _parse_natural_output(self, text: str, output_fields: dict[str, Any]) -> dict[str, Any]:
        """Parse outputs from natural language text."""
        outputs = {}

        # Common patterns for different field types
        for field_name, field_info in output_fields.items():
            field_type = field_info["type"]
            description = field_info.get("description", "")

            # Look for explicit mentions of field names or descriptions
            escaped_name = re.escape(field_name)
            escaped_name_sp = re.escape(field_name.replace("_", " "))
            patterns = [
                rf"{escaped_name}:\s*(.+?)(?:\n|$)",
                rf"{escaped_name_sp}:\s*(.+?)(?:\n|$)",
            ]

            # Add description-based patterns
            if description:
                escaped_desc = re.escape(description)
                patterns.extend(
                    [
                        rf"{escaped_desc}:\s*(.+?)(?:\n|$)",
                        rf"my {escaped_desc} is:\s*(.+?)(?:\n|$)",
                        rf"the {escaped_desc} is:\s*(.+?)(?:\n|$)",
                    ]
                )

            # Try each pattern
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
                if match:
                    value = match.group(1).strip()

                    # Type conversion
                    try:
                        if field_type is int:
                            outputs[field_name] = cast(Any, int(value))
                        elif field_type is float:
                            outputs[field_name] = cast(Any, float(value))
                        elif field_type is bool:
                            outputs[field_name] = cast(
                                Any, value.lower() in ("true", "yes", "1", "positive")
                            )
                        else:
                            outputs[field_name] = cast(Any, value)
                        break
                    except (ValueError, TypeError):
                        outputs[field_name] = cast(Any, value)
                        break

        return outputs

    def _format_conversation_examples(self) -> str:
        """Format examples as conversation snippets."""
        if not hasattr(self.signature, "_examples") or not self.signature._examples:
            return ""

        parts = ["\nExample conversations:"]

        for i, example in enumerate(self.signature._examples[:2], 1):  # Limit to 2 examples
            input_data = example.get("input", {})
            output_data = example.get("output", {})

            parts.append(f"\nExample {i}:")

            # Format as conversation
            if input_data:
                # Find the main user message
                user_msg = None
                for field_name, value in input_data.items():
                    if any(
                        key in field_name.lower()
                        for key in ["message", "query", "question", "text"]
                    ):
                        user_msg = value
                        break

                if not user_msg:
                    user_msg = str(next(iter(input_data.values())))

                parts.append(f"User: {user_msg}")

            if output_data:
                if self._should_use_delimited():
                    parts.append("Assistant:")
                    parts.append(f"{self.output_delimiter}")
                    for field_name, value in output_data.items():
                        parts.append(f"{field_name.upper()}: {value}")
                    parts.append(f"{self.output_delimiter}")
                else:
                    # Format as natural response
                    if len(output_data) == 1:
                        response = str(next(iter(output_data.values())))
                        parts.append(f"Assistant: {response}")
                    else:
                        parts.append("Assistant: " + " ".join(str(v) for v in output_data.values()))

        return "".join(parts)

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------
    def supports_streaming(self) -> bool:
        return True

    def parse_streaming_result(
        self, partial_content: str, is_complete: bool = False
    ) -> Prediction | None:
        if not partial_content.strip():
            return None
        try:
            outputs, used_delimited = self._parse_conversational_text(partial_content)
            if is_complete and self.should_validate_outputs and outputs:
                # On completion, enforce validation
                outputs = self.signature.validate_outputs(coerce=True, **outputs)
            return Prediction(
                outputs=outputs,
                success=True,
                metadata={
                    "adapter_type": "chat",
                    "adapter_format": self.adapter_format.value,
                    "is_streaming": True,
                    "is_partial": not is_complete,
                    "is_complete": is_complete,
                    "used_delimited": used_delimited,
                },
            )
        except Exception:
            return None


__all__ = ["ChatAdapter"]
