"""Adapter base and exceptions (zero-dependency).

Adapters convert between signature-aware inputs/outputs and provider-specific
message formats. They also optionally provide provider kwargs (e.g. structured
output hints) without hard-coding provider logic in modules.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, Union


class AdapterError(Exception):
    """Base exception for adapter errors."""

    pass


class ParseError(AdapterError):
    """Raised when parsing fails."""

    def __init__(self, adapter_name: str, text: str, reason: str):
        self.adapter_name = adapter_name
        self.text = text
        self.reason = reason
        super().__init__(f"{adapter_name} parse failed: {reason}")


class BaseAdapter(ABC):
    """Abstract adapter for prompt formatting and response parsing.

    Each adapter handles a specific format (chat, JSON, XML, Markdown, etc.)
    and is responsible for:
    - Formatting messages/prompts from a signature + inputs (+ demos)
    - Parsing model text into structured outputs matching the signature
    - Optionally providing provider kwargs to improve generation
    """

    format_type = None  # Will be set in subclasses

    @abstractmethod
    def format_prompt(
        self, signature, inputs: dict[str, Any], demos: Optional[list[dict[str, Any]]] = None
    ) -> Union[str, list[dict[str, Any]]]:
        """
        Format the prompt/messages for the LLM.

        Args:
            signature: The signature defining input/output fields
            inputs: Input values to include in the prompt
            demos: Optional demonstrations to include

        Returns:
            Either a string prompt or a list of message dicts (for multimodal).
        """
        pass

    @abstractmethod
    def parse_response(self, signature, response: str) -> dict[str, Any]:
        """
        Parse LLM response text into structured outputs.

        Args:
            signature: The signature defining expected output fields
            response: Raw LLM response text

        Returns:
            A dict of output field values (best-effort). Missing fields may be
            filled later by signature validation in Module.__call__.

        Raises:
            ParseError: If response cannot be parsed
        """
        pass

    def validate_output(self, signature, parsed: dict[str, Any]) -> tuple[bool, Optional[str]]:
        """
        Validate parsed output against signature.

        Args:
            signature: The signature defining expected fields
            parsed: Parsed output dictionary

        Returns:
            Tuple of (is_valid, error_message)
        """
        expected_fields = set(signature.output_fields.keys())
        parsed_fields = set(parsed.keys())

        missing = expected_fields - parsed_fields
        if missing:
            return False, f"Missing required fields: {missing}"

        return True, None

    # Backward compatibility methods
    def format(
        self, signature, inputs: dict[str, Any], demos: Optional[list[dict[str, Any]]] = None
    ) -> list[dict[str, Any]]:
        """
        Format and return provider message list.
        Handles both string and multimodal returns from ``format_prompt``.
        """
        prompt_or_messages = self.format_prompt(signature, inputs, demos)

        # If format_prompt already returned messages (multimodal case), use them directly
        if isinstance(prompt_or_messages, list):
            # Add system message if not already present and signature has instructions
            if hasattr(signature, "instructions") and signature.instructions:
                # Check if first message is system
                if not prompt_or_messages or prompt_or_messages[0].get("role") != "system":
                    prompt_or_messages.insert(
                        0, {"role": "system", "content": signature.instructions}
                    )
            return prompt_or_messages

        # Otherwise convert string prompt to message format
        messages = []

        # Add system message if signature has instructions
        if hasattr(signature, "instructions") and signature.instructions:
            messages.append({"role": "system", "content": signature.instructions})

        # Add the formatted prompt as user message
        messages.append({"role": "user", "content": prompt_or_messages})

        return messages

    def parse(
        self, signature, completion: str, inputs: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        """Parse wrapper that ensures robust defaults and consistency.

        Behavior:
        - Calls subclass `parse_response` to extract structured outputs.
        - Ensures all declared output fields exist by filling sensible defaults
          via `ensure_all_output_fields` (best-effort). The final enforcement
          still occurs in `Module.__call__` according to the configured
          `ValidationLevel`.

        Args:
            signature: Signature defining expected outputs
            completion: Raw model text
            inputs: Optional inputs for context

        Returns:
            Parsed outputs dictionary with all declared fields present.
        """
        parsed = self.parse_response(signature, completion)
        # Best-effort fill for any missing outputs to produce stable shapes
        try:
            from .utils import ensure_all_output_fields

            if isinstance(parsed, dict):
                return ensure_all_output_fields(signature, parsed)
        except Exception:
            pass
        return parsed if isinstance(parsed, dict) else {"output": str(parsed)}

    # Optional progressive parsing for streaming
    def parse_stream(self, signature, chunks: Any, inputs: Optional[dict[str, Any]] = None):
        """Optionally parse a stream of text chunks progressively.

        Args:
            signature: Signature for outputs
            chunks: An async or sync iterator of text chunks
            inputs: Optional inputs

        Yields:
            Partial structured outputs as they become available.

        Default implementation yields nothing (feature not implemented).
        Adapters can override to support progressive parsing (e.g., JSON/XML).
        """
        if False:
            yield  # pragma: no cover

    # Provider handoff for structured/advanced features
    def provider_kwargs(
        self,
        signature,
        inputs: dict[str, Any],
        demos: Optional[list[dict[str, Any]]] = None,
        provider: Any | None = None,
    ) -> dict[str, Any]:
        """Return provider-specific kwargs to enhance generation.

        Examples:
            - Structured JSON response_format for providers that support it
            - Tool/function specifications

        Default:
            Returns an empty dict. Subclasses may override.
        Note:
            This method must never override explicit call-time values; callers
            should treat these as defaults (e.g., via `dict.setdefault`).
        """
        return {}
