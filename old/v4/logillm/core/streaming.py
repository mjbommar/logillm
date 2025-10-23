"""
LogiLLM v3 Enhanced Streaming Support

Advanced streaming handler for real-time response processing with validation,
buffering, and error recovery capabilities.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.result import StreamedRunResult

from ..exceptions import StreamingError
from ..logging import get_logger
from .adapters.base import BaseAdapter
from .signatures.base import Signature
from .types import ExecutionTrace, FieldValue, ModuleState, Prediction, Usage

logger = get_logger(__name__)


@dataclass
class StreamingBuffer:
    """Buffer for accumulating streaming data with partial validation."""

    # Raw streaming data
    raw_content: str = ""
    messages: list[ModelMessage] = field(default_factory=list)

    # Parsed structured data
    partial_json: dict[str, Any] | None = None
    partial_xml: str | None = None

    # Validation state
    is_valid_json: bool = False
    is_valid_xml: bool = False
    validation_errors: list[str] = field(default_factory=list)

    # Processing state
    last_successful_parse: dict[str, Any] | None = None
    incomplete_fields: list[str] = field(default_factory=list)

    def add_content(self, content: str) -> None:
        """Add new content to the buffer."""
        self.raw_content += content
        self._attempt_parsing()

    def add_message(self, message: ModelMessage) -> None:
        """Add a new message to the buffer."""
        self.messages.append(message)
        if hasattr(message, "content") and message.content:
            self.add_content(str(message.content))

    def _attempt_parsing(self) -> None:
        """Attempt to parse the current content into structured data."""
        self._try_parse_json()
        self._try_parse_xml()

    def _try_parse_json(self) -> None:
        """Attempt to parse content as JSON."""
        if not self.raw_content.strip():
            return

        # Try to extract JSON from the content
        json_pattern = r"```json\s*(.*?)\s*```|```\s*(.*?)\s*```|\{.*\}"
        match = re.search(json_pattern, self.raw_content, re.DOTALL)

        if match:
            json_content = match.group(1) or match.group(2) or match.group(0)
            try:
                self.partial_json = json.loads(json_content)
                self.is_valid_json = True
                self.last_successful_parse = self.partial_json
                self.validation_errors.clear()
            except json.JSONDecodeError as e:
                self.is_valid_json = False
                if "partial" not in str(e).lower():
                    self.validation_errors.append(f"JSON parsing error: {e}")

                # Try partial JSON parsing for streaming content
                self._try_partial_json_recovery(json_content)

    def _try_partial_json_recovery(self, content: str) -> None:
        """Attempt to recover partial JSON content."""
        # Try to parse truncated JSON by adding closing braces
        content = content.strip()

        # Count unclosed braces and try to complete the structure
        open_braces = content.count("{") - content.count("}")
        open_brackets = content.count("[") - content.count("]")

        if open_braces > 0 or open_brackets > 0:
            # Attempt completion
            completed = content
            if (
                not completed.endswith(",")
                and not completed.endswith("{")
                and not completed.endswith("[")
            ):
                # Add comma if we're in the middle of a field
                if re.search(r'"[^"]*":\s*"[^"]*$', completed):
                    completed += '"'

            # Add closing characters
            completed += "]" * open_brackets + "}" * open_braces

            try:
                self.partial_json = json.loads(completed)
                self.last_successful_parse = self.partial_json
            except json.JSONDecodeError:
                # Final fallback - try to extract any valid fields
                self._extract_partial_fields(content)

    def _extract_partial_fields(self, content: str) -> None:
        """Extract individual fields from incomplete JSON."""
        field_pattern = r'"([^"]+)":\s*("(?:[^"\\]|\\.)*"|[^,}\]]+)'
        matches = re.findall(field_pattern, content)

        if matches:
            partial_data = {}
            for field_name, field_value in matches:
                try:
                    # Try to parse the value
                    if field_value.startswith('"') and field_value.endswith('"'):
                        partial_data[field_name] = field_value[1:-1]  # Remove quotes
                    else:
                        # Try to parse as number/boolean/null
                        partial_data[field_name] = json.loads(field_value)
                except Exception:
                    partial_data[field_name] = field_value

            if partial_data:
                self.partial_json = partial_data
                self.last_successful_parse = partial_data

    def _try_parse_xml(self) -> None:
        """Attempt to parse content as XML."""
        if not self.raw_content.strip():
            return

        # Simple XML extraction - can be enhanced
        xml_pattern = r"<(\w+)>(.*?)</\1>|<(\w+)[^>]*>(.*?)$"
        matches = re.findall(xml_pattern, self.raw_content, re.DOTALL)

        if matches:
            self.partial_xml = self.raw_content
            self.is_valid_xml = True

    def get_best_parsed_data(self) -> dict[str, Any] | None:
        """Get the best available parsed data."""
        if self.is_valid_json and self.partial_json:
            return self.partial_json
        elif self.last_successful_parse:
            return self.last_successful_parse
        elif self.raw_content.strip():
            # Fallback to raw content
            return {"content": self.raw_content}
        else:
            return None


@dataclass
class StreamingState:
    """Track the state of a streaming operation."""

    # Basic state
    signature: type[Signature]
    adapter: BaseAdapter
    start_time: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    # Streaming data
    buffer: StreamingBuffer = field(default_factory=StreamingBuffer)
    accumulated_usage: Usage = field(default_factory=Usage)

    # Validation state
    last_valid_prediction: Prediction | None = None
    validation_failures: int = 0
    max_validation_failures: int = 5

    # Error recovery
    retry_count: int = 0
    max_retries: int = 3
    last_error: str | None = None

    # Performance tracking
    chunks_processed: int = 0
    bytes_processed: int = 0
    last_chunk_time: datetime | None = None

    def record_chunk(self, chunk_size: int) -> None:
        """Record processing of a chunk."""
        self.chunks_processed += 1
        self.bytes_processed += chunk_size
        self.last_chunk_time = datetime.now(timezone.utc)

    def should_continue_streaming(self) -> bool:
        """Determine if streaming should continue based on error state."""
        return (
            self.validation_failures < self.max_validation_failures
            and self.retry_count < self.max_retries
        )

    def get_streaming_stats(self) -> dict[str, Any]:
        """Get streaming performance statistics."""
        now = datetime.now(timezone.utc)
        duration = (now - self.start_time).total_seconds()

        return {
            "duration_seconds": duration,
            "chunks_processed": self.chunks_processed,
            "bytes_processed": self.bytes_processed,
            "chunks_per_second": self.chunks_processed / duration if duration > 0 else 0,
            "bytes_per_second": self.bytes_processed / duration if duration > 0 else 0,
            "validation_failures": self.validation_failures,
            "retry_count": self.retry_count,
        }


class StreamingHandler:
    """
    Advanced streaming handler for LogiLLM predictions.

    Provides incremental validation, buffering, error recovery,
    and adaptive streaming strategies.
    """

    def __init__(
        self,
        enable_progressive_validation: bool = True,
        enable_error_recovery: bool = True,
        buffer_size_limit: int = 10_000,
        validation_interval_chunks: int = 5,
        adaptive_buffering: bool = True,
    ):
        """
        Initialize the streaming handler.

        Args:
            enable_progressive_validation: Enable real-time validation
            enable_error_recovery: Enable error recovery mechanisms
            buffer_size_limit: Maximum buffer size in characters
            validation_interval_chunks: Validate every N chunks
            adaptive_buffering: Adapt buffering based on stream characteristics
        """
        self.enable_progressive_validation = enable_progressive_validation
        self.enable_error_recovery = enable_error_recovery
        self.buffer_size_limit = buffer_size_limit
        self.validation_interval_chunks = validation_interval_chunks
        self.adaptive_buffering = adaptive_buffering

        # Performance tracking
        self._active_streams: dict[str, StreamingState] = {}

        logger.debug(
            "StreamingHandler initialized",
            progressive_validation=enable_progressive_validation,
            error_recovery=enable_error_recovery,
            buffer_limit=buffer_size_limit,
        )

    async def stream_prediction(
        self,
        streamed_result: StreamedRunResult,
        signature: type[Signature],
        adapter: BaseAdapter,
        inputs: dict[str, FieldValue],
        stream_id: str | None = None,
    ) -> AsyncIterator[Prediction]:
        """
        Process a pydantic-ai StreamedRunResult into LogiLLM predictions.

        Args:
            streamed_result: pydantic-ai streaming result
            signature: LogiLLM signature
            adapter: Adapter for parsing
            inputs: Original inputs
            stream_id: Optional stream identifier

        Yields:
            Progressive Prediction objects
        """
        stream_id = stream_id or f"stream_{id(streamed_result)}"

        # Initialize streaming state
        state = StreamingState(signature=signature, adapter=adapter)
        self._active_streams[stream_id] = state

        logger.info(
            "Starting streaming prediction",
            stream_id=stream_id,
            signature=signature.__name__,
            adapter=adapter.__class__.__name__,
        )

        try:
            # Process the streaming result
            async for prediction in self._process_stream_chunks(
                streamed_result, state, inputs, stream_id
            ):
                yield prediction

            # Final prediction with complete trace
            if state.buffer.get_best_parsed_data():
                final_prediction = await self._create_final_prediction(state, inputs)
                yield final_prediction

        except Exception as e:
            logger.error(
                "Streaming prediction failed",
                stream_id=stream_id,
                error=str(e),
                stats=state.get_streaming_stats(),
            )

            # Yield error prediction
            error_prediction = self._create_error_prediction(e, state, inputs)
            yield error_prediction

        finally:
            # Cleanup
            self._active_streams.pop(stream_id, None)
            logger.debug(
                "Streaming prediction completed",
                stream_id=stream_id,
                stats=state.get_streaming_stats(),
            )

    async def _process_stream_chunks(
        self,
        streamed_result: StreamedRunResult,
        state: StreamingState,
        inputs: dict[str, FieldValue],
        stream_id: str,
    ) -> AsyncIterator[Prediction]:
        """Process individual chunks from the stream."""

        chunk_count = 0

        try:
            # Use stream_responses for raw model responses
            async for response in streamed_result.stream_responses():
                chunk_count += 1

                # Extract content from response
                chunk_content = ""
                tool_call_data = None

                # Check if response has parts (tool calls, text, etc.)
                parts = getattr(response, "parts", None)
                if isinstance(parts, (list, tuple)) and parts:
                    for part in parts:
                        if hasattr(part, "tool_name") and part.tool_name == "final_result":
                            # This is a tool call with structured output
                            if hasattr(part, "args"):
                                # Parse the args as the structured output
                                import json

                                try:
                                    if isinstance(part.args, str):
                                        tool_call_data = json.loads(part.args)
                                        if "result" in tool_call_data:
                                            # Extract the actual result
                                            result_str = tool_call_data["result"]
                                            if isinstance(result_str, str):
                                                tool_call_data = json.loads(result_str)
                                    else:
                                        tool_call_data = part.args
                                except Exception:
                                    tool_call_data = part.args
                        elif hasattr(part, "content"):
                            chunk_content += str(part.content)
                        elif hasattr(part, "text"):
                            chunk_content += str(part.text)
                        else:
                            chunk_content += str(part)
                elif hasattr(response, "content"):
                    chunk_content = str(response.content)
                elif hasattr(response, "text"):
                    chunk_content = str(response.text)
                else:
                    chunk_content = str(response)

                # If we got structured data from a tool call, handle it specially
                if tool_call_data:
                    # This is the final structured output
                    prediction = state.adapter.parse_result(tool_call_data, None)
                    # Mark completion in metadata
                    prediction.metadata.update(
                        {
                            "stream_id": stream_id,
                            "chunk_count": chunk_count,
                            "structured_output": True,
                            "is_complete": True,
                        }
                    )

                    # Set the structured output fields as attributes
                    for field_name, field_value in tool_call_data.items():
                        setattr(prediction, field_name, field_value)

                    yield prediction
                    continue  # Move to next chunk

                # Record chunk processing
                state.record_chunk(len(chunk_content))

                # Add to buffer only if we have content
                if chunk_content:
                    state.buffer.add_content(chunk_content)

                # Note: Usage info not available on individual text chunks
                # Will get usage from final result

                # Progressive validation and yielding
                if (
                    self.enable_progressive_validation
                    and chunk_count % self.validation_interval_chunks == 0
                ):
                    try:
                        # Use adapter's streaming capabilities if supported
                        if (
                            hasattr(state.adapter, "supports_streaming")
                            and state.adapter.supports_streaming()
                        ):
                            partial_prediction = state.adapter.parse_streaming_result(
                                state.buffer.raw_content, is_complete=False
                            )
                        else:
                            # Fallback to general parsing
                            partial_prediction = await self._create_partial_prediction(
                                state, inputs, state.buffer.raw_content
                            )

                        if partial_prediction:
                            yield partial_prediction
                    except Exception as e:
                        state.validation_failures += 1
                        logger.warning(
                            "Progressive validation failed",
                            stream_id=stream_id,
                            chunk_count=chunk_count,
                            error=str(e),
                        )

                        if not state.should_continue_streaming():
                            raise StreamingError(f"Too many validation failures: {e}") from e

                # Buffer size management
                if len(state.buffer.raw_content) > self.buffer_size_limit:
                    if self.adaptive_buffering:
                        await self._manage_buffer_overflow(state)
                    else:
                        raise StreamingError(
                            f"Buffer size limit exceeded: {len(state.buffer.raw_content)}"
                        )

                # Basic prediction for each chunk (only if we have content)
                if chunk_content:
                    # Map to the first output field if available; otherwise use 'response'
                    try:
                        output_fields = state.signature().get_output_fields()  # type: ignore[misc]
                    except Exception:
                        output_fields = {}
                    field_name = next(iter(output_fields.keys()), "response")

                    prediction = Prediction(
                        success=True,
                        outputs={
                            field_name: chunk_content,
                            "content": chunk_content,
                            "is_complete": False,
                        },
                        usage=state.accumulated_usage,
                        metadata={
                            "stream_id": stream_id,
                            "chunk_count": chunk_count,
                            "buffer_size": len(state.buffer.raw_content),
                            "is_partial": True,
                        },
                    )
                    # Mark partial flags in metadata
                    prediction.metadata.update(
                        {
                            "is_complete": False,
                            "content_preview": chunk_content[:200] if chunk_content else None,
                        }
                    )
                    yield prediction

        except Exception as e:
            if self.enable_error_recovery and state.retry_count < state.max_retries:
                logger.warning(
                    "Stream processing error, attempting recovery",
                    stream_id=stream_id,
                    error=str(e),
                    retry_count=state.retry_count,
                )

                state.retry_count += 1
                state.last_error = str(e)

                # Attempt to create prediction from current buffer state
                try:
                    recovery_prediction = await self._create_recovery_prediction(state, inputs)
                    if recovery_prediction:
                        yield recovery_prediction
                except Exception:
                    pass  # Recovery failed, will be handled by caller

            # Do not propagate further; end stream gracefully after yielding recovery
            return

    async def _create_partial_prediction(
        self, state: StreamingState, inputs: dict[str, FieldValue], content: str
    ) -> Prediction | None:
        """Create a partial prediction from current buffer state."""

        # For streaming, we'll create a simple prediction with the content
        try:
            # Create a partial result object using the first output field
            try:
                output_fields = state.signature().get_output_fields()  # type: ignore[misc]
            except Exception:
                output_fields = {}
            field_name = next(iter(output_fields.keys()), "response")
            partial_result = {field_name: content}

            # Use adapter to parse the partial result
            partial_prediction = state.adapter.parse_result(partial_result, None)
            partial_prediction.usage = state.accumulated_usage

            # Mark partial in metadata for streaming compatibility
            partial_prediction.metadata.update(
                {
                    "is_complete": False,
                    "content_preview": content[:200] if content else None,
                }
            )

            partial_prediction.metadata.update(
                {
                    "is_partial": True,
                    "validation_status": "progressive",
                    "buffer_stats": {
                        "size": len(state.buffer.raw_content),
                        "is_valid_json": state.buffer.is_valid_json,
                        "is_valid_xml": state.buffer.is_valid_xml,
                        "validation_errors": len(state.buffer.validation_errors),
                    },
                }
            )

            # Cache successful prediction
            state.last_valid_prediction = partial_prediction

            return partial_prediction

        except Exception as e:
            logger.debug(
                "Partial prediction parsing failed",
                error=str(e),
                parsed_preview=content[:200] if content else None,
            )
            return None

    async def _create_final_prediction(
        self, state: StreamingState, inputs: dict[str, FieldValue]
    ) -> Prediction:
        """Create the final prediction from complete buffer state."""

        parsed_data = state.buffer.get_best_parsed_data()

        try:
            # Use adapter's streaming capabilities for final result if supported
            if hasattr(state.adapter, "supports_streaming") and state.adapter.supports_streaming():
                final_prediction = state.adapter.parse_streaming_result(
                    state.buffer.raw_content, is_complete=True
                )
                if final_prediction is None:
                    # Fallback to regular parsing
                    if isinstance(parsed_data, dict) and set(parsed_data.keys()) == {"content"}:
                        try:
                            output_fields = state.signature().get_output_fields()  # type: ignore[misc]
                        except Exception:
                            output_fields = {}
                        field_name = next(iter(output_fields.keys()), "response")
                        final_prediction = state.adapter.parse_result(
                            {field_name: parsed_data["content"]}, None
                        )
                    else:
                        final_prediction = state.adapter.parse_result(parsed_data, None)
            else:
                # Use regular adapter parsing
                if isinstance(parsed_data, dict) and set(parsed_data.keys()) == {"content"}:
                    try:
                        output_fields = state.signature().get_output_fields()  # type: ignore[misc]
                    except Exception:
                        output_fields = {}
                    field_name = next(iter(output_fields.keys()), "response")
                    final_prediction = state.adapter.parse_result(
                        {field_name: parsed_data["content"]}, None
                    )
                else:
                    final_prediction = state.adapter.parse_result(parsed_data, None)

            final_prediction.usage = state.accumulated_usage

            # Add streaming flags into metadata
            final_prediction.metadata.update(
                {
                    "is_complete": True,
                    "content_preview": state.buffer.raw_content[:200]
                    if state.buffer.raw_content
                    else None,
                }
            )
            # Also expose completion as an output attribute for compatibility checks
            if final_prediction.outputs is None:
                final_prediction.outputs = {}
            final_prediction.outputs["is_complete"] = True

            # Add comprehensive trace
            end_time = datetime.now(timezone.utc)
            trace = ExecutionTrace(
                module_name=self.__class__.__name__,
                signature_name=state.signature.__name__,
                start_time=state.start_time,
                end_time=end_time,
                state=ModuleState.COMPLETED,
                success=True,
                inputs=inputs,
                outputs=final_prediction.outputs,
                usage=state.accumulated_usage,
                metadata={
                    **state.get_streaming_stats(),
                    "buffer_final_state": {
                        "size": len(state.buffer.raw_content),
                        "is_valid_json": state.buffer.is_valid_json,
                        "is_valid_xml": state.buffer.is_valid_xml,
                        "validation_errors": state.buffer.validation_errors,
                    },
                },
            )

            final_prediction.trace = trace
            final_prediction.metadata.update(
                {"is_final": True, "streaming_stats": state.get_streaming_stats()}
            )

            return final_prediction

        except Exception as e:
            logger.error("Final prediction creation failed", error=str(e), parsed_data=parsed_data)
            # Return error prediction
            return self._create_error_prediction(e, state, inputs)

    async def _create_recovery_prediction(
        self, state: StreamingState, inputs: dict[str, FieldValue]
    ) -> Prediction | None:
        """Attempt to create a prediction during error recovery."""

        # Try to use the last valid prediction if available
        if state.last_valid_prediction:
            recovery = state.last_valid_prediction
            recovery.metadata.update(
                {
                    "is_recovery": True,
                    "original_error": state.last_error,
                    "retry_count": state.retry_count,
                }
            )
            return recovery

        # Try to parse whatever is in the buffer
        parsed_data = state.buffer.get_best_parsed_data()
        if parsed_data:
            try:
                if isinstance(parsed_data, dict) and set(parsed_data.keys()) == {"content"}:
                    try:
                        output_fields = state.signature().get_output_fields()  # type: ignore[misc]
                    except Exception:
                        output_fields = {}
                    field_name = next(iter(output_fields.keys()), "response")
                    mapped = {field_name: parsed_data["content"]}
                    recovery_prediction = state.adapter.parse_result(mapped, None)
                else:
                    recovery_prediction = state.adapter.parse_result(parsed_data, None)
                recovery_prediction.metadata.update(
                    {"is_recovery": True, "partial_data": True, "original_error": state.last_error}
                )
                return recovery_prediction
            except Exception:
                pass

        return None

    def _create_error_prediction(
        self, error: Exception, state: StreamingState, inputs: dict[str, FieldValue]
    ) -> Prediction:
        """Create an error prediction."""

        end_time = datetime.now(timezone.utc)
        trace = ExecutionTrace(
            module_name=self.__class__.__name__,
            signature_name=state.signature.__name__,
            start_time=state.start_time,
            end_time=end_time,
            state=ModuleState.FAILED,
            success=False,
            error=str(error),
            inputs=inputs,
            usage=state.accumulated_usage,
            metadata=state.get_streaming_stats(),
        )

        return Prediction(
            success=False,
            error=str(error),
            usage=state.accumulated_usage,
            trace=trace,
            metadata={
                "streaming_error": True,
                "error_type": type(error).__name__,
                "stats": state.get_streaming_stats(),
            },
        )

    async def _manage_buffer_overflow(self, state: StreamingState) -> None:
        """Handle buffer overflow by compacting or truncating."""

        # Try to keep the most recent and most valuable content
        buffer_content = state.buffer.raw_content

        # Keep the last successful parse if we have one
        if state.buffer.last_successful_parse:
            # Truncate to last N characters but preserve structured data
            target_size = self.buffer_size_limit // 2
            state.buffer.raw_content = buffer_content[-target_size:]

            # Re-attempt parsing with the truncated content
            state.buffer._attempt_parsing()
        else:
            # Simple truncation to last half
            target_size = self.buffer_size_limit // 2
            state.buffer.raw_content = buffer_content[-target_size:]

        logger.warning(
            "Buffer overflow managed",
            original_size=len(buffer_content),
            new_size=len(state.buffer.raw_content),
            preserved_parse=state.buffer.last_successful_parse is not None,
        )

    def _extract_usage(self, usage_obj: Any) -> Usage:
        """Extract Usage information from pydantic-ai usage object."""

        return Usage(
            prompt_tokens=getattr(usage_obj, "prompt_tokens", 0),
            completion_tokens=getattr(usage_obj, "completion_tokens", 0),
            total_tokens=getattr(usage_obj, "total_tokens", 0),
            prompt_cost=getattr(usage_obj, "prompt_cost", 0.0),
            completion_cost=getattr(usage_obj, "completion_cost", 0.0),
            total_cost=getattr(usage_obj, "total_cost", 0.0),
            model=getattr(usage_obj, "model", None),
            provider=getattr(usage_obj, "provider", None),
        )

    def get_active_streams(self) -> dict[str, dict[str, Any]]:
        """Get information about currently active streams."""
        return {
            stream_id: state.get_streaming_stats()
            for stream_id, state in self._active_streams.items()
        }

    def cleanup_stream(self, stream_id: str) -> bool:
        """Manually cleanup a specific stream."""
        return self._active_streams.pop(stream_id, None) is not None


__all__ = ["StreamingHandler", "StreamingBuffer", "StreamingState"]
