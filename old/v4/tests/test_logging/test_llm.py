"""
Unit tests for LLM request/response logging utilities.

Tests cover:
- TokenUsage data structure
- LLMRequest creation and serialization
- LLMResponse creation and serialization
- LLMLogger functionality and performance tracking
- PII masking in LLM logs
- Utility functions for request/response creation
- Integration with callback system
- Error handling and logging
"""

import time
from unittest.mock import Mock, patch

import pytest

from logillm.config import LoggingConfig
from logillm.logging.base import LogRecord
from logillm.logging.callbacks import Event, EventType
from logillm.logging.llm import (
    LLMLogger,
    LLMRequest,
    LLMResponse,
    TokenUsage,
    create_request_from_messages,
    create_response_from_dict,
    get_llm_logger,
    log_llm_error,
    log_llm_request,
    log_llm_response,
)


@pytest.mark.unit
class TestTokenUsage:
    """Test TokenUsage data structure."""

    def test_token_usage_creation_default(self):
        """Test TokenUsage creation with default values."""
        usage = TokenUsage()

        assert usage.prompt_tokens == 0
        assert usage.completion_tokens == 0
        assert usage.total_tokens == 0

    def test_token_usage_creation_with_values(self):
        """Test TokenUsage creation with provided values."""
        usage = TokenUsage(prompt_tokens=50, completion_tokens=25, total_tokens=75)

        assert usage.prompt_tokens == 50
        assert usage.completion_tokens == 25
        assert usage.total_tokens == 75

    def test_token_usage_to_dict(self):
        """Test TokenUsage to_dict conversion."""
        usage = TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150)

        data = usage.to_dict()

        assert data == {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}


@pytest.mark.unit
class TestLLMRequest:
    """Test LLMRequest functionality."""

    def test_llm_request_creation_basic(self):
        """Test basic LLMRequest creation."""
        request = LLMRequest()

        assert isinstance(request.request_id, str)
        assert len(request.request_id) > 0
        assert isinstance(request.timestamp, float)
        assert request.provider == "unknown"
        assert request.model == "unknown"
        assert request.messages == []
        assert request.additional_params == {}
        assert request.tags == []

    def test_llm_request_creation_with_values(self, sample_llm_request):
        """Test LLMRequest creation with all values."""
        request = sample_llm_request

        assert request.request_id == "llm-req-123"
        assert request.timestamp == 1234567890.123
        assert request.provider == "openai"
        assert request.model == "gpt-4"
        assert len(request.messages) == 2
        assert request.messages[0]["role"] == "system"
        assert request.messages[1]["role"] == "user"
        assert request.temperature == 0.7
        assert request.max_tokens == 1000
        assert request.user_id == "user-123"
        assert request.tags == ["test", "conversation"]

    def test_llm_request_to_dict_no_masking(self, sample_llm_request):
        """Test LLMRequest to_dict without masking."""
        request = sample_llm_request
        data = request.to_dict(mask_sensitive=False)

        assert data["request_id"] == "llm-req-123"
        assert data["provider"] == "openai"
        assert data["model"] == "gpt-4"
        assert data["temperature"] == 0.7
        assert data["messages"] == request.messages  # Unmasked
        assert data["system_prompt"] is None
        assert data["user_id"] == "user-123"
        assert data["tags"] == ["test", "conversation"]

    def test_llm_request_to_dict_with_masking(self, sample_llm_request):
        """Test LLMRequest to_dict with masking enabled."""
        request = sample_llm_request
        data = request.to_dict(mask_sensitive=True)

        # Basic fields should be unchanged
        assert data["provider"] == "openai"
        assert data["model"] == "gpt-4"

        # Messages should be masked
        assert data["messages"] != request.messages
        assert len(data["messages"]) == len(request.messages)

    def test_llm_request_mask_messages(self):
        """Test message masking functionality."""
        messages = [
            {"role": "user", "content": "My email is john@example.com"},
            {"role": "assistant", "content": "I can help with that"},
        ]

        request = LLMRequest(messages=messages)
        masked_messages = request._mask_messages(messages)

        # Should mask email in first message
        assert "john@example.com" not in masked_messages[0]["content"]
        assert "[EMAIL]" in masked_messages[0]["content"]

        # Second message should be unchanged (no PII)
        assert masked_messages[1]["content"] == "I can help with that"

    def test_llm_request_mask_text_patterns(self):
        """Test text masking with various PII patterns."""
        request = LLMRequest()

        test_cases = [
            ("Contact me at john.doe@example.com", "[EMAIL]"),
            ("My SSN is 123-45-6789", "[SSN]"),
            ("Card number: 4111 1111 1111 1111", "[CARD]"),
            ("Call me at 5551234567", "[PHONE]"),
            ("API key: sk-1234567890abcdef", "[CREDENTIAL]"),
            ("Password: secret123", "[CREDENTIAL]"),
            ("No sensitive data here", None),  # Should be unchanged
        ]

        for text, expected_mask in test_cases:
            masked = request._mask_text(text)
            if expected_mask:
                assert expected_mask in masked
                # Original sensitive data should be removed
                if expected_mask == "[EMAIL]":
                    assert "@" not in masked or "[EMAIL]" in masked
            else:
                assert masked == text  # Unchanged

    def test_llm_request_mask_text_none(self):
        """Test text masking with None input."""
        request = LLMRequest()
        result = request._mask_text(None)
        assert result is None

    def test_llm_request_with_system_prompt(self):
        """Test LLMRequest with system prompt."""
        request = LLMRequest(
            system_prompt="You are a helpful assistant with access to user email: test@example.com"
        )

        data = request.to_dict(mask_sensitive=True)

        # System prompt should be masked
        assert "test@example.com" not in data["system_prompt"]
        assert "[EMAIL]" in data["system_prompt"]


@pytest.mark.unit
class TestLLMResponse:
    """Test LLMResponse functionality."""

    def test_llm_response_creation_basic(self):
        """Test basic LLMResponse creation."""
        response = LLMResponse(request_id="req-123")

        assert response.request_id == "req-123"
        assert isinstance(response.timestamp, float)
        assert response.choices == []
        assert response.content is None
        assert response.usage is None
        assert response.provider_data == {}
        assert response.error is None

    def test_llm_response_creation_with_values(self, sample_llm_response):
        """Test LLMResponse creation with all values."""
        response = sample_llm_response

        assert response.request_id == "llm-req-123"
        assert response.timestamp == 1234567890.456
        assert len(response.choices) == 1
        assert response.content == "Hello! How can I help you?"
        assert response.finish_reason == "stop"
        assert isinstance(response.usage, TokenUsage)
        assert response.usage.total_tokens == 30
        assert response.latency_ms == 250.0
        assert response.tokens_per_second == 40.0

    def test_llm_response_to_dict_no_masking(self, sample_llm_response):
        """Test LLMResponse to_dict without masking."""
        response = sample_llm_response
        data = response.to_dict(mask_sensitive=False)

        assert data["request_id"] == "llm-req-123"
        assert data["content"] == "Hello! How can I help you?"
        assert data["choices"] == response.choices  # Unmasked
        assert data["finish_reason"] == "stop"
        assert data["usage"]["total_tokens"] == 30
        assert data["latency_ms"] == 250.0
        assert data["tokens_per_second"] == 40.0

    def test_llm_response_to_dict_with_masking(self, sample_llm_response):
        """Test LLMResponse to_dict with masking enabled."""
        response = sample_llm_response
        data = response.to_dict(mask_sensitive=True)

        # Basic fields should be unchanged
        assert data["request_id"] == "llm-req-123"
        assert data["finish_reason"] == "stop"
        assert data["latency_ms"] == 250.0

        # Content and choices should be processed for masking
        assert "content" in data
        assert "choices" in data

    def test_llm_response_mask_choices(self):
        """Test choice masking functionality."""
        choices = [
            {
                "message": {
                    "role": "assistant",
                    "content": "Your email john@example.com has been processed",
                },
                "finish_reason": "stop",
            }
        ]

        response = LLMResponse(request_id="req-123", choices=choices)
        masked_choices = response._mask_choices(choices)

        # Should mask email in content
        assert "john@example.com" not in masked_choices[0]["message"]["content"]
        assert "[EMAIL]" in masked_choices[0]["message"]["content"]
        assert masked_choices[0]["finish_reason"] == "stop"  # Unchanged

    def test_llm_response_mask_choices_text_format(self):
        """Test choice masking with text format (completion API)."""
        choices = [{"text": "Contact support at help@company.com for assistance", "index": 0}]

        response = LLMResponse(request_id="req-123", choices=choices)
        masked_choices = response._mask_choices(choices)

        # Should mask email in text
        assert "help@company.com" not in masked_choices[0]["text"]
        assert "[EMAIL]" in masked_choices[0]["text"]

    def test_llm_response_with_error(self):
        """Test LLMResponse with error information."""
        response = LLMResponse(
            request_id="req-123", error="API rate limit exceeded", error_code="rate_limit_exceeded"
        )

        data = response.to_dict()
        assert data["error"] == "API rate limit exceeded"
        assert data["error_code"] == "rate_limit_exceeded"


@pytest.mark.unit
class TestLLMLogger:
    """Test LLMLogger functionality."""

    def test_llm_logger_creation(self, mock_logger, basic_logging_config):
        """Test LLMLogger creation."""
        logger = LLMLogger(
            logger=mock_logger,
            config=basic_logging_config,
            mask_sensitive=True,
            track_performance=True,
        )

        assert logger.logger == mock_logger
        assert logger.config == basic_logging_config
        assert logger.mask_sensitive is True
        assert logger.track_performance is True
        assert logger._active_requests == {}

    def test_llm_logger_default_values(self):
        """Test LLMLogger with default values."""
        with patch("logillm.logging.llm.get_logger") as mock_get_logger:
            mock_logger = Mock()
            mock_get_logger.return_value = mock_logger

            logger = LLMLogger()

            assert logger.logger == mock_logger
            assert isinstance(logger.config, LoggingConfig)
            assert logger.mask_sensitive is True
            assert logger.track_performance is True

    @patch("logillm.logging.llm.get_current_context")
    @patch("logillm.logging.llm.emit_event")
    def test_log_request(self, mock_emit_event, mock_get_context, sample_llm_request):
        """Test logging LLM request."""
        from logillm.logging.context import LoggingContext

        context = LoggingContext(
            request_id="ctx-req", correlation_id="ctx-corr", user_id="ctx-user"
        )
        mock_get_context.return_value = context

        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger)

        request_id = logger.log_request(sample_llm_request)

        # Should return request ID
        assert request_id == sample_llm_request.request_id

        # Should update request with context
        assert sample_llm_request.correlation_id == "ctx-corr"
        assert sample_llm_request.user_id == "ctx-user"

        # Should log the request
        mock_logger.log.assert_called_once()
        record = mock_logger.log.call_args[0][0]
        assert isinstance(record, LogRecord)
        assert record.level == "INFO"
        assert "LLM request to openai/gpt-4" in record.message
        assert "llm_request" in record.data
        assert "llm_request" in record.tags

        # Should track request for performance
        assert sample_llm_request.request_id in logger._active_requests

        # Should emit callback event
        mock_emit_event.assert_called_once()
        event = mock_emit_event.call_args[0][0]
        assert isinstance(event, Event)
        assert event.event_type == EventType.REQUEST_START

    @patch("logillm.logging.llm.get_current_context")
    @patch("logillm.logging.llm.emit_event")
    def test_log_response_success(self, mock_emit_event, mock_get_context, sample_llm_response):
        """Test logging successful LLM response."""
        from logillm.logging.context import LoggingContext

        context = LoggingContext(request_id="ctx-req")
        mock_get_context.return_value = context

        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, track_performance=True)

        # Add request to active requests for performance tracking
        request_start_time = time.time() - 0.5  # 500ms ago
        logger._active_requests[sample_llm_response.request_id] = request_start_time

        logger.log_response(sample_llm_response)

        # Should calculate performance metrics
        assert sample_llm_response.latency_ms is not None
        assert sample_llm_response.latency_ms > 0
        assert sample_llm_response.tokens_per_second is not None

        # Should remove from active requests
        assert sample_llm_response.request_id not in logger._active_requests

        # Should log the response
        mock_logger.log.assert_called_once()
        record = mock_logger.log.call_args[0][0]
        assert record.level == "INFO"
        assert "LLM response received" in record.message
        assert "(30 tokens)" in record.message
        assert "llm_response" in record.tags

        # Should emit success event
        mock_emit_event.assert_called_once()
        event = mock_emit_event.call_args[0][0]
        assert event.event_type == EventType.REQUEST_END
        assert event.data["success"] is True

    @patch("logillm.logging.llm.get_current_context")
    @patch("logillm.logging.llm.emit_event")
    def test_log_response_error(self, mock_emit_event, mock_get_context):
        """Test logging LLM response with error."""
        from logillm.logging.context import LoggingContext

        context = LoggingContext(request_id="ctx-req")
        mock_get_context.return_value = context

        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger)

        error_response = LLMResponse(
            request_id="req-error", error="Rate limit exceeded", error_code="rate_limit"
        )

        logger.log_response(error_response)

        # Should log as error
        mock_logger.log.assert_called_once()
        record = mock_logger.log.call_args[0][0]
        assert record.level == "ERROR"
        assert "LLM request failed" in record.message
        assert "Rate limit exceeded" in record.message

        # Should emit error event
        mock_emit_event.assert_called_once()
        event = mock_emit_event.call_args[0][0]
        assert event.event_type == EventType.REQUEST_ERROR
        assert event.data["success"] is False

    def test_log_response_with_request_context(self, sample_llm_request, sample_llm_response):
        """Test log_response with original request for context."""
        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger)

        logger.log_response(sample_llm_response, request=sample_llm_request)

        # Should include request context in log
        record = mock_logger.log.call_args[0][0]
        assert record.data["provider"] == "openai"
        assert record.data["model"] == "gpt-4"
        assert "test" in record.tags
        assert "conversation" in record.tags

    def test_log_error(self, sample_llm_request):
        """Test logging LLM error."""
        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, track_performance=True)

        # Add request to active requests
        logger._active_requests["req-error"] = time.time() - 0.1

        error = Exception("Connection timeout")
        logger.log_error("req-error", error, request=sample_llm_request)

        # Should remove from active requests
        assert "req-error" not in logger._active_requests

        # Should log error response
        mock_logger.log.assert_called_once()
        record = mock_logger.log.call_args[0][0]
        assert record.level == "ERROR"
        assert "LLM request failed" in record.message

    def test_get_stats(self):
        """Test get_stats method."""
        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, mask_sensitive=False, track_performance=True)

        # Add some active requests
        logger._active_requests["req-1"] = time.time()
        logger._active_requests["req-2"] = time.time()

        stats = logger.get_stats()

        assert stats["active_requests"] == 2
        assert stats["tracking_performance"] is True
        assert stats["masking_sensitive"] is False


@pytest.mark.unit
class TestLLMLoggerIntegration:
    """Test LLMLogger integration with other components."""

    @patch("logillm.logging.llm.get_current_context")
    def test_request_response_pairing(self, mock_get_context):
        """Test that requests and responses are properly paired."""
        from logillm.logging.context import LoggingContext

        context = LoggingContext(request_id="ctx-req")
        mock_get_context.return_value = context

        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, track_performance=True)

        # Log request
        request = LLMRequest(request_id="pair-test", provider="openai", model="gpt-3.5-turbo")
        logger.log_request(request)

        # Verify request is tracked
        assert "pair-test" in logger._active_requests

        # Log response
        response = LLMResponse(request_id="pair-test", content="Response content")
        logger.log_response(response)

        # Verify pairing and cleanup
        assert "pair-test" not in logger._active_requests
        assert response.latency_ms is not None

    def test_performance_tracking_disabled(self):
        """Test LLMLogger with performance tracking disabled."""
        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, track_performance=False)

        request = LLMRequest(request_id="no-track")
        logger.log_request(request)

        # Should not track request
        assert "no-track" not in logger._active_requests

        response = LLMResponse(request_id="no-track")
        logger.log_response(response)

        # Should not calculate latency
        assert response.latency_ms is None


@pytest.mark.unit
class TestGlobalLLMFunctions:
    """Test global LLM logging functions."""

    @patch("logillm.logging.llm._llm_logger")
    def test_get_llm_logger_singleton(self, mock_logger):
        """Test get_llm_logger returns singleton."""
        mock_logger = None

        with patch("logillm.logging.llm.LLMLogger") as mock_class:
            mock_instance = Mock()
            mock_class.return_value = mock_instance

            logger1 = get_llm_logger()
            logger2 = get_llm_logger()

            assert logger1 == logger2
            mock_class.assert_called_once()

    @patch("logillm.logging.llm.get_llm_logger")
    def test_log_llm_request_global(self, mock_get_logger):
        """Test global log_llm_request function."""
        mock_logger = Mock()
        mock_logger.log_request.return_value = "req-123"
        mock_get_logger.return_value = mock_logger

        request = Mock()
        result = log_llm_request(request)

        mock_get_logger.assert_called_once()
        mock_logger.log_request.assert_called_once_with(request)
        assert result == "req-123"

    @patch("logillm.logging.llm.get_llm_logger")
    def test_log_llm_response_global(self, mock_get_logger):
        """Test global log_llm_response function."""
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger

        response = Mock()
        request = Mock()
        log_llm_response(response, request)

        mock_logger.log_response.assert_called_once_with(response, request)

    @patch("logillm.logging.llm.get_llm_logger")
    def test_log_llm_error_global(self, mock_get_logger):
        """Test global log_llm_error function."""
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger

        error = Exception("Test error")
        request = Mock()
        log_llm_error("req-123", error, request)

        mock_logger.log_error.assert_called_once_with("req-123", error, request)


@pytest.mark.unit
class TestUtilityFunctions:
    """Test utility functions for LLM logging."""

    def test_create_request_from_messages(self):
        """Test create_request_from_messages utility."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]

        request = create_request_from_messages(
            provider="anthropic",
            model="claude-3",
            messages=messages,
            temperature=0.5,
            max_tokens=500,
        )

        assert isinstance(request, LLMRequest)
        assert request.provider == "anthropic"
        assert request.model == "claude-3"
        assert request.messages == messages
        assert request.temperature == 0.5
        assert request.max_tokens == 500
        assert isinstance(request.request_id, str)

    def test_create_response_from_dict(self):
        """Test create_response_from_dict utility."""
        response_data = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello there!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "model": "gpt-3.5-turbo",
            "id": "chatcmpl-123",
        }

        response = create_response_from_dict("req-123", response_data)

        assert isinstance(response, LLMResponse)
        assert response.request_id == "req-123"
        assert response.choices == response_data["choices"]
        assert response.content == "Hello there!"
        assert response.finish_reason == "stop"
        assert isinstance(response.usage, TokenUsage)
        assert response.usage.total_tokens == 15
        assert response.provider_data == response_data

    def test_create_response_from_dict_completion_format(self):
        """Test create_response_from_dict with completion API format."""
        response_data = {
            "choices": [{"text": "The answer is 42", "index": 0, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
        }

        response = create_response_from_dict("req-456", response_data)

        assert response.content == "The answer is 42"
        assert response.finish_reason == "stop"

    def test_create_response_from_dict_no_usage(self):
        """Test create_response_from_dict without usage information."""
        response_data = {
            "choices": [{"message": {"content": "Response"}}],
        }

        response = create_response_from_dict("req-789", response_data)

        assert response.usage is None
        assert response.content == "Response"

    def test_create_response_from_dict_empty_choices(self):
        """Test create_response_from_dict with empty choices."""
        response_data = {"choices": []}

        response = create_response_from_dict("req-empty", response_data)

        assert response.content is None
        assert response.finish_reason is None
        assert response.choices == []


@pytest.mark.unit
@pytest.mark.pii_masking
class TestLLMPIIMasking:
    """Test PII masking in LLM logging."""

    def test_request_masks_sensitive_messages(self):
        """Test that LLMRequest masks sensitive data in messages."""
        messages = [
            {
                "role": "user",
                "content": "My email is john.doe@example.com and my phone is 555-123-4567",
            },
            {"role": "user", "content": "Here's my API key: sk-1234567890abcdefghijklmnop"},
        ]

        request = LLMRequest(messages=messages)
        data = request.to_dict(mask_sensitive=True)

        # Emails and phones should be masked
        message_content = str(data["messages"])
        assert "john.doe@example.com" not in message_content
        assert "555-123-4567" not in message_content
        assert "sk-1234567890abcdefghijklmnop" not in message_content
        assert "[EMAIL]" in message_content
        assert "[PHONE]" in message_content
        assert "[CREDENTIAL]" in message_content

    def test_request_masks_system_prompt(self):
        """Test that LLMRequest masks sensitive data in system prompt."""
        system_prompt = "You can access user data at admin@company.com with token abc123def456"
        request = LLMRequest(system_prompt=system_prompt)

        data = request.to_dict(mask_sensitive=True)

        assert "admin@company.com" not in data["system_prompt"]
        assert "[EMAIL]" in data["system_prompt"]
        assert "abc123def456" not in data["system_prompt"]

    def test_response_masks_sensitive_content(self):
        """Test that LLMResponse masks sensitive data in response."""
        choices = [
            {
                "message": {
                    "role": "assistant",
                    "content": "I've sent the information to support@example.com",
                },
                "finish_reason": "stop",
            }
        ]

        response = LLMResponse(
            request_id="req-123",
            choices=choices,
            content="I've sent the information to support@example.com",
        )

        data = response.to_dict(mask_sensitive=True)

        # Both content and choices should be masked
        assert "support@example.com" not in data["content"]
        assert "support@example.com" not in str(data["choices"])
        assert "[EMAIL]" in data["content"]

    def test_masking_preserves_structure(self):
        """Test that masking preserves message structure."""
        messages = [
            {"role": "user", "content": "Contact me at test@example.com", "metadata": {"id": 1}},
            {"role": "assistant", "content": "I'll help you", "metadata": {"confidence": 0.9}},
        ]

        request = LLMRequest(messages=messages)
        data = request.to_dict(mask_sensitive=True)

        # Structure should be preserved
        assert len(data["messages"]) == 2
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][0]["metadata"]["id"] == 1
        assert data["messages"][1]["metadata"]["confidence"] == 0.9

        # Only content should be masked
        assert "[EMAIL]" in data["messages"][0]["content"]
        assert data["messages"][1]["content"] == "I'll help you"

    def test_masking_disabled(self):
        """Test that masking can be disabled."""
        request = LLMRequest(messages=[{"role": "user", "content": "My email: test@example.com"}])

        data = request.to_dict(mask_sensitive=False)

        # Should contain original sensitive data
        assert "test@example.com" in str(data["messages"])
        assert "[EMAIL]" not in str(data["messages"])


@pytest.mark.unit
class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_llm_request_empty_messages(self):
        """Test LLMRequest with empty messages."""
        request = LLMRequest(messages=[])
        data = request.to_dict()

        assert data["messages"] == []

    def test_llm_response_empty_choices(self):
        """Test LLMResponse with empty choices."""
        response = LLMResponse(request_id="req-123", choices=[])
        data = response.to_dict()

        assert data["choices"] == []
        assert data["content"] is None

    def test_token_usage_zero_values(self):
        """Test TokenUsage with zero values."""
        usage = TokenUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        data = usage.to_dict()

        assert data["prompt_tokens"] == 0
        assert data["completion_tokens"] == 0
        assert data["total_tokens"] == 0

    def test_llm_logger_with_none_request_id(self):
        """Test LLMLogger handles missing request in active requests."""
        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, track_performance=True)

        # Try to log response for non-existent request
        response = LLMResponse(request_id="missing-req")
        logger.log_response(response)

        # Should handle gracefully
        assert response.latency_ms is None
        mock_logger.log.assert_called_once()

    def test_create_response_from_dict_malformed_data(self):
        """Test create_response_from_dict with malformed data."""
        # Missing required fields
        response_data = {"some_field": "some_value"}

        response = create_response_from_dict("req-123", response_data)

        # Should create response with defaults
        assert response.request_id == "req-123"
        assert response.choices == []
        assert response.content is None
        assert response.usage is None

    def test_mask_text_with_complex_patterns(self):
        """Test masking with complex and overlapping patterns."""
        request = LLMRequest()

        complex_text = (
            "Multiple patterns: email@test.com, phone 555-123-4567, "
            "SSN 123-45-6789, and card 4111-1111-1111-1111 in one message"
        )

        masked = request._mask_text(complex_text)

        # All patterns should be masked
        assert "[EMAIL]" in masked
        assert "[PHONE]" in masked
        assert "[SSN]" in masked
        assert "[CARD]" in masked

        # Original sensitive data should be gone
        assert "email@test.com" not in masked
        assert "555-123-4567" not in masked

    def test_llm_logger_concurrent_requests(self):
        """Test LLMLogger handling concurrent requests."""
        mock_logger = Mock()
        logger = LLMLogger(logger=mock_logger, track_performance=True)

        # Add multiple concurrent requests
        request_ids = ["req-1", "req-2", "req-3"]
        for req_id in request_ids:
            logger._active_requests[req_id] = time.time()

        # Log responses out of order
        for req_id in reversed(request_ids):
            response = LLMResponse(request_id=req_id)
            logger.log_response(response)

        # All should be handled correctly
        assert len(logger._active_requests) == 0
        assert mock_logger.log.call_count == 3
