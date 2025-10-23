"""Exception hierarchy for LogiLLM v3.

This module defines all exceptions used throughout LogiLLM, organized by component
layer and providing rich context for debugging and error recovery.
"""

# Base exceptions
# Advanced exceptions
from .advanced import (
    FallbackExceptionGroup,
    GraphNodeStatusError,
    GraphRuntimeError,
    GraphSetupError,
)
from .base import LogiLLMError, LogiLLMRuntimeError, UserError

# Provider layer exceptions
from .provider import (
    ModelHTTPError,
    ProviderError,
    QuotaExceededError,
    RateLimitError,
    UsageLimitExceeded,
)

# Runtime exceptions
from .runtime import (
    AdapterError,
    ModuleError,
    SerializationError,
    StreamingError,
    UnexpectedModelBehavior,
)

# System exceptions
from .system import CacheError, ConfigurationError, OperationTimeout, OptimizationError

# Tool control exceptions
from .tools import ApprovalRequired, CallDeferred, ModelRetry, ToolRetryError

# Utilities
from .utils import HTTP_STATUS_EXCEPTIONS, create_exception_from_status

# Validation exceptions
from .validation import DataValidationError, SignatureError

__all__ = [
    # Base exceptions
    "LogiLLMError",
    "UserError",
    "LogiLLMRuntimeError",
    # Provider layer
    "ProviderError",
    "ModelHTTPError",
    "RateLimitError",
    "QuotaExceededError",
    "UsageLimitExceeded",
    # Signature layer
    "SignatureError",
    "DataValidationError",
    # Adapter layer
    "AdapterError",
    "SerializationError",
    "StreamingError",
    # Module layer
    "ModuleError",
    "UnexpectedModelBehavior",
    # Tool control
    "ModelRetry",
    "CallDeferred",
    "ApprovalRequired",
    "ToolRetryError",
    # System level
    "ConfigurationError",
    "OperationTimeout",
    "CacheError",
    "OptimizationError",
    # Advanced features
    "FallbackExceptionGroup",
    "GraphSetupError",
    "GraphRuntimeError",
    "GraphNodeStatusError",
    # Utilities
    "create_exception_from_status",
]
