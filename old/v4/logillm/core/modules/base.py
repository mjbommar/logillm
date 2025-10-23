"""
LogiLLM v3 Core Modules - Base Module

Base class for all LogiLLM v3 foundational modules.
Provides common functionality and interface consistency.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

from ...logging import get_logger
from .types import (
    AsyncCallbackFunction,
    CallbackFunction,
    ExecutionContext,
    ModuleCapability,
    ModuleConfig,
    ModuleMetadata,
    ModuleResult,
)

logger = get_logger(__name__)


class BaseModule(ABC):
    """
    Base class for all LogiLLM v3 foundational modules.

    Provides common functionality including:
    - Module lifecycle management
    - Error handling and logging
    - Configuration management
    - Callback support
    - Async/sync execution patterns
    """

    def __init__(self, config: ModuleConfig | None = None):
        """
        Initialize the base module.

        Args:
            config: Optional module configuration
        """
        self.config = config or ModuleConfig()
        self.metadata: ModuleMetadata | None = None
        self.is_initialized = False
        self.context: dict[str, Any] = {}
        self.callbacks: list[CallbackFunction | AsyncCallbackFunction] = []
        self._execution_count = 0
        self._last_execution_time: datetime | None = None

    @abstractmethod
    def get_capabilities(self) -> list[ModuleCapability]:
        """
        Return list of module capabilities.

        Returns:
            List of capabilities this module provides
        """
        pass

    def initialize(self, context: ExecutionContext | None = None) -> None:
        """
        Initialize the module with context.

        Args:
            context: Optional execution context
        """
        if context:
            self.context.update(context.parameters)
            self.context["session_id"] = context.session_id
            self.context["user_id"] = context.user_id
            self.context["environment"] = context.environment

        self.is_initialized = True

    def get_status(self) -> dict[str, Any]:
        """
        Get current module status.

        Returns:
            Dictionary containing module status information
        """
        return {
            "initialized": self.is_initialized,
            "enabled": self.config.enabled,
            "capabilities": [cap.value for cap in self.get_capabilities()],
            "context_keys": list(self.context.keys()),
            "execution_count": self._execution_count,
            "last_execution": self._last_execution_time.isoformat()
            if self._last_execution_time
            else None,
            "debug_mode": self.config.debug,
        }

    def add_callback(self, callback: CallbackFunction | AsyncCallbackFunction) -> None:
        """
        Add a callback function to be called after execution.

        Args:
            callback: Function to call with ModuleResult after execution
        """
        self.callbacks.append(callback)

    def remove_callback(self, callback: CallbackFunction | AsyncCallbackFunction) -> bool:
        """
        Remove a callback function.

        Args:
            callback: Function to remove

        Returns:
            True if callback was found and removed, False otherwise
        """
        try:
            self.callbacks.remove(callback)
            return True
        except ValueError:
            return False

    async def _call_callbacks(self, result: ModuleResult) -> None:
        """
        Call all registered callbacks with the execution result.

        Args:
            result: The execution result to pass to callbacks
        """
        for callback in self.callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(result)  # type: ignore
                else:
                    callback(result)  # type: ignore
            except Exception as e:
                # Don't let callback errors break execution. Log with context.
                logger.warning(
                    "Callback error",
                    module=type(self).__name__,
                    callback=getattr(callback, "__name__", type(callback).__name__),
                    error=str(e),
                    error_type=type(e).__name__,
                )

    def _create_result(
        self,
        success: bool,
        data: Any = None,
        error: str | None = None,
        execution_time: float | None = None,
        **metadata_kwargs: Any,
    ) -> ModuleResult:
        """
        Create a standardized module result.

        Args:
            success: Whether execution succeeded
            data: Result data
            error: Error message if failed
            execution_time: Execution time in seconds
            **metadata_kwargs: Additional metadata

        Returns:
            ModuleResult instance
        """
        metadata = {
            "module_name": type(self).__name__,
            "execution_count": self._execution_count,
            "context": dict(self.context),
            **metadata_kwargs,
        }

        return ModuleResult(
            success=success,
            data=data,
            error=error,
            execution_time=execution_time,
            metadata=metadata,
        )

    def _validate_config(self) -> None:
        """Validate module configuration."""
        if not self.config.enabled:
            # Preserve backward-compatible behavior expected by tests
            raise RuntimeError(f"Module {type(self).__name__} is disabled")

    def _pre_execution_hook(self, **kwargs: Any) -> dict[str, Any]:
        """
        Hook called before execution. Override to add custom behavior.

        Args:
            **kwargs: Execution arguments

        Returns:
            Modified kwargs for execution
        """
        return kwargs

    def _post_execution_hook(self, result: ModuleResult, **kwargs: Any) -> ModuleResult:
        """
        Hook called after execution. Override to add custom behavior.

        Args:
            result: Execution result
            **kwargs: Original execution arguments

        Returns:
            Modified result
        """
        return result

    async def execute_with_context(self, context: ExecutionContext, **kwargs: Any) -> ModuleResult:
        """
        Execute the module with full context management.

        Args:
            context: Execution context
            **kwargs: Additional execution arguments

        Returns:
            Module execution result
        """
        # Initialize or refresh context
        if not self.is_initialized:
            self.initialize(context)
        else:
            # Refresh execution context for this run to support reusing instances
            try:
                if context:
                    self.context.update(context.parameters)
                    self.context["session_id"] = context.session_id
                    self.context["user_id"] = context.user_id
                    self.context["environment"] = context.environment
            except Exception:
                pass

        # Validate configuration
        self._validate_config()

        # Update execution tracking
        self._execution_count += 1
        self._last_execution_time = datetime.now(timezone.utc)

        # Pre-execution hook
        kwargs = self._pre_execution_hook(**kwargs)

        start_time = time.time()
        try:
            # Execute the module (implemented by subclasses)
            result_data = await self._execute_implementation(**kwargs)
            execution_time = time.time() - start_time

            result = self._create_result(
                success=True,
                data=result_data,
                execution_time=execution_time,
                session_id=context.session_id,
                user_id=context.user_id,
            )

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = str(e)
            logger.error(
                "Module execution failed",
                module=type(self).__name__,
                session_id=context.session_id,
                user_id=context.user_id,
                error=error_msg,
                error_type=type(e).__name__,
            )

            result = self._create_result(
                success=False,
                error=error_msg,
                execution_time=execution_time,
                session_id=context.session_id,
                user_id=context.user_id,
                exception_type=type(e).__name__,
            )

        # Post-execution hook
        result = self._post_execution_hook(result, **kwargs)

        # Call callbacks
        await self._call_callbacks(result)

        return result

    @abstractmethod
    async def _execute_implementation(self, **kwargs: Any) -> Any:
        """
        Implementation-specific execution logic.

        This method must be implemented by each module subclass.

        Args:
            **kwargs: Execution arguments

        Returns:
            Module-specific result data
        """
        pass

    def __repr__(self) -> str:
        """String representation of the module."""
        return (
            f"{type(self).__name__}("
            f"initialized={self.is_initialized}, "
            f"enabled={self.config.enabled}, "
            f"capabilities={[cap.value for cap in self.get_capabilities()]}"
            f")"
        )


class ConfigurableModule(BaseModule):
    """
    Base class for modules with type-safe configuration.

    Provides automatic config validation and type hints.
    """

    ConfigClass: type[BaseModel] = ModuleConfig

    def __init__(self, config: dict[str, Any] | BaseModel | None = None):
        """
        Initialize with type-safe configuration.

        Args:
            config: Configuration as dict or config model instance
        """
        if config is None:
            typed_config = self.ConfigClass()
        elif isinstance(config, dict):
            typed_config = self.ConfigClass(**config)
        else:
            typed_config = config

        # Convert to base ModuleConfig for compatibility
        if hasattr(typed_config, "model_dump"):
            # Cast to get proper type checking
            from pydantic import BaseModel

            if isinstance(typed_config, BaseModel):
                base_config = ModuleConfig(**typed_config.model_dump())
            else:
                base_config = ModuleConfig()
        else:
            base_config = ModuleConfig()

        super().__init__(base_config)
        self.typed_config = typed_config

    def get_config(self) -> BaseModel:
        """Get the typed configuration."""
        return self.typed_config


__all__ = [
    "BaseModule",
    "ConfigurableModule",
]
