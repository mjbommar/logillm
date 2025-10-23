"""
LogiLLM v3 Core Modules - Utilities

Utilities for module composition, pipeline execution, and common operations.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, TypeVar

from ...exceptions import UserError
from ...logging import get_logger
from .base import BaseModule
from .types import ExecutionContext, ModuleCapability, ModuleName, ModuleResult, SessionId

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModule)


class ModuleComposer:
    """
    Utility for composing modules together into pipelines.

    Supports sequential, parallel, and conditional execution patterns.
    """

    def __init__(self, session_id: SessionId | None = None):
        """
        Initialize the composer.

        Args:
            session_id: Optional session ID for tracking
        """
        self.modules: list[BaseModule] = []
        self.execution_order: list[ModuleName] = []
        self.session_id = session_id or f"composer_{int(time.time())}"
        self.context_updates: dict[str, dict[str, Any]] = {}

    def add_module(
        self,
        module: BaseModule | type[BaseModule],
        name: ModuleName | None = None,
        config: dict[str, Any] | None = None,
    ) -> ModuleComposer:
        """
        Add a module to the composition.

        Args:
            module: Module instance or class
            name: Optional name for the module
            config: Optional configuration for the module

        Returns:
            Self for method chaining
        """
        # Create instance if class was passed
        if isinstance(module, type):
            if config:
                module_instance = module(**config)
            else:
                module_instance = module()
        else:
            module_instance = module

        self.modules.append(module_instance)

        # Use provided name or class name
        module_name = name or type(module_instance).__name__.lower()
        self.execution_order.append(module_name)

        return self

    def add_context_update(
        self, module_name: ModuleName, updates: dict[str, Any]
    ) -> ModuleComposer:
        """
        Add context updates to apply before a specific module execution.

        Args:
            module_name: Name of the module to update context for
            updates: Context updates to apply

        Returns:
            Self for method chaining
        """
        self.context_updates[module_name] = updates
        return self

    async def execute_sequential(
        self, context: ExecutionContext | None = None, **initial_params: Any
    ) -> list[ModuleResult]:
        """
        Execute modules sequentially, passing results between them.

        Args:
            context: Optional execution context
            **initial_params: Initial parameters for the pipeline

        Returns:
            List of module results
        """
        if context is None:
            context = ExecutionContext(session_id=self.session_id, parameters=initial_params)
        else:
            context.parameters.update(initial_params)

        results: list[ModuleResult] = []
        accumulated_data: dict[str, Any] = {}

        for i, module in enumerate(self.modules):
            module_name = self.execution_order[i]

            # Apply context updates for this module
            if module_name in self.context_updates:
                context.parameters.update(self.context_updates[module_name])

            # Add accumulated data from previous modules
            context.parameters.update(accumulated_data)

            try:
                result = await module.execute_with_context(context)
                results.append(result)

                # Accumulate successful results
                if result.success and result.data is not None:
                    if isinstance(result.data, dict):
                        accumulated_data.update(result.data)
                    else:
                        accumulated_data[f"{module_name}_result"] = result.data

                # Stop on first failure unless configured otherwise
                if not result.success:
                    break

            except Exception as e:
                logger.error(
                    "Sequential module execution failed",
                    module=module_name,
                    position=i,
                    error=str(e),
                    error_type=type(e).__name__,
                )
                error_result = ModuleResult(
                    success=False,
                    data=None,
                    error=str(e),
                    metadata={
                        "module_name": module_name,
                        "pipeline_position": i,
                        "exception_type": type(e).__name__,
                    },
                )
                results.append(error_result)
                break

        return results

    async def execute_parallel(
        self, context: ExecutionContext | None = None, **initial_params: Any
    ) -> list[ModuleResult]:
        """
        Execute modules in parallel.

        Args:
            context: Optional execution context
            **initial_params: Initial parameters for all modules

        Returns:
            List of module results (in same order as modules)
        """
        if context is None:
            context = ExecutionContext(session_id=self.session_id, parameters=initial_params)
        else:
            context.parameters.update(initial_params)

        # Create tasks for all modules
        tasks = []
        for i, module in enumerate(self.modules):
            module_name = self.execution_order[i]

            # Create a copy of context for each module
            module_context = ExecutionContext(
                session_id=context.session_id,
                user_id=context.user_id,
                environment=context.environment,
                parameters=dict(context.parameters),
            )

            # Apply specific context updates
            if module_name in self.context_updates:
                module_context.parameters.update(self.context_updates[module_name])

            tasks.append(module.execute_with_context(module_context))

        # Execute all modules in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Convert exceptions to ModuleResult objects
        processed_results: list[ModuleResult] = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(
                    "Parallel module execution failed",
                    module=self.execution_order[i],
                    error=str(result),
                    error_type=type(result).__name__,
                )
                error_result = ModuleResult(
                    success=False,
                    data=None,
                    error=str(result),
                    metadata={
                        "module_name": self.execution_order[i],
                        "exception_type": type(result).__name__,
                    },
                )
                processed_results.append(error_result)
            else:
                processed_results.append(result)

        return processed_results

    def get_modules_by_capability(self, capability: ModuleCapability) -> list[BaseModule]:
        """
        Get modules that provide a specific capability.

        Args:
            capability: Capability to search for

        Returns:
            List of modules with the capability
        """
        return [module for module in self.modules if capability in module.get_capabilities()]

    def get_execution_summary(self) -> dict[str, Any]:
        """
        Get a summary of the current composition.

        Returns:
            Dictionary with composition information
        """
        return {
            "session_id": self.session_id,
            "module_count": len(self.modules),
            "execution_order": self.execution_order,
            "capabilities": list(
                {cap for module in self.modules for cap in module.get_capabilities()}
            ),
            "context_updates": self.context_updates,
        }


class ModuleRegistry:
    """
    Registry for managing and discovering LogiLLM modules.
    """

    def __init__(self):
        self._modules: dict[ModuleName, type[BaseModule]] = {}
        self._instances: dict[str, BaseModule] = {}

    def register(self, name: ModuleName, module_class: type[BaseModule]) -> None:
        """
        Register a module class.

        Args:
            name: Module name
            module_class: Module class to register
        """
        if not issubclass(module_class, BaseModule):
            raise UserError(
                "Invalid module class",
                context={"class": repr(module_class)},
                suggestions=["Ensure the class inherits from BaseModule"],
            )

        self._modules[name] = module_class

    def unregister(self, name: ModuleName) -> bool:
        """
        Unregister a module.

        Args:
            name: Module name to unregister

        Returns:
            True if module was found and removed, False otherwise
        """
        if name in self._modules:
            del self._modules[name]
            # Remove any cached instances
            instances_to_remove = [
                key for key in self._instances.keys() if key.startswith(f"{name}:")
            ]
            for key in instances_to_remove:
                del self._instances[key]
            return True
        return False

    def get_module_class(self, name: ModuleName) -> type[BaseModule] | None:
        """
        Get a module class by name.

        Args:
            name: Module name

        Returns:
            Module class if found, None otherwise
        """
        return self._modules.get(name)

    def create_instance(
        self, name: ModuleName, config: dict[str, Any] | None = None, cache_key: str | None = None
    ) -> BaseModule | None:
        """
        Create a module instance.

        Args:
            name: Module name
            config: Optional configuration
            cache_key: Optional cache key for instance reuse

        Returns:
            Module instance if found, None otherwise
        """
        module_class = self.get_module_class(name)
        if not module_class:
            return None

        # Check cache first
        if cache_key:
            full_cache_key = f"{name}:{cache_key}"
            if full_cache_key in self._instances:
                return self._instances[full_cache_key]

        # Create new instance
        try:
            if config:
                instance = module_class(config)
            else:
                instance = module_class()

            # Cache if requested
            if cache_key:
                full_cache_key = f"{name}:{cache_key}"
                self._instances[full_cache_key] = instance

            return instance
        except Exception:
            return None

    def list_modules(self) -> list[ModuleName]:
        """
        List all registered modules.

        Returns:
            List of module names
        """
        return list(self._modules.keys())

    def get_modules_by_capability(self, capability: ModuleCapability) -> list[ModuleName]:
        """
        Get modules that provide a specific capability.

        Args:
            capability: Capability to search for

        Returns:
            List of module names with the capability
        """
        result = []
        for name, module_class in self._modules.items():
            # Create a temporary instance to check capabilities
            try:
                temp_instance = module_class()
                if capability in temp_instance.get_capabilities():
                    result.append(name)
            except Exception:
                # Skip modules that can't be instantiated
                continue

        return result

    def clear_cache(self) -> None:
        """Clear all cached instances."""
        self._instances.clear()


# Global registry instance
registry = ModuleRegistry()


def create_standard_pipeline(session_id: SessionId | None = None) -> ModuleComposer:
    """
    Create a standard module pipeline with all foundational modules.

    Args:
        session_id: Optional session ID

    Returns:
        Configured ModuleComposer
    """
    composer = ModuleComposer(session_id)

    # Try to add each module if available
    for module_name in ["explain", "retry", "refine", "learn", "act"]:
        module_class = registry.get_module_class(module_name)
        if module_class:
            composer.add_module(module_class, module_name)

    return composer


def create_reasoning_pipeline(session_id: SessionId | None = None) -> ModuleComposer:
    """
    Create a pipeline focused on reasoning capabilities.

    Args:
        session_id: Optional session ID

    Returns:
        Configured ModuleComposer for reasoning
    """
    composer = ModuleComposer(session_id)

    # Add modules that provide reasoning capabilities
    reasoning_modules = registry.get_modules_by_capability(ModuleCapability.REASONING)
    for module_name in reasoning_modules:
        module_class = registry.get_module_class(module_name)
        if module_class:
            composer.add_module(module_class, module_name)

    return composer


def execute_with_timeout(coro: Callable, timeout: float, *args, **kwargs) -> Any:
    """
    Execute a coroutine with a timeout.

    Args:
        coro: Coroutine to execute
        timeout: Timeout in seconds
        *args: Arguments for coroutine
        **kwargs: Keyword arguments for coroutine

    Returns:
        Coroutine result

    Raises:
        asyncio.TimeoutError: If execution times out
    """
    return asyncio.wait_for(coro(*args, **kwargs), timeout=timeout)


def batch_execute(
    modules: list[BaseModule], contexts: list[ExecutionContext], max_concurrent: int = 5
) -> list[list[ModuleResult]]:
    """
    Execute multiple modules with multiple contexts concurrently.

    Args:
        modules: List of modules to execute
        contexts: List of execution contexts
        max_concurrent: Maximum concurrent executions

    Returns:
        List of results for each context
    """

    async def _batch_execute():
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _execute_context(context: ExecutionContext) -> list[ModuleResult]:
            async with semaphore:
                results = []
                for module in modules:
                    result = await module.execute_with_context(context)
                    results.append(result)
                return results

        tasks = [_execute_context(context) for context in contexts]
        return await asyncio.gather(*tasks)

    return asyncio.run(_batch_execute())


__all__ = [
    "ModuleComposer",
    "ModuleRegistry",
    "registry",
    "create_standard_pipeline",
    "create_reasoning_pipeline",
    "execute_with_timeout",
    "batch_execute",
]
