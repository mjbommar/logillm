"""
LogiLLM v3 Core Modules - Act

Executes actions using tools and external APIs to complete real-world tasks.
The Act module provides a unified interface for executing actions in the real world
using various tools and services, with action planning and dependency resolution.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from ...exceptions import UserError
from ...logging import get_logger
from .base import ConfigurableModule
from .types import ActionType, Executable, ModuleCapability

logger = get_logger(__name__)


class Tool(BaseModel):
    """A tool that can be used by the Act module."""

    name: str = Field(description="Tool name")
    description: str = Field(description="Tool description")
    parameters: dict[str, Any] = Field(description="Tool parameters schema")
    function: Callable = Field(description="Tool function")
    is_async: bool = Field(default=False, description="Whether tool is async")
    action_type: ActionType = Field(
        default=ActionType.EXTERNAL_COMMAND, description="Type of action this tool performs"
    )
    timeout: float | None = Field(default=None, description="Tool-specific timeout in seconds")
    required_permissions: list[str] = Field(
        default_factory=list, description="Required permissions to use this tool"
    )
    tags: list[str] = Field(default_factory=list, description="Tags for categorizing the tool")

    model_config = ConfigDict(arbitrary_types_allowed=True)

    async def execute(self, parameters: dict[str, Any]) -> Any:
        """Execute the tool with given parameters."""
        if not self.validate_parameters(parameters):
            missing = [
                pname
                for pname, pinfo in self.parameters.items()
                if pinfo.get("required", False) and pname not in parameters
            ]
            raise UserError(
                f"Invalid parameters for tool '{self.name}'",
                context={"tool": self.name, "missing": missing},
                suggestions=[
                    "Provide all required parameters",
                    "Review the tool's parameter schema",
                ],
            )

        if self.is_async:
            return await self.function(**parameters)
        else:
            # Run sync function in executor to avoid blocking
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, lambda: self.function(**parameters))

    def validate_parameters(self, parameters: dict[str, Any]) -> bool:
        """Validate parameters against the tool's schema."""
        # Simple validation - check required parameters exist
        for param_name, param_info in self.parameters.items():
            if param_info.get("required", False) and param_name not in parameters:
                return False
        return True


class ActionResult(BaseModel):
    """Result of an action execution."""

    success: bool = Field(description="Whether action succeeded")
    output: Any = Field(description="Action output")
    error: str | None = Field(default=None, description="Error message if failed")
    tool_used: str = Field(description="Tool that was used")
    execution_time: float = Field(description="Execution time in seconds")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Execution timestamp"
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ActionStep(BaseModel):
    """A single step in an action plan."""

    step_id: str = Field(description="Unique step identifier")
    action: str = Field(description="Action to execute")
    tool_name: str = Field(description="Tool to use for this action")
    parameters: dict[str, Any] = Field(description="Parameters for the action")
    dependencies: list[str] = Field(
        default_factory=list, description="Step IDs this step depends on"
    )
    timeout: float | None = Field(default=None, description="Step-specific timeout")
    retry_count: int = Field(default=0, description="Number of retries allowed")

    model_config = ConfigDict(arbitrary_types_allowed=True)


class ActionPlan(BaseModel):
    """A plan for executing multiple actions."""

    plan_id: str = Field(description="Unique plan identifier")
    goal: str = Field(description="Goal this plan achieves")
    steps: list[ActionStep] = Field(description="Planned action steps")
    dependencies: dict[str, list[str]] = Field(description="Step dependencies mapping")
    estimated_time: float = Field(description="Estimated total execution time")
    parallel_execution: bool = Field(
        default=False, description="Whether steps can be executed in parallel"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), description="Plan creation time"
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def get_executable_steps(self, completed_steps: set[str]) -> list[ActionStep]:
        """Get steps that can be executed now (dependencies met)."""
        executable = []
        for step in self.steps:
            if step.step_id in completed_steps:
                continue

            # Check if all dependencies are completed
            if all(dep in completed_steps for dep in step.dependencies):
                executable.append(step)

        return executable


class ActConfig(BaseModel):
    """Configuration for the Act module."""

    timeout: float = Field(default=30.0, description="Default timeout for actions")
    max_retries: int = Field(default=2, description="Maximum retries for failed actions")
    parallel_execution: bool = Field(default=True, description="Enable parallel execution")
    max_concurrent_actions: int = Field(default=5, description="Maximum concurrent actions")
    safety_checks: bool = Field(default=True, description="Enable safety checks before execution")

    # Tool management
    auto_register_tools: bool = Field(default=True, description="Auto-register decorated tools")
    tool_discovery_paths: list[str] = Field(
        default_factory=list, description="Paths to search for tools"
    )

    # Action planning
    enable_action_planning: bool = Field(
        default=True, description="Enable automatic action planning"
    )
    max_plan_steps: int = Field(default=20, description="Maximum steps in an action plan")
    plan_optimization: bool = Field(default=True, description="Optimize plans for efficiency")

    # Execution settings
    enable_rollback: bool = Field(default=False, description="Enable action rollback on failure")
    log_all_actions: bool = Field(default=True, description="Log all action executions")

    model_config = ConfigDict(arbitrary_types_allowed=True)


class Act(ConfigurableModule):
    """
    Executes actions using tools and external APIs.

    The Act module provides a unified interface for executing actions
    in the real world using various tools and services. It supports
    action planning, dependency resolution, and parallel execution.
    """

    ConfigClass = ActConfig

    def __init__(self, config: dict[str, Any] | ActConfig | None = None):
        """
        Initialize the Act module.

        Args:
            config: Configuration for the module
        """
        super().__init__(config)
        self.tools: dict[str, Tool] = {}
        self.action_history: list[ActionResult] = []
        self.active_plans: dict[str, ActionPlan] = {}
        self._executor = ThreadPoolExecutor(max_workers=self.get_config().max_concurrent_actions)

    def get_capabilities(self) -> list[ModuleCapability]:
        """Return list of module capabilities."""
        return [
            ModuleCapability.EXECUTION,
            ModuleCapability.TOOL_INTEGRATION,
        ]

    async def _execute_implementation(self, **kwargs: Any) -> Any:
        """
        Execute actions based on provided arguments.

        Args:
            **kwargs: Can include 'action', 'goal', 'plan', 'tool_name', 'parameters'

        Returns:
            Action result, plan execution results, or action plan
        """
        if "plan" in kwargs:
            # Execute an action plan
            plan = kwargs["plan"]
            return await self.execute_plan(plan)
        elif "goal" in kwargs:
            # Create and execute plan for goal
            goal = kwargs["goal"]
            context = kwargs.get("context", {})
            plan = self.create_action_plan(goal, context)
            if kwargs.get("execute_plan", True):
                return await self.execute_plan(plan)
            else:
                return plan
        elif "action" in kwargs:
            # Execute single action
            action = kwargs["action"]
            parameters = kwargs.get("parameters", {})
            tool_name = kwargs.get("tool_name")
            return await self.execute_action(action, parameters, tool_name)
        else:
            raise UserError(
                "Missing action specification",
                context={"allowed": ["action", "goal", "plan"]},
                suggestions=["Provide 'action', 'goal', or 'plan' in arguments"],
            )

    def register_tool(self, tool: Tool) -> None:
        """
        Register a tool for use by the Act module.

        Args:
            tool: Tool to register
        """
        self.tools[tool.name] = tool

    def register_function_as_tool(
        self,
        name: str,
        func: Callable,
        description: str,
        parameters: dict[str, Any],
        action_type: ActionType = ActionType.EXTERNAL_COMMAND,
        **kwargs,
    ) -> None:
        """
        Register a function as a tool.

        Args:
            name: Tool name
            func: Function to register
            description: Tool description
            parameters: Parameter schema
            action_type: Type of action this tool performs
            **kwargs: Additional tool properties
        """
        is_async = inspect.iscoroutinefunction(func)

        tool = Tool(
            name=name,
            description=description,
            parameters=parameters,
            function=func,
            is_async=is_async,
            action_type=action_type,
            **kwargs,
        )

        self.register_tool(tool)

    def unregister_tool(self, name: str) -> bool:
        """
        Unregister a tool.

        Args:
            name: Tool name to unregister

        Returns:
            True if tool was found and removed, False otherwise
        """
        return self.tools.pop(name, None) is not None

    async def execute_action(
        self, action: str, parameters: dict[str, Any], tool_name: str | None = None
    ) -> ActionResult:
        """
        Execute a single action.

        Args:
            action: Action to execute
            parameters: Action parameters
            tool_name: Specific tool to use (if None, auto-select)

        Returns:
            Result of action execution
        """
        config = self.get_config()
        start_time = time.time()

        # Select tool
        if tool_name:
            if tool_name not in self.tools:
                return ActionResult(
                    success=False,
                    output=None,
                    error=f"Tool '{tool_name}' not found",
                    tool_used=tool_name,
                    execution_time=0.0,
                )
            selected_tool = self.tools[tool_name]
        else:
            selected_tool = self._select_tool_for_action(action, parameters)
            if not selected_tool:
                return ActionResult(
                    success=False,
                    output=None,
                    error=f"No suitable tool found for action: {action}",
                    tool_used="none",
                    execution_time=0.0,
                )

        # Safety checks
        if config.safety_checks:
            safety_result = self._perform_safety_checks(selected_tool, parameters)
            if not safety_result["safe"]:
                return ActionResult(
                    success=False,
                    output=None,
                    error=f"Safety check failed: {safety_result['reason']}",
                    tool_used=selected_tool.name,
                    execution_time=time.time() - start_time,
                )

        # Execute with timeout
        timeout = selected_tool.timeout or config.timeout

        try:
            result = await asyncio.wait_for(selected_tool.execute(parameters), timeout=timeout)

            execution_time = time.time() - start_time

            action_result = ActionResult(
                success=True,
                output=result,
                tool_used=selected_tool.name,
                execution_time=execution_time,
                metadata={
                    "action": action,
                    "parameters": parameters,
                    "tool_type": selected_tool.action_type.value,
                },
            )

        except asyncio.TimeoutError:
            execution_time = time.time() - start_time
            action_result = ActionResult(
                success=False,
                output=None,
                error=f"Action timed out after {timeout} seconds",
                tool_used=selected_tool.name,
                execution_time=execution_time,
            )

        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(
                "Action execution failed",
                action=action,
                tool=selected_tool.name,
                error=str(e),
                error_type=type(e).__name__,
            )
            action_result = ActionResult(
                success=False,
                output=None,
                error=str(e),
                tool_used=selected_tool.name,
                execution_time=execution_time,
                metadata={"exception_type": type(e).__name__},
            )

        # Store in history
        if config.log_all_actions:
            self.action_history.append(action_result)

        return action_result

    def create_action_plan(self, goal: str, context: dict[str, Any] | None = None) -> ActionPlan:
        """
        Create a plan for achieving a goal.

        Args:
            goal: Goal to achieve
            context: Optional context information

        Returns:
            Action plan
        """
        config = self.get_config()
        context = context or {}

        # Simple heuristic-based planning
        # In practice, this would use more sophisticated planning algorithms

        steps = self._generate_plan_steps(goal, context)
        dependencies = self._analyze_dependencies(steps)
        estimated_time = sum(self._estimate_step_time(step) for step in steps)

        plan = ActionPlan(
            plan_id=f"plan_{int(time.time())}",
            goal=goal,
            steps=steps,
            dependencies=dependencies,
            estimated_time=estimated_time,
            parallel_execution=config.parallel_execution,
        )

        # Store active plan
        self.active_plans[plan.plan_id] = plan

        return plan

    async def execute_plan(self, plan: ActionPlan) -> list[ActionResult]:
        """
        Execute an action plan.

        Args:
            plan: Action plan to execute

        Returns:
            List of action results
        """
        config = self.get_config()
        results = []

        if plan.parallel_execution and config.parallel_execution:
            results = await self._execute_plan_parallel(plan)
        else:
            results = await self._execute_plan_sequential(plan)

        # Remove from active plans
        self.active_plans.pop(plan.plan_id, None)

        return results

    async def _execute_plan_sequential(self, plan: ActionPlan) -> list[ActionResult]:
        """Execute plan steps sequentially."""
        results = []
        completed_steps = set()

        while len(completed_steps) < len(plan.steps):
            # Get executable steps
            executable_steps = plan.get_executable_steps(completed_steps)

            if not executable_steps:
                # No more executable steps - check for dependency deadlock
                remaining_steps = [s for s in plan.steps if s.step_id not in completed_steps]
                if remaining_steps:
                    error_result = ActionResult(
                        success=False,
                        output=None,
                        error="Dependency deadlock - cannot execute remaining steps",
                        tool_used="plan_executor",
                        execution_time=0.0,
                        metadata={"remaining_steps": [s.step_id for s in remaining_steps]},
                    )
                    results.append(error_result)
                break

            # Execute first executable step
            step = executable_steps[0]
            result = await self.execute_action(step.action, step.parameters, step.tool_name)

            results.append(result)

            if result.success:
                completed_steps.add(step.step_id)
            else:
                # Handle retry logic
                if step.retry_count > 0:
                    step.retry_count -= 1
                    continue  # Retry this step
                else:
                    # Step failed permanently
                    break

        return results

    async def _execute_plan_parallel(self, plan: ActionPlan) -> list[ActionResult]:
        """Execute plan steps in parallel where possible."""
        config = self.get_config()
        results = []
        completed_steps = set()

        # Create semaphore for limiting concurrent executions
        semaphore = asyncio.Semaphore(config.max_concurrent_actions)

        async def execute_step_with_semaphore(step: ActionStep) -> ActionResult:
            async with semaphore:
                return await self.execute_action(step.action, step.parameters, step.tool_name)

        while len(completed_steps) < len(plan.steps):
            # Get all executable steps
            executable_steps = plan.get_executable_steps(completed_steps)

            if not executable_steps:
                break

            # Execute all executable steps in parallel
            tasks = [execute_step_with_semaphore(step) for step in executable_steps]
            step_results = await asyncio.gather(*tasks)

            # Process results
            for step, result in zip(executable_steps, step_results):
                results.append(result)

                if result.success:
                    completed_steps.add(step.step_id)
                # Note: Parallel execution doesn't currently handle retries

        return results

    async def execute_executable(self, obj: Executable, parameters: dict[str, Any]) -> ActionResult:
        """
        Execute an object that implements the Executable protocol.

        Args:
            obj: Object implementing Executable protocol
            parameters: Parameters for execution

        Returns:
            Action result
        """
        start_time = time.time()

        try:
            # Validate parameters first
            if not obj.validate_parameters(parameters):
                return ActionResult(
                    success=False,
                    output=None,
                    error="Parameter validation failed",
                    tool_used=type(obj).__name__,
                    execution_time=time.time() - start_time,
                )

            # Execute
            result = await obj.execute(parameters)

            return ActionResult(
                success=True,
                output=result,
                tool_used=type(obj).__name__,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            return ActionResult(
                success=False,
                output=None,
                error=str(e),
                tool_used=type(obj).__name__,
                execution_time=time.time() - start_time,
                metadata={"exception_type": type(e).__name__},
            )

    def _select_tool_for_action(self, action: str, parameters: dict[str, Any]) -> Tool | None:
        """Select the best tool for an action."""
        if not self.tools:
            return None

        # Simple selection based on tool name/description matching
        action_lower = action.lower()

        # First, try exact name match
        if action_lower in self.tools:
            return self.tools[action_lower]

        # Then try description matching
        best_tool = None
        best_score = 0.0

        for tool in self.tools.values():
            score = self._calculate_tool_match_score(tool, action, parameters)
            if score > best_score:
                best_score = score
                best_tool = tool

        return best_tool if best_score > 0.1 else None

    def _calculate_tool_match_score(
        self, tool: Tool, action: str, parameters: dict[str, Any]
    ) -> float:
        """Calculate how well a tool matches an action."""
        score = 0.0
        action_lower = action.lower()

        # Check name similarity
        if action_lower in tool.name.lower():
            score += 0.5

        # Check description similarity
        description_words = tool.description.lower().split()
        action_words = action_lower.split()

        common_words = set(description_words) & set(action_words)
        if common_words:
            score += len(common_words) / max(len(description_words), len(action_words))

        # Check parameter compatibility
        tool_params = set(tool.parameters.keys())
        provided_params = set(parameters.keys())

        if tool_params & provided_params:  # Has some matching parameters
            score += 0.2

        return score

    def _perform_safety_checks(self, tool: Tool, parameters: dict[str, Any]) -> dict[str, Any]:
        """Perform safety checks before tool execution."""
        # Basic safety checks

        # Check for destructive operations
        destructive_keywords = ["delete", "remove", "destroy", "format", "wipe"]
        if any(keyword in tool.name.lower() for keyword in destructive_keywords):
            # Could add confirmation requirement here
            pass

        # Check for sensitive parameters
        sensitive_keys = ["password", "secret", "key", "token"]
        for param_key in parameters.keys():
            if any(sensitive in param_key.lower() for sensitive in sensitive_keys):
                # Could add parameter sanitization here
                pass

        return {"safe": True, "reason": None}

    def _generate_plan_steps(self, goal: str, context: dict[str, Any]) -> list[ActionStep]:
        """Generate plan steps for a goal (heuristic-based)."""
        # This is a simplified implementation
        # In practice, this would use more sophisticated planning algorithms

        steps = []
        goal_lower = goal.lower()

        # Basic patterns for common goals
        if any(word in goal_lower for word in ["search", "find", "look"]):
            steps.append(
                ActionStep(
                    step_id="search_1",
                    action="search for information",
                    tool_name=self._find_tool_for_action_type(ActionType.WEB_SCRAPING),
                    parameters={"query": goal, "max_results": 10},
                )
            )

        if any(word in goal_lower for word in ["analyze", "process", "examine"]):
            steps.append(
                ActionStep(
                    step_id="analyze_1",
                    action="analyze data",
                    tool_name=self._find_tool_for_action_type(ActionType.DATA_PROCESSING),
                    parameters={"data": context.get("data", "")},
                    dependencies=["search_1"] if steps else [],
                )
            )

        if any(word in goal_lower for word in ["create", "generate", "build"]):
            steps.append(
                ActionStep(
                    step_id="create_1",
                    action="create output",
                    tool_name=self._find_tool_for_action_type(ActionType.FILE_OPERATION),
                    parameters={"content": "generated content"},
                    dependencies=[s.step_id for s in steps] if steps else [],
                )
            )

        # Default step if no specific patterns matched
        if not steps:
            steps.append(
                ActionStep(
                    step_id="generic_1",
                    action=goal,
                    tool_name=list(self.tools.keys())[0] if self.tools else "unknown",
                    parameters=context,
                )
            )

        return steps

    def _find_tool_for_action_type(self, action_type: ActionType) -> str:
        """Find a tool that handles a specific action type."""
        for tool in self.tools.values():
            if tool.action_type == action_type:
                return tool.name

        # Fallback to first available tool
        return list(self.tools.keys())[0] if self.tools else "unknown"

    def _analyze_dependencies(self, steps: list[ActionStep]) -> dict[str, list[str]]:
        """Analyze dependencies between steps."""
        dependencies = {}
        for step in steps:
            dependencies[step.step_id] = step.dependencies.copy()
        return dependencies

    def _estimate_step_time(self, step: ActionStep) -> float:
        """Estimate execution time for a step."""
        # Simple heuristic based on action type
        if step.tool_name in self.tools:
            tool = self.tools[step.tool_name]
            if tool.action_type == ActionType.API_CALL:
                return 2.0  # Network operations
            elif tool.action_type == ActionType.FILE_OPERATION:
                return 0.5  # File operations
            elif tool.action_type == ActionType.DATA_PROCESSING:
                return 5.0  # Processing operations
            elif tool.action_type == ActionType.WEB_SCRAPING:
                return 3.0  # Web scraping

        return 1.0  # Default estimate

    # Utility methods
    def get_available_tools(self) -> list[str]:
        """
        Get list of available tool names.

        Returns:
            List of tool names
        """
        return list(self.tools.keys())

    def get_tool_info(self, name: str) -> dict[str, Any] | None:
        """
        Get information about a specific tool.

        Args:
            name: Tool name

        Returns:
            Tool information dict, or None if not found
        """
        if name not in self.tools:
            return None

        tool = self.tools[name]
        return {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
            "action_type": tool.action_type.value,
            "is_async": tool.is_async,
            "timeout": tool.timeout,
            "tags": tool.tags,
        }

    def get_tools_by_type(self, action_type: ActionType) -> list[str]:
        """
        Get tools that handle a specific action type.

        Args:
            action_type: Type of action

        Returns:
            List of tool names
        """
        return [name for name, tool in self.tools.items() if tool.action_type == action_type]

    def get_execution_statistics(self) -> dict[str, Any]:
        """Get statistics about action executions."""
        if not self.action_history:
            return {
                "total_actions": 0,
                "success_rate": 0.0,
                "average_execution_time": 0.0,
                "most_used_tools": [],
                "action_types_count": {},
            }

        successful_actions = [r for r in self.action_history if r.success]

        # Tool usage statistics
        tool_usage = {}
        for result in self.action_history:
            tool_usage[result.tool_used] = tool_usage.get(result.tool_used, 0) + 1

        most_used_tools = sorted(tool_usage.items(), key=lambda x: x[1], reverse=True)[:5]

        # Action type statistics
        action_types_count = {}
        for tool_name in self.tools:
            action_type = self.tools[tool_name].action_type.value
            count = tool_usage.get(tool_name, 0)
            action_types_count[action_type] = action_types_count.get(action_type, 0) + count

        return {
            "total_actions": len(self.action_history),
            "successful_actions": len(successful_actions),
            "success_rate": len(successful_actions) / len(self.action_history),
            "average_execution_time": sum(r.execution_time for r in self.action_history)
            / len(self.action_history),
            "most_used_tools": [{"tool": tool, "count": count} for tool, count in most_used_tools],
            "action_types_count": action_types_count,
            "active_plans": len(self.active_plans),
        }

    def clear_history(self) -> None:
        """Clear action execution history."""
        self.action_history.clear()

    def get_action_history(self) -> list[ActionResult]:
        """Get copy of action execution history."""
        return self.action_history.copy()

    def cancel_plan(self, plan_id: str) -> bool:
        """
        Cancel an active action plan.

        Args:
            plan_id: Plan ID to cancel

        Returns:
            True if plan was found and cancelled, False otherwise
        """
        return self.active_plans.pop(plan_id, None) is not None


# Tool decorator for easy registration
def tool(
    name: str,
    description: str,
    parameters: dict[str, Any],
    action_type: ActionType = ActionType.EXTERNAL_COMMAND,
    **kwargs,
):
    """
    Decorator to register a function as a tool.

    Args:
        name: Tool name
        description: Tool description
        parameters: Parameter schema
        action_type: Action type
        **kwargs: Additional tool properties
    """

    def decorator(func):
        # Store tool metadata on function
        func._tool_metadata = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "action_type": action_type,
            **kwargs,
        }
        return func

    return decorator


__all__ = [
    "Act",
    "ActConfig",
    "Tool",
    "ActionResult",
    "ActionPlan",
    "ActionStep",
    "tool",  # Decorator
]
