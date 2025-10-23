"""
ReAct: Iterative reasoning-and-acting with tools (DX-focused parity with DSPy).

Plain-English description:
- Provide a signature and a set of tools (callables or Tool wrappers).
- The model plans iteratively: next_thought, next_tool_name, next_tool_args (JSON).
- The selected tool is executed; the observation is appended to the trajectory.
- The loop continues until the model selects the special `finish` tool or max_iters.
- Finally, a fallback extraction step converts trajectory into the signature outputs.

DX goals:
- Accept callables or our Tool adapter type; auto-introspect name/args/desc.
- Keep signatures and Predict/CoT plumbing simple and explicit.
- Provide a compact API with sensible defaults and clear observability.
"""

from __future__ import annotations

from typing import Any, Callable, cast

from .adapters.chat import ChatAdapter
from .adapters.types.tool import Tool as ToolAdapter
from .cot import ChainOfThought
from .predict import Predict
from .signatures import DynamicSignature, Signature, create_signature, signature_to_string
from .signatures import create_signature as _create_signature
from .signatures.base import Signature as SignatureBase


def _ensure_dynamic(
    sig_like: str | DynamicSignature | Signature | type[Signature],
) -> DynamicSignature:
    if isinstance(sig_like, DynamicSignature):
        return sig_like
    if isinstance(sig_like, str):
        return create_signature(sig_like)
    if isinstance(sig_like, type) and issubclass(sig_like, SignatureBase):
        return create_signature(signature_to_string(sig_like()))
    if isinstance(sig_like, SignatureBase):
        return create_signature(signature_to_string(sig_like))
    # Fallback for safety
    return create_signature("input: str -> output: str")


def _make_react_signature(
    base: DynamicSignature, tool_names: list[str], tool_catalog: str
) -> DynamicSignature:
    """Create a planning signature guiding iterative tool selection.

    Includes prior trajectory and strongly nudges JSON for next_tool_args.
    """
    inputs_part = ", ".join(list(base.get_input_fields().keys()) + ["trajectory: str"])
    outputs_part = "next_thought: str, next_tool_name: str, next_tool_args: dict"
    sig = create_signature(f"{inputs_part} -> {outputs_part}")
    # Instructions include catalog and JSON reminder.
    tool_list = ", ".join(f"`{n}`" for n in tool_names)
    extra = []
    if base.instructions:
        extra.append(base.instructions)
    extra.extend(
        [
            "You are an Agent. Given the inputs and the running trajectory, decide the next step.",
            "You may think, pick a tool from the allowed list, and pass JSON arguments.",
            f"Allowed tools: {tool_list} and the special tool `finish`.",
            "When writing next_tool_args, the value MUST be a JSON object with the exact keys required by that tool.",
            "Trajectory format shows prior thoughts, tool calls, and observations.",
            "Here are the available tools and their argument schemas:\n" + tool_catalog,
        ]
    )
    sig.instructions = "\n".join(extra)
    return sig


class ReAct:
    """
    ReAct(signature, tools, provider=None, max_iters=10)

    Iterative ReAct loop that selects and executes tools until `finish`,
    then extracts the final outputs using a Chain-of-Thought fallback.
    """

    def __init__(
        self,
        signature: str | DynamicSignature | Signature | type[Signature] | None = None,
        tools: list[Callable[..., Any] | ToolAdapter] | None = None,
        *,
        provider: Any = None,
        max_iters: int = 10,
    ) -> None:
        self._provider = provider
        self._max_iters = int(max_iters) if max_iters and max_iters > 0 else 10
        # Legacy mode: backward-compat API when signature/tools not provided
        self._legacy_mode = signature is None and tools is None
        self._legacy_tools: dict[str, dict[str, Any]] = {}

        if self._legacy_mode:
            # Legacy one-shot planner signature
            sig = create_signature(
                "action: str, available_tools: list[dict], parameters: dict -> "
                "tool_selected: str, tool_parameters: dict, expected_result: str",
                instructions=(
                    "You are an expert planner. Choose the best tool for the action, "
                    "fill in tool_parameters with the minimal inputs required, and describe the expected_result."
                ),
            )
            self._legacy_planner = Predict(sig, provider=provider)
            # No extractor in legacy mode
            self._planner = None  # type: ignore[assignment]
            self._extract = None  # type: ignore[assignment]
            self._base_sig = _ensure_dynamic("question: str -> answer: str")
            self._tool_map = {}
            return

        # Iterative mode
        self._base_sig = _ensure_dynamic(signature)  # type: ignore[arg-type]
        # Normalize tools to ToolAdapter
        _tools_list = list(tools or [])
        _tools: list[ToolAdapter] = []
        for t in _tools_list:
            if isinstance(t, ToolAdapter):
                _tools.append(t)
            else:
                _tools.append(ToolAdapter(t))
        # Inject a special finish tool
        _tools.append(
            ToolAdapter(
                func=lambda: "Completed.",
                name="finish",
                desc="Marks the task complete once enough information has been gathered.",
                args={},
            )
        )
        # Catalog + names for instruction clarity
        self._tool_map: dict[str, ToolAdapter] = {t.name: t for t in _tools}
        catalog_lines = []
        for idx, t in enumerate(_tools, 1):
            catalog_lines.append(f"({idx}) name={t.name} — {t.desc} — args={list(t.args.keys())}")
        tool_catalog = "\n".join(catalog_lines)
        tool_names = list(self._tool_map.keys())

        # Build planner and extractor
        react_sig = _make_react_signature(self._base_sig, tool_names, tool_catalog)
        self._planner = Predict(react_sig, provider=provider, adapter_format=None, temperature=0.0)

        # Fallback extractor uses the original signature + trajectory as input
        fallback = _ensure_dynamic(self._base_sig)
        fallback.add_input_field(
            "trajectory", str, description="ReAct trajectory so far", required=False, default=""
        )
        self._extract = ChainOfThought(fallback, provider=provider)

    def _format_trajectory(self, traj: dict[str, Any]) -> str:
        if not traj:
            return ""
        # Try adapter-based formatting: build a temporary signature whose inputs
        # are exactly the trajectory keys in order, then let ChatAdapter format it.
        try:
            keys = [k for k in traj.keys()]
            # Create a dynamic signature string like: "k1: str, k2: str -> x: str"
            inputs_part = ", ".join(f"{k}: str" for k in keys)
            sig_text = f"{inputs_part} -> x: str" if inputs_part else "() -> x: str"
            dyn = _create_signature(sig_text)
            adapter = ChatAdapter(dyn)
            return adapter.format_user_prompt({k: str(traj[k]) for k in keys})
        except Exception:
            # Fallback to simple human-readable formatting
            parts = []
            i = 0
            while f"thought_{i}" in traj:
                parts.append(f"THOUGHT {i}: {traj.get(f'thought_{i}', '')}")
                parts.append(f"TOOL {i}: {traj.get(f'tool_name_{i}', '')}")
                parts.append(f"ARGS  {i}: {traj.get(f'tool_args_{i}', {})}")
                parts.append(f"OBS   {i}: {traj.get(f'observation_{i}', '')}")
                i += 1
            return "\n".join(parts)

    def _truncate(self, traj: dict[str, Any]) -> dict[str, Any]:
        # Drop the oldest call (4 keys) when very long; keep at most last 5 steps
        i = 0
        while f"thought_{i + 5}" in traj:
            # Remove the ith bundle
            for key in (f"thought_{i}", f"tool_name_{i}", f"tool_args_{i}", f"observation_{i}"):
                traj.pop(key, None)
            i += 1
        return traj

    def _validate_and_prepare_args(
        self, tool: ToolAdapter, provided: dict[str, Any]
    ) -> tuple[dict[str, Any], list[str]]:
        """Best-effort argument validation/coercion against ToolAdapter.args.

        - Ensures required params without defaults are present.
        - Fills defaults when available.
        - Coerces simple builtin types where possible (str/int/float/bool).
        - Rejects unexpected params.
        Returns (parsed_args, error_messages).
        """
        spec = dict(tool.args or {})
        errors: list[str] = []

        # Unknown/extra params check (no kwargs support in this adapter)
        for k in provided.keys():
            if k not in spec:
                errors.append(f"Unexpected argument: {k}")

        def coerce_simple(expected: str | None, val: Any) -> Any:
            t = (expected or "").lower()
            try:
                if t == "string":
                    return str(val)
                if t == "integer":
                    return int(val)
                if t == "number":
                    return float(val)
                if t == "boolean":
                    if isinstance(val, bool):
                        return val
                    if isinstance(val, str):
                        return val.strip().lower() in ("true", "1", "yes", "on")
                    return bool(val)
            except Exception:
                pass
            return val

        parsed: dict[str, Any] = {}
        for name, s in spec.items():
            expected_type = None
            if isinstance(s, dict):
                expected_type = s.get("type")
            if name in provided:
                parsed[name] = coerce_simple(expected_type, provided[name])
            else:
                # If default present, use it; otherwise it's required
                default = s.get("default") if isinstance(s, dict) else None
                if default is not None:
                    parsed[name] = default
                else:
                    errors.append(f"Missing required argument: {name}")

        return parsed, errors

    async def __call__(self, /, **inputs: Any) -> Any:
        if self._legacy_mode:
            # One-shot legacy path
            tool_list = [
                {"name": n, "description": info["description"]}
                for n, info in self._legacy_tools.items()
            ]
            params = {k: v for k, v in inputs.items() if k not in ("action",)}
            pred = await self._legacy_planner(
                action=inputs.get("action", ""), available_tools=tool_list, parameters=params
            )
            tool_name = str(pred.get_output("tool_selected", ""))
            tool_args = pred.get_output("tool_parameters", {}) or {}
            if tool_name not in self._legacy_tools:
                return {
                    "success": False,
                    "error": f"Unknown tool: {tool_name}",
                    "tool_candidates": list(self._legacy_tools.keys()),
                }
            fn = self._legacy_tools[tool_name]["function"]
            try:
                res = fn(**tool_args)
            except Exception as e:  # noqa: BLE001
                return {
                    "success": False,
                    "error": str(e),
                    "tool_used": tool_name,
                    "parameters": tool_args,
                }
            return {
                "success": True,
                "tool_used": tool_name,
                "parameters": tool_args,
                "result": res,
                "expected_result": pred.get_output("expected_result", ""),
            }

        # Iterative loop
        trajectory: dict[str, Any] = {}
        for step in range(self._max_iters):
            # Plan next action with basic truncation retries
            attempt = 0
            while True:
                try:
                    pred = await self._planner(
                        **inputs, trajectory=self._format_trajectory(trajectory)
                    )
                    break
                except Exception:
                    # Attempt to truncate trajectory and retry a few times
                    attempt += 1
                    if attempt >= 3:
                        pred = None  # type: ignore[assignment]
                        break
                    trajectory = self._truncate(trajectory)
            if pred is None:  # type: ignore[truthy-bool]
                break

            next_thought = cast(str, pred.get_output("next_thought", "").strip())
            next_name = cast(str, pred.get_output("next_tool_name", "").strip())
            next_args = cast(dict[str, Any], pred.get_output("next_tool_args", {}) or {})

            trajectory[f"thought_{step}"] = next_thought
            trajectory[f"tool_name_{step}"] = next_name
            trajectory[f"tool_args_{step}"] = next_args

            if next_name not in self._tool_map:
                trajectory[f"observation_{step}"] = f"Unknown tool: {next_name}"
                break
            if next_name == "finish":
                trajectory[f"observation_{step}"] = "Finished."
                break

            tool = self._tool_map[next_name]
            # Validate/prepare args
            parsed_args, arg_errors = self._validate_and_prepare_args(tool, next_args or {})
            if arg_errors:
                trajectory[f"observation_{step}"] = "; ".join(
                    [f"Argument error: {m}" for m in arg_errors]
                )
            else:
                try:
                    fn = tool.func  # underlying callable
                    if callable(fn):
                        res = fn(**parsed_args)
                        # Simple async support if user provided coroutine function
                        if hasattr(res, "__await__"):
                            res = await res  # type: ignore[func-returns-value]
                    else:
                        res = f"Tool {next_name} is not callable."
                    trajectory[f"observation_{step}"] = res
                except Exception as e:  # noqa: BLE001
                    trajectory[f"observation_{step}"] = f"Execution error: {e}"

            trajectory = self._truncate(trajectory)

        # Extract final outputs using fallback extractor
        final = await self._extract(**inputs, trajectory=self._format_trajectory(trajectory))
        # Attach trajectory for observability
        final.metadata = final.metadata or {}
        final.metadata["react_trajectory"] = dict(trajectory)
        return final

    # Backward-compat sugar for older usage where no signature/tools were passed
    @classmethod
    def from_tools(
        cls,
        tools: list[Callable[..., Any] | ToolAdapter],
        *,
        provider: Any = None,
        max_iters: int = 10,
    ) -> ReAct:
        # Minimal signature that extracts a single "answer" from a question
        base = create_signature("question: str -> answer: str")
        return cls(base, tools, provider=provider, max_iters=max_iters)

    # Backward-compat: legacy registration API
    def register_tool(self, name: str, func: Callable[..., Any], description: str) -> None:
        if not self._legacy_mode:
            raise RuntimeError("register_tool is only available in legacy ReAct mode")
        self._legacy_tools[name] = {"function": func, "description": description}
