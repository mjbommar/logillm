from __future__ import annotations

"""
Tool adapter types and helpers for ReAct/planning workflows.

Features:
- Tool: wrap a callable (function or callable object) with a JSON-like
  argument schema derived from type annotations and/or Pydantic models.
- ToolCalls: minimal container for recording tool invocations.
- convert_input_schema_to_tool_args: convert a Pydantic model schema into
  an argument map suitable for prompting and tool-calling instructions.

Designed to work with pydantic-ai tools: use `to_pydantic_tool()` to obtain
an executable Tool instance that can be passed to providers.
"""

import inspect
from typing import Any, Callable, get_args, get_origin

from pydantic import BaseModel, Field
from pydantic_ai.tools import Tool as PydanticTool


def _is_optional(py_type: Any) -> bool:
    origin = get_origin(py_type)
    if origin is None:
        return False
    # typing.Optional[T] == Union[T, NoneType]; PEP604 unions supported
    args = [a for a in get_args(py_type)]
    return any(a is type(None) for a in args)


def _strip_optional(py_type: Any) -> Any:
    origin = get_origin(py_type)
    if origin is None:
        return py_type
    args = [a for a in get_args(py_type) if a is not type(None)]  # noqa: E721
    if not args:
        return py_type
    if len(args) == 1:
        return args[0]
    # Keep union of non-None
    try:
        from typing import Union as _Union  # pyright: ignore[reportUnusedImport]

        return _Union[tuple(args)]  # type: ignore[index]
    except Exception:
        return args[0]


def _builtin_schema(py: Any) -> dict[str, Any]:
    if py is str:
        return {"type": "string"}
    if py is int:
        return {"type": "integer"}
    if py is float:
        return {"type": "number"}
    if py is bool:
        return {"type": "boolean"}
    if py is dict:
        return {"type": "object"}
    if py is list:
        return {"type": "array", "items": {"type": "string"}}
    # Fallback – stringify unknown types
    name = getattr(py, "__name__", str(py))
    return {"type": "string", "x-original-type": name}


def _dereference_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Flatten $defs/$ref in a minimal, non-recursive way.

    For Pydantic v2 JSON Schema, copy referenced definitions inline
    to make prompt-friendly arg specs without $defs noise.
    """
    if not isinstance(schema, dict):
        return schema  # type: ignore[return-value]

    defs = schema.get("$defs") or schema.get("definitions") or {}

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref: str = node["$ref"]
                key = ref.rsplit("/", 1)[-1]
                target = defs.get(key)
                if isinstance(target, dict):
                    return resolve(target)
                return {"type": "string"}
            # Recurse through properties/items/anyOf/oneOf
            out = {}
            for k, v in node.items():
                if k in ("$defs", "definitions"):
                    continue
                if k in ("properties", "patternProperties") and isinstance(v, dict):
                    out[k] = {pk: resolve(pv) for pk, pv in v.items()}
                elif k in ("items",):
                    out[k] = resolve(v)
                elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
                    out[k] = [resolve(i) for i in v]
                else:
                    out[k] = resolve(v)
            return out
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    # If root is an object with properties, keep structure; otherwise resolve node
    root = {k: v for k, v in schema.items() if k not in ("$defs", "definitions")}
    return resolve(root)


def _schema_for_type(py_type: Any) -> dict[str, Any]:
    # Handle Optional / Union with None
    if _is_optional(py_type):
        base = _strip_optional(py_type)
        return {"anyOf": [_schema_for_type(base), {"type": "null"}]}

    origin = get_origin(py_type)
    args = list(get_args(py_type))

    # Containers
    if origin in (list, tuple):
        elem = args[0] if args else str
        return {"type": "array", "items": _schema_for_type(elem)}
    if origin is dict:
        val = args[1] if len(args) > 1 else str
        return {"type": "object", "additionalProperties": _schema_for_type(val)}

    # Pydantic models
    try:
        if isinstance(py_type, type) and issubclass(py_type, BaseModel):
            raw = py_type.model_json_schema()
            flat = _dereference_defs(raw)
            # Ensure top-level is an object with properties
            if flat.get("type") == "object" and "properties" in flat:
                return flat
            # else wrap as object
            return {"type": "object", **{k: v for k, v in flat.items() if k != "type"}}
    except Exception:
        pass

    # Builtins or unknown
    return _builtin_schema(py_type)


def convert_input_schema_to_tool_args(model: type[BaseModel]) -> dict[str, Any]:
    """Convert a Pydantic model class into function-arg style schema map.

    Returns a dict mapping parameter name -> JSON-schema-like spec.
    """
    schema = model.model_json_schema()
    schema = _dereference_defs(schema)
    props = schema.get("properties") or {}
    # Return properties as-is (already flattened)
    return dict(props)


class Tool:
    """A lightweight, prompt-friendly tool wrapper.

    - Introspects Python callables to produce parameter schemas for ReAct planning.
    - Provides `to_pydantic_tool()` to produce an executable tool for providers.
    """

    def __init__(
        self,
        obj: Callable | None = None,
        *,
        name: str | None = None,
        desc: str | None = None,
        args: dict[str, Any] | None = None,
        func: Callable | None = None,
    ) -> None:
        if obj is None and func is None:
            raise ValueError("Tool requires a callable or func=")
        self._obj = obj or func
        self.name = name or self._derive_name(self._obj)
        self.desc = desc or self._derive_desc(self._obj)
        self.args = args or self._derive_args(self._obj)
        self.func = self._unwrap_callable(self._obj)

    @staticmethod
    def _unwrap_callable(obj: Callable | Any) -> Callable:
        if callable(obj):
            return obj  # type: ignore[return-value]
        raise TypeError("Provided object is not callable")

    @staticmethod
    def _derive_name(obj: Any) -> str:
        n = getattr(obj, "__name__", None)
        if n:
            return n
        # Callable object – use class name
        return obj.__class__.__name__

    @staticmethod
    def _derive_desc(obj: Any) -> str:
        doc = inspect.getdoc(obj) or inspect.getdoc(getattr(obj, "__call__", None)) or ""
        # Prefer the first sentence
        try:
            return doc.split("\n\n")[0].strip()
        except Exception:
            return doc.strip()

    @staticmethod
    def _derive_args(obj: Any) -> dict[str, Any]:
        # Evaluate type hints robustly, even with from __future__ import annotations
        try:
            from typing import get_type_hints as _get_type_hints

            # For callable instances, introspect __call__
            target = (
                obj.__call__
                if hasattr(obj, "__call__")
                and not inspect.isfunction(obj)
                and not inspect.ismethod(obj)
                else obj
            )
            hints = _get_type_hints(target)
        except Exception:
            hints = {}

        sig = inspect.signature(obj)
        args_schema: dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            # Prefer resolved type hints; fall back to raw annotation, else str
            annotation = hints.get(
                name, param.annotation if param.annotation is not inspect._empty else str
            )
            default = None if param.default is inspect._empty else param.default

            # Support Pydantic models directly
            if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                spec = _schema_for_type(annotation)
            else:
                spec = _schema_for_type(annotation)

            if default is not None:
                spec = {**spec, "default": default}
            args_schema[name] = spec
        return args_schema

    def to_pydantic_tool(self) -> PydanticTool:
        """Return a pydantic-ai Tool for execution."""
        return PydanticTool(self.func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover (thin wrapper)
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Tool(name={self.name!r}, args={list(self.args.keys())})"


class ToolCalls(BaseModel):
    """A minimal container for tracking tool invocations in ReAct flows."""

    calls: list[dict[str, Any]] = Field(default_factory=list)

    def add(self, name: str, args: dict[str, Any], result: Any | None = None) -> None:
        self.calls.append({"name": name, "args": args, "result": result})


__all__ = [
    "Tool",
    "ToolCalls",
    "convert_input_schema_to_tool_args",
]
