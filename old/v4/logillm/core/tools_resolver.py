"""
Tools Resolver

Minimal registry for (de)serializing tool references.

Features:
- Register factories by simple name.
- Resolve by name or dotted-path (module.attr). For dotted paths, the attr is
  imported and returned directly if it looks like a tool callable; if the attr
  is a 0-arg factory, it is invoked and its result returned.

Usage:
- register_tool("search", lambda: make_search_tool())
- resolve_tools(["search"]) -> [tool_instance]
- resolve_tool_specs([{"dotted": "mylib.tools.search"}])
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

_TOOL_REGISTRY: dict[str, Callable[[], Any]] = {}


def register_tool(name: str, factory: Callable[[], Any]) -> None:
    _TOOL_REGISTRY[name] = factory


def unregister_tool(name: str) -> None:
    _TOOL_REGISTRY.pop(name, None)


def resolve_tool(name: str) -> Any | None:
    fn = _TOOL_REGISTRY.get(name)
    return fn() if fn else None


def resolve_tools(names: list[str]) -> list[Any]:
    tools: list[Any] = []
    for n in names:
        t = resolve_tool(n)
        if t is not None:
            tools.append(t)
    return tools


def resolve_dotted(path: str) -> Any | None:
    """Resolve a dotted path to an object; call if it's a 0-arg factory.

    Examples:
    - "mymod.make_calculator" -> make_calculator() result if callable and 0-arg
    - "mymod.tool_fn" -> tool_fn if callable
    """
    if not path or "." not in path:
        return None
    mod_name, attr = path.rsplit(".", 1)
    try:
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, attr)
        # Return the object directly. For callables, upstream will decide whether
        # to call or register them as tools.
        return obj
    except Exception:
        return None


def resolve_tool_specs(specs: list[dict[str, Any]]) -> list[Any]:
    """Resolve a list of tool specs of shape {name?, dotted?}.

    Tries registry by name first, then dotted-path import.
    """
    tools: list[Any] = []
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        name = spec.get("name")
        dotted = spec.get("dotted")
        obj = None
        if name:
            obj = resolve_tool(str(name))
        if obj is None and dotted:
            obj = resolve_dotted(str(dotted))
        if obj is not None:
            tools.append(obj)
    return tools


__all__ = [
    "register_tool",
    "unregister_tool",
    "resolve_tool",
    "resolve_tools",
    "resolve_dotted",
    "resolve_tool_specs",
]
