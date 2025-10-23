from pathlib import Path

from logillm.core.predict import Predict
from logillm.core.serialization import load_program, save_program
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.tools_resolver import register_tool, unregister_tool


class Echo(Signature):
    text: str = Input()
    out: str = Output()


def _make_dummy_tool():
    # A trivial callable with a name
    def helper(name: str = ""):
        return f"hi {name}".strip()

    helper.__name__ = "dummy_helper"
    return helper


def test_tools_resolver_roundtrip(tmp_path: Path) -> None:
    # Register a factory that creates our tool
    register_tool("dummy_helper", _make_dummy_tool)
    try:
        p = Predict(Echo, tools=[_make_dummy_tool()])
        out_path = tmp_path / "prog.json"
        save_program(p, out_path)
        loaded = load_program(out_path)

        # Ensure tools were reconstructed
        tools = getattr(loaded, "_tools", [])
        assert tools and hasattr(tools[0], "__name__") and tools[0].__name__ == "dummy_helper"
    finally:
        unregister_tool("dummy_helper")


def dotted_tool() -> str:
    # Simple dotted-path-resolvable callable
    return "ok"


def test_dotted_tool_resolution(tmp_path: Path) -> None:
    # No registry registration: rely on dotted path
    p = Predict(Echo, tools=[dotted_tool])
    out_path = tmp_path / "prog_dotted.json"
    save_program(p, out_path)
    loaded = load_program(out_path)
    tools = getattr(loaded, "_tools", [])
    assert tools and callable(tools[0])
    # Ensure we got the same callable by name
    assert tools[0].__name__ == "dotted_tool"
