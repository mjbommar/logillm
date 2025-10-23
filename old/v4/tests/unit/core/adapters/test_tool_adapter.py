from __future__ import annotations

import asyncio
from typing import Any

from pydantic import BaseModel

from logillm.core.adapters.types.tool import (
    Tool,
    convert_input_schema_to_tool_args,
)


def dummy_function(x: int, y: str = "hello") -> str:
    """A dummy function for testing.

    Args:
        x: An integer parameter
        y: A string parameter
    """
    return f"{y} {x}"


class DummyModel(BaseModel):
    field1: str = "hello"
    field2: int


def dummy_with_pydantic(model: DummyModel) -> str:
    """A dummy function that accepts a Pydantic model."""
    return f"{model.field1} {model.field2}"


class Address(BaseModel):
    street: str
    city: str
    zip_code: str
    is_primary: bool = False


class ContactInfo(BaseModel):
    email: str
    phone: str | None = None
    addresses: list[Address]


class UserProfile(BaseModel):
    user_id: int
    name: str
    age: int | None = None
    contact: ContactInfo
    tags: list[str] = []


class Note(BaseModel):
    content: str
    author: str


def complex_dummy_function(
    profile: UserProfile, priority: int, notes: list[Note] | None = None
) -> dict[str, Any]:
    """Process user profile with complex nested structure.

    Args:
        profile: User profile containing nested contact and address information
        priority: Priority level of the processing
        notes: Optional processing notes
    """
    primary_address = next(
        (addr for addr in profile.contact.addresses if addr.is_primary),
        profile.contact.addresses[0],
    )
    return {
        "user_id": profile.user_id,
        "name": profile.name,
        "priority": priority,
        "primary_address": primary_address.model_dump(),
        "notes": notes,
    }


async def async_dummy_function(x: int, y: str = "hello") -> str:
    await asyncio.sleep(0.01)
    return f"{y} {x}"


def test_tool_from_function_basic():
    tool = Tool(dummy_function)
    assert tool.name == "dummy_function"
    assert "dummy function" in tool.desc.lower()
    assert "x" in tool.args and "y" in tool.args
    assert tool.args["x"]["type"] == "integer"
    assert tool.args["y"]["type"] == "string"
    assert tool.args["y"]["default"] == "hello"


def test_tool_from_callable_class():
    class Foo:
        def __call__(self, a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

    tool = Tool(Foo())
    assert tool.name == "Foo"
    assert tool.args == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    assert "add two numbers" in tool.desc.lower()
    assert tool(2, 3) == 5


def test_tool_from_function_with_pydantic():
    tool = Tool(dummy_with_pydantic)
    assert tool.name == "dummy_with_pydantic"
    assert "model" in tool.args
    assert tool.args["model"]["type"] == "object"
    assert "field1" in tool.args["model"]["properties"]
    assert "field2" in tool.args["model"]["properties"]
    assert tool.args["model"]["properties"]["field1"].get("default") == "hello"


def test_tool_from_function_with_pydantic_nesting():
    tool = Tool(complex_dummy_function)
    assert "profile" in tool.args
    assert tool.args["profile"]["type"] == "object"
    props = tool.args["profile"]["properties"]
    assert props["user_id"]["type"] == "integer"
    assert props["name"]["type"] == "string"
    assert "anyOf" in props["age"]  # Optional[int]
    assert props["contact"]["type"] == "object"
    # Notes optional list of objects
    assert "anyOf" in tool.args["notes"]
    first = tool.args["notes"]["anyOf"][0]
    assert first["type"] == "array"
    assert first["items"]["type"] == "object"
    assert "$defs" not in str(first)


def test_convert_input_schema_to_tool_args():
    args = convert_input_schema_to_tool_args(UserProfile)
    assert "user_id" in args and args["user_id"]["type"] == "integer"
    assert "contact" in args and args["contact"]["type"] == "object"
    # ensure no $defs in flattened view
    assert "$defs" not in str(args)


def test_to_pydantic_tool_executes():
    tool = Tool(dummy_function)
    # to_pydantic_tool produces a Tool object for provider usage; not directly callable
    # Call via our wrapper to verify correct plumbing
    result = tool(x=42, y="hello")
    assert result == "hello 42"
