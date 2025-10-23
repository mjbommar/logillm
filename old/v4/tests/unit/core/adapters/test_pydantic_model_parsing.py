"""Test that ChatAdapter correctly handles pydantic BaseModel results.

This test ensures that the critical bug where BaseModel instances from
pydantic-ai were incorrectly parsed is fixed.
"""

import pytest
from pydantic import BaseModel

from logillm.core.adapters.chat import ChatAdapter
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class SimpleSignature(Signature):
    """Simple test signature."""

    name: str = Input(description="User name")
    greeting: str = Output(description="Generated greeting")


class GreetingModel(BaseModel):
    """Model that pydantic-ai would return."""

    greeting: str


@pytest.mark.unit
def test_chat_adapter_parses_basemodel_correctly():
    """Test that ChatAdapter correctly parses BaseModel instances.

    This was the critical bug from user feedback - when pydantic-ai returns
    a BaseModel instance, ChatAdapter must call .model_dump() on it and
    extract the fields correctly.
    """
    sig = SimpleSignature()
    adapter = ChatAdapter(sig)

    # Simulate what pydantic-ai returns: a BaseModel instance
    result = GreetingModel(greeting="Hello, Alice!")

    # Parse the result
    prediction = adapter.parse_result(result, agent_result=None)

    # This should succeed!
    assert prediction.success is True
    assert prediction.outputs == {"greeting": "Hello, Alice!"}
    assert prediction.error is None


@pytest.mark.unit
def test_chat_adapter_handles_dict_result():
    """Test that dict results still work correctly."""
    sig = SimpleSignature()
    adapter = ChatAdapter(sig)

    # Test with dict result
    result = {"greeting": "Hello from dict!"}

    prediction = adapter.parse_result(result, agent_result=None)

    assert prediction.success is True
    assert prediction.outputs == {"greeting": "Hello from dict!"}


@pytest.mark.unit
def test_chat_adapter_handles_string_result():
    """Test that string results still work correctly."""
    sig = SimpleSignature()
    adapter = ChatAdapter(sig)

    # Test with string result (conversational)
    result = "Hello from string!"

    prediction = adapter.parse_result(result, agent_result=None)

    assert prediction.success is True
    # For single output field, string gets mapped to that field
    assert prediction.outputs == {"greeting": "Hello from string!"}


@pytest.mark.unit
def test_chat_adapter_validates_basemodel_outputs():
    """Test that validation still works with BaseModel results."""
    sig = SimpleSignature()
    adapter = ChatAdapter(sig, should_validate_outputs=True)

    # Create a model with wrong field name
    class WrongModel(BaseModel):
        message: str  # Wrong field name

    result = WrongModel(message="Hello!")

    prediction = adapter.parse_result(result, agent_result=None)

    # Should fail validation
    assert prediction.success is False
    assert "greeting" in prediction.error  # Should mention missing field


@pytest.mark.unit
def test_chat_adapter_no_validation_allows_extra_fields():
    """Test that with validation off, extra fields are preserved."""
    sig = SimpleSignature()
    adapter = ChatAdapter(sig, should_validate_outputs=False)

    # Model with extra fields
    class ExtendedModel(BaseModel):
        greeting: str
        extra_field: str

    result = ExtendedModel(greeting="Hello!", extra_field="Extra data")

    prediction = adapter.parse_result(result, agent_result=None)

    assert prediction.success is True
    assert prediction.outputs == {
        "greeting": "Hello!",
        "extra_field": "Extra data"
    }