from typing import Optional

from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class SchemaSig(Signature):
    text: str = Input(description="Text to process")
    must: str = Output(description="Required field")
    maybe: Optional[str] = Output(default=None, description="Optional field")


def test_structured_model_required_vs_optional():
    adapter = JSONAdapter(SchemaSig())
    model = adapter.get_result_model()

    # Missing required field should raise
    try:
        model()  # type: ignore[call-arg]
        raised = False
    except Exception:
        raised = True
    assert raised is True

    # Providing required only is valid; optional defaults to None
    m = model(must="ok")
    data = m.model_dump()
    assert data["must"] == "ok"
    assert "maybe" in data and data["maybe"] is None


def test_system_prompt_embeds_json_schema():
    adapter = JSONAdapter(SchemaSig())
    sys_prompt = adapter.format_system_prompt()
    # Should contain a JSON schema with object type
    assert '"type": "object"' in sys_prompt
    schema_start = sys_prompt.find("```json")
    assert schema_start != -1
    # Should contain strict guidance lines
    assert "Respond ONLY with valid JSON" in sys_prompt
    assert "Use exact field names" in sys_prompt


class NestedSig(Signature):
    text: str = Input(description="text")
    items: list[dict[str, int]] = Output(description="list of object with int values")
    mapping: dict[str, float] = Output(description="map of float values")


def test_json_schema_nested_types():
    adapter = JSONAdapter(NestedSig())
    schema = adapter.get_json_schema()

    props = schema["properties"]
    assert props["items"]["type"] == "array"
    assert props["items"]["items"]["type"] == "object"
    assert props["items"]["items"]["additionalProperties"]["type"] == "integer"

    assert props["mapping"]["type"] == "object"
    assert props["mapping"]["additionalProperties"]["type"] == "number"

    # Validate parse_result can handle valid nested JSON
    result = {
        "items": [{"a": 1, "b": 2}],
        "mapping": {"x": 1.5},
    }
    pred = adapter.parse_result(result, agent_result=None)
    assert pred.success is True
    assert isinstance(pred.metadata.get("parse_time_ms"), int)


class OptionalOnlySig(Signature):
    text: str = Input(description="text")
    # Optional without default should be treated as not required
    maybe: Optional[str] = Output(description="maybe present")


def test_optional_without_default_not_required_in_model():
    adapter = JSONAdapter(OptionalOnlySig())
    model = adapter.get_result_model()
    # Should be able to instantiate without providing 'maybe'
    m = model()
    data = m.model_dump()
    assert "maybe" in data and data["maybe"] is None


class StrictExtraKeySig(Signature):
    text: str = Input(description="text")
    must: str = Output(description="must")


def test_strict_json_rejects_unknown_keys():
    adapter = JSONAdapter(StrictExtraKeySig(), json_format_strict=True)
    result = {"must": "ok", "extra": "nope"}
    pred = adapter.parse_result(result, agent_result=None)
    assert pred.success is False
    assert "Unexpected keys" in (pred.error or "")
    assert pred.metadata.get("expected_keys") == ["must"]
    assert "extra" in pred.metadata.get("received_keys", [])


def test_non_strict_json_drops_unknown_keys():
    adapter = JSONAdapter(StrictExtraKeySig(), json_format_strict=False)
    result = {"must": "ok", "extra": "nope"}
    pred = adapter.parse_result(result, agent_result=None)
    assert pred.success is True
    assert pred.outputs == {"must": "ok"}


class UnionSig(Signature):
    text: str = Input(description="text")
    value: int | str = Output(description="either int or str")
    maybe_num: Optional[int] = Output(description="optional number")


def test_json_schema_unions_and_optional_required_list():
    adapter = JSONAdapter(UnionSig())
    schema = adapter.get_json_schema()
    props = schema["properties"]
    assert "anyOf" in props["value"]
    assert "required" in schema and "maybe_num" not in schema["required"]


class CoercionSig(Signature):
    text: str = Input(description="text")
    count: int = Output(description="count")


def test_json_coercion_toggle():
    # Strict by default: stringified number should fail
    adapter_strict = JSONAdapter(CoercionSig())
    pred = adapter_strict.parse_result({"count": "42"}, agent_result=None)
    assert pred.success is False

    # With coercion on: accept stringified numeric
    adapter_coerce = JSONAdapter(CoercionSig(), coerce_outputs=True)
    pred2 = adapter_coerce.parse_result({"count": "42"}, agent_result=None)
    assert pred2.success is True
    assert pred2.outputs["count"] == 42
