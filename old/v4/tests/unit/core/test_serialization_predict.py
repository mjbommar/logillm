import json
from pathlib import Path

from logillm.core.predict import Predict
from logillm.core.serialization import load_program, save_program
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat, StructuredOutputMode


class Classify(Signature):
    text: str = Input(description="Input text")
    category: str = Output(description="Predicted category")


def test_predict_serialize_roundtrip_tmp(tmp_path: Path) -> None:
    p = Predict(
        Classify,
        model="gpt-4o-mini",
        adapter_format=AdapterFormat.JSON,
        output_mode=StructuredOutputMode.TOOL,
        system_prompt="You are a classifier.",
        temperature=0.1,
        max_tokens=64,
        seed=123,
        cache=True,
    )

    out_path = tmp_path / "prog.json"
    save_program(p, out_path)
    assert out_path.exists()

    # Inspect raw JSON for key fields
    raw = json.loads(out_path.read_text())
    assert raw["program_type"] == "Predict"
    assert raw["signature"]["class_name"] in ("Classify", "ClassifySignature", "Signature")
    assert raw["adapter"]["format"] == AdapterFormat.JSON.value
    assert raw["output_mode"] == StructuredOutputMode.TOOL.value
    assert raw["generation_params"]["temperature"] == 0.1
    assert raw["generation_params"]["max_tokens"] == 64
    assert raw["model_override"] == "gpt-4o-mini"

    # Load and compare important attributes
    loaded = load_program(out_path)
    assert isinstance(loaded, Predict)

    # Signature fields should be present
    sig = loaded.signature
    if isinstance(sig, type):
        sig_inst = sig()
    else:
        sig_inst = sig
    inputs = sig_inst.get_input_fields()
    outputs = sig_inst.get_output_fields()
    assert "text" in inputs
    assert "category" in outputs

    # Adapter format and generation params preserved
    assert loaded._adapter_format.value == AdapterFormat.JSON.value
    gp = loaded._generation_params
    assert gp["temperature"] == 0.1
    assert gp["max_tokens"] == 64
    assert loaded._model_override == "gpt-4o-mini"


def test_predict_serialize_without_provider(tmp_path: Path) -> None:
    p = Predict(Classify, adapter_format=AdapterFormat.JSON, temperature=0.0)
    out_path = tmp_path / "prog_no_provider.json"
    save_program(p, out_path, include_provider=False)
    raw = json.loads(out_path.read_text())
    assert raw.get("provider") is None
    loaded = load_program(out_path)
    assert isinstance(loaded, Predict)
