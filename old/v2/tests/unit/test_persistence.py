from __future__ import annotations

import json
from pathlib import Path

import pytest

from logillm.core.demos import Demo
from logillm.core.persistence import ModuleLoader, ModuleSaver
from logillm.core.predict import Predict
from logillm.core.signatures import parse_signature_string
from logillm.providers.mock import MockProvider
from logillm.providers.registry import clear_registry, get_provider


@pytest.mark.asyncio
async def test_persistence_roundtrip_with_mock_provider(tmp_path: Path):
    clear_registry()
    sig = parse_signature_string("question -> answer")
    provider = MockProvider(response_text="answer: ok")
    mod = Predict(signature=sig, provider=provider)

    # Add demos
    mod.add_demo(Demo(inputs={"question": "Hi"}, outputs={"answer": "Hello"}))

    save_file = tmp_path / "predict.json"
    ModuleSaver.save_module(mod, str(save_file), include_provider=True)

    # Inspect file shape
    data = json.loads(save_file.read_text())
    assert data["module_type"] == "Predict"
    assert data["signature"]["output_fields"]
    assert data.get("provider_config", {}).get("name") == "mock"

    # Load and set up provider (should create mock provider without keys)
    loaded = ModuleLoader.load_module(str(save_file), setup_provider=True)
    assert isinstance(loaded, Predict)
    # Default provider should now be the saved mock
    p = get_provider()
    assert p.name == "mock"


def test_persistence_missing_file(tmp_path: Path):
    with pytest.raises(Exception):
        ModuleLoader.load_module(str(tmp_path / "nope.json"))

