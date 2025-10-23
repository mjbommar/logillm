from __future__ import annotations

import pytest

from logillm.core.config_utils import (
    copy_config,
    ensure_config,
    get_config_value,
    get_hyperparameter,
    set_config_value,
    set_hyperparameter,
    update_config,
)
from logillm.core.hyperparameters import HyperparameterConfig
from logillm.providers.mock import MockProvider

pytestmark = pytest.mark.unit


def test_set_get_update_copy_config_dict_and_object():
    class Obj:
        def __init__(self):
            self.config = {}

    o = Obj()
    set_config_value(o, "temperature", 0.3)
    assert get_config_value(o, "temperature") == 0.3

    update_config(o, {"top_p": 0.9, "max_tokens": 100})
    snap = copy_config(o)
    assert snap["top_p"] == 0.9 and snap["max_tokens"] == 100

    # Convert dict to HyperparameterConfig
    ensure_config(o)
    assert isinstance(o.config, HyperparameterConfig)
    # Values preserved
    assert o.config.get("temperature") == 0.3


def test_hyperparameters_on_module_and_provider():
    class ModuleLike:
        def __init__(self):
            self.config = {}
            self.provider = MockProvider(response_text="ok")

    m = ModuleLike()
    set_hyperparameter(m, "temperature", 0.2)
    # Both module and provider receive value
    assert get_hyperparameter(m, "temperature") == 0.2
    assert get_config_value(m.provider, "temperature") == 0.2

