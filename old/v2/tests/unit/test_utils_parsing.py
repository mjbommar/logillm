from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.unit

from logillm.core.adapters import utils as u
from logillm.core.signatures import make_signature


def test_extract_json_and_repair():
    good = '{"a": 1, "b": [1,2]}'
    assert u.extract_json_object(good) == good

    fenced = """
    ```json
    {"x": 1}
    ```
    """.strip()
    out = u.extract_json_object(fenced)
    assert out is not None and json.loads(out)["x"] == 1

    single_quotes = "{'k': 'v', 'n': 3,}"
    repaired = u.repair_json_simple(single_quotes)
    assert repaired and repaired["k"] == "v" and repaired["n"] == 3


def test_parse_key_values_and_field_markers():
    text = "a: 1\nb: two\n c: 3"
    kv = u.parse_key_value_pairs(text)
    assert kv["a"] == "1" and kv["b"] == "two"

    # Bracket-style markers
    marked = "[[ ## answer ## ]] yes [[ ## score ## ]] 0.9"
    fm = u.extract_field_markers(marked)
    assert fm["answer"].startswith("yes")

    # XML-style markers
    xml = "<answer>ok</answer>\n<score>0.5</score>"
    fm2 = u.extract_field_markers(xml)
    assert fm2["answer"] == "ok" and fm2["score"] == "0.5"


def test_ensure_all_output_fields_and_validate():
    sig = make_signature("q -> answer:str, score:float, tags:list[str]")
    parsed = {"answer": "hi"}
    out = u.ensure_all_output_fields(sig, parsed)
    # Fills missing with sensible defaults
    assert out["score"] == 0.0
    assert out["tags"] == []

    ok, err = u.validate_parsed_output({"answer": "x"}, {"answer"}, strict=True)
    assert ok and err is None
    ok2, err2 = u.validate_parsed_output({"answer": "x"}, {"answer", "score"}, strict=True)
    assert not ok2 and "Missing" in err2
    ok3, err3 = u.validate_parsed_output({"answer": "x", "extra": 1}, {"answer"}, strict=True)
    assert not ok3 and "Unexpected" in err3
