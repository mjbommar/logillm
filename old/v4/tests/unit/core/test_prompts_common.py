from logillm.core.prompts.common import classification_json_instructions


def test_classification_json_instructions_contains_categories():
    instr = classification_json_instructions(["billing", "technical"])
    assert "billing" in instr and "technical" in instr
    assert "JSON" in instr or "json" in instr
