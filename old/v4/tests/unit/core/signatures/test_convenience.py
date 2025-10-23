
from logillm.core.signatures import Input, Output, Signature


class MySig(Signature):
    """Test signature"""

    question: str = Input(description="the question")
    answer: str = Output(description="the answer")


def test_with_updated_fields_and_equals():
    S1 = MySig
    S2 = S1.with_updated_fields("question", description="updated")
    assert S1 is not S2
    assert not S1.equals(S2)
    # Further update back to original description to match
    S3 = S2.with_updated_fields("question", description="the question")
    assert S1.equals(S3)


def test_insert_append_prepend_delete_roundtrip():
    base = MySig
    # Prepend an input field
    S1 = base.prepend("context", Input(description="ctx"), str)
    assert "context" in S1.model_fields
    # Append an output field
    S2 = S1.append("confidence", Output(description="score"), float)
    assert "confidence" in S2.model_fields
    # Insert at position 1
    S3 = S2.insert(1, "hints", Input(description="hints"), list[str])
    assert "hints" in S3.model_fields
    # Delete a field
    S4 = S3.delete("hints")
    assert "hints" not in S4.model_fields


def test_dump_and_load_state():
    base = MySig
    state = base.dump_state()
    assert state["instructions"] == "Test signature"
    # Modify description and load
    for f in state["fields"]:
        if f["name"] == "answer":
            f["description"] = "final"
    Loaded = base.load_state(state)
    assert Loaded is not base
    # Ensure description is updated
    assert Loaded.model_fields["answer"].description == "final"
